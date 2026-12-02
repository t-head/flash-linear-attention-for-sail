# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from fla.ops.cp.chunk_bwd import chunk_cp_bwd_dh
from fla.ops.cp.chunk_fwd import chunk_cp_fwd_h
from fla.ops.cp.chunk_merge import CP_DOT_PRECISION, chunk_cp_merge
from fla.ops.cp.comm import all_gather_into_tensor
from fla.ops.cp.context import _check_cp_device
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_PPU, IS_PPU_810E, IS_PPU_M890, autotune_cache_kwargs, check_shared_mem

if TYPE_CHECKING:
    from fla.ops.cp.context import FLACPContext


# ---------------------------------------------------------------------------
# PPU (T-Head ZW boards) pre-process kernels, ported from the v0.5.2 fork.
# Upstream's chunk_cp_fwd_kernel_h / chunk_cp_bwd_kernel_dh compute the same
# [h_local | M] affine summaries and stay the default on every other device,
# for zigzag layouts and for CUDA-graph replay. This family keeps the fork's
# measured PPU tuning: EVEN_T tail-mask removal, wider num_warps/BLOCK_SIZE
# autotune spaces, and the in_dtype capture that keeps q^T@do on bf16 MMA.
# The m chain uses upstream's high-precision CP_DOT_PRECISION (tf32x3), matching
# the non-PPU kernels: the fork's default-precision dot predates that requirement.
# ---------------------------------------------------------------------------


def _prune_fwd_merged_configs(configs, named_args, **kwargs):
    """Drop BLOCK_SIZE=128 candidates when K or V < 128.

    On PPU the masked-but-out-of-bounds pointer arithmetic in the stage-2
    m-part (col = arange(0, BLOCK_SIZE) + i_k_col * BLOCK_SIZE with
    BLOCK_SIZE > K) triggers hggcErrorLaunchFailure.  Pruning here avoids
    the crash during autotune warmup while keeping BS=128 for K=V=128.
    """
    K = kwargs.get('K', 0)
    V = kwargs.get('V', 0)
    if K < 128 or V < 128:
        return [c for c in configs if c.kwargs.get('BLOCK_SIZE', 32) <= 64]
    return configs


# Split+Decompose head lists are per-board: the merged/split crossover flips between the
# two PPU parts, so one list cannot be optimal for both. Each list is the head set the
# split-vs-merged benchmark picked on its own board, over the full head x T grid with dense
# and varlen shapes; the per-point results are not repeated here.
#
# Neither list transfers to another part: the empty set keeps every non-PPU device on the
# merged kernel it was tuned for, since nothing here measures split on those boards.
_810E_SPLIT_HEADS = frozenset({16, 32, 64, 128})
_M890_SPLIT_HEADS = frozenset({32})
_SPLIT_HEADS = (_810E_SPLIT_HEADS if IS_PPU_810E else
                _M890_SPLIT_HEADS if IS_PPU_M890 else
                frozenset())

# Split pays for a second launch with lower register pressure, so it also needs enough work
# to amortize that launch: the floor is `HV * boundary_seg` head-tokens. The CP end-to-end
# benchmark picks this floor rather than the kernel alone, since the launch is what eats the
# gain.
_SPLIT_MIN_HEAD_TOKENS = 32768

# A dense rank has no `cu_seqlens`, so the head-token floor above cannot be evaluated and
# the boundary segment is simply `T`. The same benchmark picks this floor: under it the
# kernel is too small to amortize the second launch, so dense falls back to merged.
_SPLIT_MIN_DENSE_TOKENS = 4096

# FWD split path: empty on both boards, the merged kernel is faster for every
# benchmarked head, so all FWD go merged.
_FWD_SPLIT_HEADS = frozenset()


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_BG': lambda args: args['bg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'EVEN_T': lambda args: (
        args['cu_seqlens'] is None
        and args['T'] % args['BT'] == 0
        and args['H'] in (8, 16, 32, 48, 64, 128)
    ),
})
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': bs}, num_warps=num_warps, num_stages=num_stages)
        # num_warps=8 is kept because this kernel is latency-bound on
        # global-load dependencies and more warps per CTA hide that latency.
        # Non-fitting configs are pruned by the autotuner and the original
        # [2, 4] set stays, so the selected winner cannot regress.
        for bs in [32, 64]
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ] + [
        # The benchmark picked BLOCK_SIZE=128 with nw=8: fewer grid columns
        # trim the tail wave, and these stages bracket that winner.
        triton.Config({'BLOCK_SIZE': 128}, num_warps=8, num_stages=ns)
        for ns in [2, 3]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN', 'MULTI_SEQS'],
    prune_configs_by={'early_config_prune': _prune_fwd_merged_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_fwd_kernel_merged(
    k,
    v,
    w,
    g,
    gk,
    bg,
    u,
    hm,
    cu_seqlens,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BK1: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MULTI_SEQS: tl.constexpr,
    EVEN_T: tl.constexpr = False,
):
    # 1D grid: the subsequence count can exceed CUDA's 65535 z-dimension limit
    i_c, i_h, i_n = unflatten_program_id(tl.cdiv(V, BLOCK_SIZE) + tl.cdiv(K, BLOCK_SIZE), HV)
    if MULTI_SEQS:
        hm += i_n * HV * K * (K + V) + i_h * K * (K + V)
    else:
        hm += i_h * K * (K + V)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    # Columns [0, V) compute h_local, columns [V, V+K) compute M
    is_h_part = i_c * BLOCK_SIZE < V
    # for DPLR, w/bg use H heads; GDN/KDA w uses HV heads
    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
        bg += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    stride_k = H * K
    stride_w = H * K if USE_BG else HV * K

    if is_h_part:
        # ====== Stage 1: Compute h (K x V) ======
        v += ((bos * HV + i_h) * V).to(tl.int64)
        if USE_BG:
            # for DPLR, u and v are distinct; GDN/KDA aliases u to v in the wrapper
            u += ((bos * HV + i_h) * V).to(tl.int64)
        stride_v = HV * V
        i_v = i_c

        b_h1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

        o_vb = i_v * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m_vb = o_vb < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K

        for i_t in range(NT):
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T else o_t < T
            p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_v_decay = tl.dot(b_w, b_h1.to(b_w.dtype))
            if K > 64:
                p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_v_decay = tl.dot(b_w, b_h2.to(b_w.dtype), b_v_decay)
            if K > 128:
                p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
                b_v_decay = tl.dot(b_w, b_h3.to(b_w.dtype), b_v_decay)
            if K > 192:
                p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
                b_v_decay = tl.dot(b_w, b_h4.to(b_w.dtype), b_v_decay)

            p_v = v + o_t[:, None] * stride_v + o_vb[None, :]
            if USE_BG:
                # for DPLR, v2 = w @ h + u; the update also needs the original v
                b_v_orig = tl.load(p_v, mask=m_t[:, None] & m_vb[None, :], other=0.0)
                p_u = u + o_t[:, None] * stride_v + o_vb[None, :]
                b_v = b_v_decay + tl.load(p_u, mask=m_t[:, None] & m_vb[None, :], other=0.0)
            else:
                # the delta-rule residual subtracts the prediction from the current state
                b_v = tl.load(p_v, mask=m_t[:, None] & m_vb[None, :], other=0.0) - b_v_decay

            last_idx = (i_t + 1) * BT - 1 if EVEN_T else min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                b_h1 *= b_g_last
                if K > 64:
                    b_h2 *= b_g_last
                if K > 128:
                    b_h3 *= b_g_last
                if K > 192:
                    b_h4 *= b_g_last

            # vector gates decay each key row independently; scalar gates share one decay across rows
            if USE_GK:
                o_k1 = tl.arange(0, 64)
                p_gk_last = gk + last_idx * HV * K
                b_gk_last1 = tl.load(p_gk_last + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
                b_h1 *= exp2(b_gk_last1)[:, None]
                if K > 64:
                    o_k2 = 64 + o_k1
                    b_gk_last2 = tl.load(p_gk_last + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
                    b_h2 *= exp2(b_gk_last2)[:, None]
                if K > 128:
                    o_k3 = 128 + o_k1
                    b_gk_last3 = tl.load(p_gk_last + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
                    b_h3 *= exp2(b_gk_last3)[:, None]
                if K > 192:
                    o_k4 = 192 + o_k1
                    b_gk_last4 = tl.load(p_gk_last + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
                    b_h4 *= exp2(b_gk_last4)[:, None]
            b_v = b_v.to(k.dtype.element_ty)

            p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if USE_BG:
                # for DPLR, h += k.T @ v + bg.T @ v2; GDN/KDA below use h += k.T @ v_new
                p_bg = bg + o_k1[:, None] + o_t[None, :] * stride_k
                b_bg = tl.load(p_bg, mask=m_k1[:, None] & m_t[None, :], other=0.0)
                b_h1 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
                if K > 64:
                    p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                    p_bg = bg + o_k2[:, None] + o_t[None, :] * stride_k
                    b_bg = tl.load(p_bg, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                    b_h2 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
                if K > 128:
                    p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                    p_bg = bg + o_k3[:, None] + o_t[None, :] * stride_k
                    b_bg = tl.load(p_bg, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                    b_h3 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
                if K > 192:
                    p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                    p_bg = bg + o_k4[:, None] + o_t[None, :] * stride_k
                    b_bg = tl.load(p_bg, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                    b_h4 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
            else:
                b_h1 = tl.dot(b_k, b_v, b_h1)
                if K > 64:
                    p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                    b_h2 = tl.dot(b_k, b_v, b_h2)
                if K > 128:
                    p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                    b_h3 = tl.dot(b_k, b_v, b_h3)
                if K > 192:
                    p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
                    b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                    b_h4 = tl.dot(b_k, b_v, b_h4)

        stride_hm_kv = K + V
        p_h1 = hm + o_k1[:, None] * stride_hm_kv + o_vb[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_vb[None, :])
        if K > 64:
            p_h2 = hm + o_k2[:, None] * stride_hm_kv + o_vb[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_k2[:, None] & m_vb[None, :])
        if K > 128:
            p_h3 = hm + o_k3[:, None] * stride_hm_kv + o_vb[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_k3[:, None] & m_vb[None, :])
        if K > 192:
            p_h4 = hm + o_k4[:, None] * stride_hm_kv + o_vb[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_k4[:, None] & m_vb[None, :])
    else:
        # ====== Stage 2: Compute m (K x K) ======
        # M starts after the padded h_local grid, not after an unpadded V / BLOCK_SIZE
        i_k_col = i_c - tl.cdiv(V, BLOCK_SIZE)

        row = tl.arange(0, BK1)
        col = tl.arange(0, BLOCK_SIZE) + i_k_col * BLOCK_SIZE

        # identity represents an unchanged incoming state before any local chunk is applied
        b_m = tl.where(row[:, None] == col[None, :], 1.0, 0.0)

        for i_t in range(NT):
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T else o_t < T
            if USE_BG:
                # use bg for the DPLR transition matrix
                p_k = bg + o_t[:, None] * stride_k + row[None, :]
            else:
                p_k = k + o_t[:, None] * stride_k + row[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & (row < K)[None, :], other=0.0)
            p_w = w + o_t[:, None] * stride_w + row[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & (row < K)[None, :], other=0.0)

            last_idx = (i_t + 1) * BT - 1 if EVEN_T else min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_k = b_k * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                b_diag = tl.where(row[:, None] == row[None, :], b_g_last, 0.0)
            elif USE_GK:
                b_gk_last = tl.load(gk + last_idx * HV * K + row, mask=(row < K), other=0.).to(tl.float32)
                b_gk_last = exp2(b_gk_last)
                b_diag = tl.where(row[:, None] == row[None, :], b_gk_last[:, None], 0.0)
            else:
                b_diag = tl.where(row[:, None] == row[None, :], 1.0, 0.0)

            # each chunk left-composes its transform: diag + bg.T @ w for DPLR, diag - k.T @ w for GDN/KDA
            b_kw = tl.dot(tl.trans(b_k.to(b_w.dtype)), b_w)
            if USE_BG:
                b_m_i = b_diag + b_kw
            else:
                b_m_i = b_diag - b_kw
            # Keep the m chain in fp32: casting m to bf16 every chunk compounds along the chain.
            b_m = tl.dot(b_m_i.to(tl.float32), b_m.to(tl.float32), input_precision=CP_DOT_PRECISION)

        stride_hm_kv = K + V
        p_m = hm + V + row[:, None] * stride_hm_kv + col[None, :]
        tl.store(p_m, b_m.to(p_m.dtype.element_ty), mask=(row < K)[:, None] & (col < K)[None, :])


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    # Removing the tail mask helps both stages for these target head counts.
    'EVEN_T': lambda args: (
        args['cu_seqlens'] is None
        and args['T'] % args['BT'] == 0
        and args['H'] in (8, 16, 64)
    ),
    # H=32 and H=128 benefit only in stage 2 (candidates 19 and 18).
    # Stage 1 keeps the generic path for both heads.
    'STAGE2_EVEN_T': lambda args: (
        args['cu_seqlens'] is None
        and args['T'] % args['BT'] == 0
        and args['H'] in (32, 128)
    ),
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        # num_warps=8 for the same latency-bound reason as the fwd kernel.
        # Non-fitting configs are pruned and the original [2, 4] set stays, so
        # the selected winner cannot regress.
        for num_warps in [2, 4, 8]
        for num_stages in ([4, 3, 2] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_bwd_kernel_merged(
    q,
    k,
    w,
    g,
    gk,
    do,
    dhm,
    dv,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BK1: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    EVEN_T: tl.constexpr,
    STAGE2_EVEN_T: tl.constexpr,
):
    """Merged backward pre-process: columns [0, V) compute dh, columns [V, V+K) compute dM."""
    i_c, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n = 0
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    is_dh_part = i_c * BLOCK_SIZE < V

    # for DPLR, w uses H heads; GDN/KDA w uses HV heads
    q += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    dhm += i_h * K * (V + K)
    stride_qk = H * K
    stride_w = H * K if USE_BG else HV * K

    if is_dh_part:
        # ====== Stage 1: Compute dh (K x V) ======
        do += ((bos * HV + i_h) * V).to(tl.int64)
        dv += ((bos * HV + i_h) * V).to(tl.int64)
        stride_v = HV * V
        i_v = i_c
        # `b_q = b_q * b_g_exp` promotes b_q to fp32, so `b_q.to(b_q.dtype)` below is a
        # no-op and the q^T@do dot runs on the fp32/TF32 path.  Pin the dot inputs to the
        # tensor dtype, as pre_process_bwd_stage1_dh already does.
        in_dtype = w.dtype.element_ty

        b_dh1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

        o_vb = i_v * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m_vb = o_vb < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K

        for i_t in range(NT - 1, -1, -1):
            last_idx = (i_t + 1) * BT - 1 if EVEN_T else min((i_t + 1) * BT, T) - 1
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T else o_t < T

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_g_last_exp = exp2(b_g_last)
                b_g_exp = exp2(b_g)

            p_dv = dv + o_t[:, None] * stride_v + o_vb[None, :]
            p_do = do + o_t[:, None] * stride_v + o_vb[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & m_vb[None, :], other=0.0)

            # the boundary-state gradient contributes k @ dh to this chunk's value gradient
            p_k = k + o_t[:, None] * stride_qk + o_k1[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            if USE_GK:
                p_gk_last = gk + last_idx * HV * K
                b_gk_last1 = tl.load(p_gk_last + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

            if K > 64:
                p_k = k + o_t[:, None] * stride_qk + o_k2[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                if USE_GK:
                    b_gk_last2 = tl.load(p_gk_last + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

            if K > 128:
                p_k = k + o_t[:, None] * stride_qk + o_k3[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
                if USE_GK:
                    b_gk_last3 = tl.load(p_gk_last + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

            if K > 192:
                p_k = k + o_t[:, None] * stride_qk + o_k4[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
                if USE_GK:
                    b_gk_last4 = tl.load(p_gk_last + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

            if USE_G:
                b_dv *= tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_dv += tl.load(p_dv, mask=m_t[:, None] & m_vb[None, :], other=0.0)

            p_w = w + o_k1[:, None] + o_t[None, :] * stride_w
            p_q = q + o_k1[:, None] + o_t[None, :] * stride_qk
            b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh1 *= b_g_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh1 *= exp2(b_gk_last1[:, None])
            if USE_BG:
                # the DPLR recurrence adds w.T @ dv; the delta-rule recurrence below subtracts it
                b_dh1 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
            else:
                b_dh1 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 64:
                p_q = q + o_k2[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k2[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh2 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh2 *= exp2(b_gk_last2[:, None])
                if USE_BG:
                    b_dh2 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh2 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 128:
                p_q = q + o_k3[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k3[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh3 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh3 *= exp2(b_gk_last3[:, None])
                if USE_BG:
                    b_dh3 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh3 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 192:
                p_q = q + o_k4[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k4[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh4 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh4 *= exp2(b_gk_last4[:, None])
                if USE_BG:
                    b_dh4 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh4 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

        p_dh1 = dhm + o_k1[:, None] * (V + K) + o_vb[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_vb[None, :])
        if K > 64:
            p_dh2 = dhm + o_k2[:, None] * (V + K) + o_vb[None, :]
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_vb[None, :])
        if K > 128:
            p_dh3 = dhm + o_k3[:, None] * (V + K) + o_vb[None, :]
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_k3[:, None] & m_vb[None, :])
        if K > 192:
            p_dh4 = dhm + o_k4[:, None] * (V + K) + o_vb[None, :]
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_k4[:, None] & m_vb[None, :])
    else:
        # ====== Stage 2: Compute dm (K x K) ======
        i_k_col = i_c - tl.cdiv(V, BLOCK_SIZE)

        row = tl.arange(0, BK1)
        col = tl.arange(0, BLOCK_SIZE) + i_k_col * BLOCK_SIZE

        b_m = tl.where(row[:, None] == col[None, :], 1.0, 0.0)

        for _i_t in range(NT):
            i_t = NT - 1 - _i_t
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T or STAGE2_EVEN_T else o_t < T

            p_k = k + o_t[:, None] * stride_qk + row[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & (row < K)[None, :], other=0.0)
            p_w = w + o_t[:, None] * stride_w + row[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & (row < K)[None, :], other=0.0)

            last_idx = (i_t + 1) * BT - 1 if EVEN_T or STAGE2_EVEN_T else min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_k = b_k * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                b_diag = tl.where(row[:, None] == row[None, :], b_g_last, 0.0)
            elif USE_GK:
                b_gk_last = tl.load(gk + last_idx * HV * K + row, mask=(row < K), other=0.).to(tl.float32)
                b_gk_last = exp2(b_gk_last)
                b_diag = tl.where(row[:, None] == row[None, :], b_gk_last[:, None], 0.0)
            else:
                b_diag = tl.where(row[:, None] == row[None, :], 1.0, 0.0)

            # backward transposes each chunk's state transform; DPLR passes its gated bg through k
            b_kw = tl.dot(tl.trans(b_w), b_k.to(b_w.dtype))
            if USE_BG:
                b_m_i = b_diag + b_kw
            else:
                b_m_i = b_diag - b_kw
            # Keep the m chain in fp32: casting m to bf16 every chunk compounds along the chain.
            b_m = tl.dot(b_m_i.to(tl.float32), b_m.to(tl.float32), input_precision=CP_DOT_PRECISION)

        p_m = dhm + V + row[:, None] * (V + K) + col[None, :]
        tl.store(p_m, b_m.to(p_m.dtype.element_ty), mask=(row < K)[:, None] & (col < K)[None, :])


# Split BWD Stage 1: dh computation (K x V portion of dhm).
@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'EVEN_T': lambda args: (
        args['cu_seqlens'] is None
        and args['T'] % args['BT'] == 0
        and args['H'] in (8, 16, 64)
    ),
})
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': bs}, num_warps=nw, num_stages=ns)
        for bs in [32, 64]
        for nw in [4, 8]
        for ns in ([4, 3, 2] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_bwd_stage1_dh(
    q,
    k,
    w,
    g,
    gk,
    do,
    dhm,
    dv,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    EVEN_T: tl.constexpr,
):
    """Stage 1 only: computes dh [K, V] portion of dhm."""
    i_v, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n = 0
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    q += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    dhm += i_h * K * (V + K)
    stride_qk = H * K
    stride_w = H * K if USE_BG else HV * K

    do += ((bos * HV + i_h) * V).to(tl.int64)
    dv += ((bos * HV + i_h) * V).to(tl.int64)
    stride_v = HV * V

    # Capture the pointer element type so that any `.to(in_dtype)` cast on the
    # dot inputs stays bf16. Without this, `b_q = b_q * b_g_exp` (fp32) mutates
    # `b_q.dtype` to fp32 and the downstream `b_q.to(b_q.dtype)` becomes a no-op,
    # which makes the compiler fall back to TF32 MMA. Same pitfall as the fwd
    # stage2 `.to(b_k.dtype)` after g-scaling.
    in_dtype = w.dtype.element_ty

    b_dh1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

    o_vb = i_v * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_vb = o_vb < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    for i_t in range(NT - 1, -1, -1):
        last_idx = (i_t + 1) * BT - 1 if EVEN_T else min((i_t + 1) * BT, T) - 1
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T else o_t < T

        if USE_G:
            b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_g_last_exp = exp2(b_g_last)
            b_g_exp = exp2(b_g)

        p_dv = dv + o_t[:, None] * stride_v + o_vb[None, :]
        p_do = do + o_t[:, None] * stride_v + o_vb[None, :]
        b_do = tl.load(p_do, mask=m_t[:, None] & m_vb[None, :], other=0.0)

        # k loads for dv: [BT, 64] row-major blocks.
        p_k = k + o_t[:, None] * stride_qk + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_GK:
            p_gk_last = gk + last_idx * HV * K
            b_gk_last1 = tl.load(p_gk_last + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = k + o_t[:, None] * stride_qk + o_k2[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_GK:
                b_gk_last2 = tl.load(p_gk_last + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

        if K > 128:
            p_k = k + o_t[:, None] * stride_qk + o_k3[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if USE_GK:
                b_gk_last3 = tl.load(p_gk_last + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

        if K > 192:
            p_k = k + o_t[:, None] * stride_qk + o_k4[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if USE_GK:
                b_gk_last4 = tl.load(p_gk_last + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        if USE_G:
            b_dv *= tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, mask=m_t[:, None] & m_vb[None, :], other=0.0)

        # Update dh: w and q are in [64, BT] column-major layout.
        p_w = w + o_k1[:, None] + o_t[None, :] * stride_w
        p_q = q + o_k1[:, None] + o_t[None, :] * stride_qk
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_dh1 *= b_g_last_exp
            b_q = b_q * b_g_exp[None, :]
        if USE_GK:
            b_dh1 *= exp2(b_gk_last1[:, None])
        if USE_BG:
            b_dh1 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(in_dtype))
        else:
            b_dh1 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(in_dtype))

        if K > 64:
            p_q = q + o_k2[:, None] + o_t[None, :] * stride_qk
            p_w = w + o_k2[:, None] + o_t[None, :] * stride_w
            b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh2 *= b_g_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh2 *= exp2(b_gk_last2[:, None])
            if USE_BG:
                b_dh2 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(in_dtype))
            else:
                b_dh2 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(in_dtype))

        if K > 128:
            p_q = q + o_k3[:, None] + o_t[None, :] * stride_qk
            p_w = w + o_k3[:, None] + o_t[None, :] * stride_w
            b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh3 *= b_g_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh3 *= exp2(b_gk_last3[:, None])
            if USE_BG:
                b_dh3 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(in_dtype))
            else:
                b_dh3 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(in_dtype))

        if K > 192:
            p_q = q + o_k4[:, None] + o_t[None, :] * stride_qk
            p_w = w + o_k4[:, None] + o_t[None, :] * stride_w
            b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh4 *= b_g_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh4 *= exp2(b_gk_last4[:, None])
            if USE_BG:
                b_dh4 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) + tl.dot(b_w, b_dv.to(in_dtype))
            else:
                b_dh4 += tl.dot(b_q.to(in_dtype), b_do.to(in_dtype)) * scale - tl.dot(b_w, b_dv.to(in_dtype))

    p_dh1 = dhm + o_k1[:, None] * (V + K) + o_vb[None, :]
    tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_vb[None, :])
    if K > 64:
        p_dh2 = dhm + o_k2[:, None] * (V + K) + o_vb[None, :]
        tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_vb[None, :])
    if K > 128:
        p_dh3 = dhm + o_k3[:, None] * (V + K) + o_vb[None, :]
        tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_k3[:, None] & m_vb[None, :])
    if K > 192:
        p_dh4 = dhm + o_k4[:, None] * (V + K) + o_vb[None, :]
        tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_k4[:, None] & m_vb[None, :])


# Split BWD Stage 2: dm computation (K x K portion of dhm) with matrix decomposition.
# Decomposes M = decay*M ∓ w^T @ (k @ M), halving FLOPs vs the merged kernel.
@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'EVEN_T': lambda args: (
        args['cu_seqlens'] is None
        and args['T'] % args['BT'] == 0
        and args['H'] in (8, 16, 32, 64, 128)
    ),
})
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': bs}, num_warps=nw, num_stages=ns)
        for bs in [32, 64]
        for nw in [4, 8]
        for ns in ([3, 2, 1] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_bwd_stage2_dm_v2(
    k,
    w,
    g,
    gk,
    dhm,
    cu_seqlens,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BK1: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    EVEN_T: tl.constexpr,
):
    """Stage 2 only: computes dm [K, K] portion of dhm via the fp32 m chain."""
    i_k_col, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n = 0
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    dhm += i_h * K * (V + K)
    stride_qk = H * K
    stride_w = H * K if USE_BG else HV * K

    row = tl.arange(0, BK1)
    col = tl.arange(0, BLOCK_SIZE) + i_k_col * BLOCK_SIZE

    b_m = tl.where(row[:, None] == col[None, :], 1.0, 0.0)

    for _i_t in range(NT):
        i_t = NT - 1 - _i_t
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = tl.full([BT], 1, dtype=tl.int1) if EVEN_T else o_t < T

        p_k = k + o_t[:, None] * stride_qk + row[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & (row < K)[None, :], other=0.0)
        p_w = w + o_t[:, None] * stride_w + row[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & (row < K)[None, :], other=0.0)

        last_idx = (i_t + 1) * BT - 1 if EVEN_T else min((i_t + 1) * BT, T) - 1

        if USE_G:
            b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_k = b_k * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            b_diag = tl.where(row[:, None] == row[None, :], b_g_last, 0.0)
        elif USE_GK:
            b_gk_last = tl.load(gk + last_idx * HV * K + row, mask=(row < K), other=0.).to(tl.float32)
            b_gk_last = exp2(b_gk_last)
            b_diag = tl.where(row[:, None] == row[None, :], b_gk_last[:, None], 0.0)
        else:
            b_diag = tl.where(row[:, None] == row[None, :], 1.0, 0.0)

        b_kw = tl.dot(tl.trans(b_w), b_k.to(b_w.dtype))
        if USE_BG:
            b_m_i = b_diag + b_kw
        else:
            b_m_i = b_diag - b_kw
        # Keep the m chain in fp32: casting m to bf16 every chunk compounds along the chain.
        b_m = tl.dot(b_m_i.to(tl.float32), b_m.to(tl.float32), input_precision=CP_DOT_PRECISION)

    p_m = dhm + V + row[:, None] * (V + K) + col[None, :]
    tl.store(p_m, b_m.to(p_m.dtype.element_ty), mask=(row < K)[:, None] & (col < K)[None, :])


# Split FWD Stage 1: h computation (K x V portion of hm).
# Standalone extraction of the is_h_part branch from merged FWD kernel.
@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_BG': lambda args: args['bg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': bs}, num_warps=nw, num_stages=ns)
        for bs in [32, 64]
        for nw in [4, 8]
        for ns in ([4, 3, 2] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_fwd_stage1_h(
    k,
    v,
    w,
    g,
    gk,
    bg,
    u,
    hm,
    cu_seqlens,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Stage 1 only: computes h [K, V] portion of hm (forward recurrence)."""
    i_v, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n = 0
    hm += i_h * K * (K + V)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
        bg += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    stride_k = H * K
    stride_w = H * K if USE_BG else HV * K

    v += ((bos * HV + i_h) * V).to(tl.int64)
    if USE_BG:
        u += ((bos * HV + i_h) * V).to(tl.int64)
    stride_v = HV * V

    b_h1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

    o_vb = i_v * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_vb = o_vb < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    for i_t in range(NT):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v_decay = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v_decay = tl.dot(b_w, b_h2.to(b_w.dtype), b_v_decay)
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v_decay = tl.dot(b_w, b_h3.to(b_w.dtype), b_v_decay)
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v_decay = tl.dot(b_w, b_h4.to(b_w.dtype), b_v_decay)

        p_v = v + o_t[:, None] * stride_v + o_vb[None, :]
        if USE_BG:
            b_v_orig = tl.load(p_v, mask=m_t[:, None] & m_vb[None, :], other=0.0)
            p_u = u + o_t[:, None] * stride_v + o_vb[None, :]
            b_v = b_v_decay + tl.load(p_u, mask=m_t[:, None] & m_vb[None, :], other=0.0)
        else:
            b_v = tl.load(p_v, mask=m_t[:, None] & m_vb[None, :], other=0.0) - b_v_decay

        last_idx = min((i_t + 1) * BT, T) - 1

        if USE_G:
            b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            p_gk_last = gk + last_idx * HV * K
            b_gk_last1 = tl.load(p_gk_last + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
            b_h1 *= exp2(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(p_gk_last + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
                b_h2 *= exp2(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(p_gk_last + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
                b_h3 *= exp2(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(p_gk_last + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
                b_h4 *= exp2(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_BG:
            p_bg = bg + o_k1[:, None] + o_t[None, :] * stride_k
            b_bg = tl.load(p_bg, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_h1 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
            if K > 64:
                p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                p_bg = bg + o_k2[:, None] + o_t[None, :] * stride_k
                b_bg = tl.load(p_bg, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_h2 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
            if K > 128:
                p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                p_bg = bg + o_k3[:, None] + o_t[None, :] * stride_k
                b_bg = tl.load(p_bg, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                b_h3 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
            if K > 192:
                p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                p_bg = bg + o_k4[:, None] + o_t[None, :] * stride_k
                b_bg = tl.load(p_bg, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                b_h4 += tl.dot(b_k, b_v_orig.to(b_k.dtype)) + tl.dot(b_bg, b_v)
        else:
            b_h1 = tl.dot(b_k, b_v, b_h1)
            if K > 64:
                p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_h2 = tl.dot(b_k, b_v, b_h2)
            if K > 128:
                p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                b_h3 = tl.dot(b_k, b_v, b_h3)
            if K > 192:
                p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
                b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                b_h4 = tl.dot(b_k, b_v, b_h4)

    stride_hm_kv = K + V
    p_h1 = hm + o_k1[:, None] * stride_hm_kv + o_vb[None, :]
    tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_vb[None, :])
    if K > 64:
        p_h2 = hm + o_k2[:, None] * stride_hm_kv + o_vb[None, :]
        tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_k2[:, None] & m_vb[None, :])
    if K > 128:
        p_h3 = hm + o_k3[:, None] * stride_hm_kv + o_vb[None, :]
        tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_k3[:, None] & m_vb[None, :])
    if K > 192:
        p_h4 = hm + o_k4[:, None] * stride_hm_kv + o_vb[None, :]
        tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_k4[:, None] & m_vb[None, :])


# Split FWD Stage 2: m computation (K x K portion of hm) with matrix decomposition.
# Decomposes M = decay*M ∓ k^T @ (w @ M), halving FLOPs vs the merged kernel.
# Uses transposed dot (Variant A) for bank-conflict-free shared memory access.
@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': bs}, num_warps=nw, num_stages=ns)
        for bs in [32, 64]
        for nw in [4, 8]
        for ns in ([4, 3, 2] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def pre_process_fwd_stage2_m(
    k,
    w,
    g,
    gk,
    hm,
    cu_seqlens,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BK1: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Stage 2 only: computes m [K, K] portion of hm via the fp32 m chain (forward)."""
    i_k_col, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n = 0
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        bos, eos = (i_n * T).to(tl.int64), (i_n * T + T).to(tl.int64)
        NT = tl.cdiv(T, BT)

    # k is bg when USE_BG (set by the wrapper), always with H-stride
    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    hm += i_h * K * (V + K)
    stride_k = H * K
    stride_w = H * K if USE_BG else HV * K

    row = tl.arange(0, BK1)
    col = tl.arange(0, BLOCK_SIZE) + i_k_col * BLOCK_SIZE

    b_m = tl.where(row[:, None] == col[None, :], 1.0, 0.0)

    for i_t in range(NT):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < T

        p_k = k + o_t[:, None] * stride_k + row[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & (row < K)[None, :], other=0.0)
        p_w = w + o_t[:, None] * stride_w + row[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & (row < K)[None, :], other=0.0)

        last_idx = min((i_t + 1) * BT, T) - 1

        if USE_G:
            b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_k = b_k * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            b_diag = tl.where(row[:, None] == row[None, :], b_g_last, 0.0)
        elif USE_GK:
            b_gk_last = tl.load(gk + last_idx * HV * K + row, mask=(row < K), other=0.).to(tl.float32)
            b_gk_last = exp2(b_gk_last)
            b_diag = tl.where(row[:, None] == row[None, :], b_gk_last[:, None], 0.0)
        else:
            b_diag = tl.where(row[:, None] == row[None, :], 1.0, 0.0)

        b_kw = tl.dot(tl.trans(b_k.to(b_w.dtype)), b_w)
        if USE_BG:
            b_m_i = b_diag + b_kw
        else:
            b_m_i = b_diag - b_kw
        # Keep the m chain in fp32: casting m to bf16 every chunk compounds along the chain.
        b_m = tl.dot(b_m_i.to(tl.float32), b_m.to(tl.float32), input_precision=CP_DOT_PRECISION)

    stride_hm_kv = K + V
    p_m = hm + V + row[:, None] * stride_hm_kv + col[None, :]
    tl.store(p_m, b_m.to(p_m.dtype.element_ty), mask=(row < K)[:, None] & (col < K)[None, :])


def _bwd_split_worth_it(HV: int, context: FLACPContext, T: int) -> bool:
    """Whether the split backward pre-process is the faster choice for this rank.

    The stages parallelize over value heads, so `HV` times the length of this rank's first
    local sequence (all `dht` covers) is the work available to amortize the second launch.
    The context's CPU copy of `cu_seqlens` is read so the gate stays off the device sync path.
    A dense rank owns a single sequence, so its boundary segment is `T` itself.
    """
    if _SPLIT_HEADS is not None and HV not in _SPLIT_HEADS:
        return False
    cu_seqlens_cpu = context.cu_seqlens_cpu
    if cu_seqlens_cpu is None:
        return T >= _SPLIT_MIN_DENSE_TOKENS
    return HV * int(cu_seqlens_cpu[1] - cu_seqlens_cpu[0]) >= _SPLIT_MIN_HEAD_TOKENS


def chunk_cp_fwd_h_ppu(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    hm: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    bg: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    multi_seqs: bool = False,
) -> None:
    """PPU counterpart of chunk_cp_fwd_h; writes the same [K, V+K] affine summaries.

    The split stages only handle a single boundary sequence, so multi_seqs (intra-card
    pre-scan) always takes the merged kernel.
    """
    _, T, H, K = k.shape
    HV, V = u.shape[2:]
    BK = triton.next_power_of_2(K)
    # g=None: fall back to merged to keep the gate handling on the benchmarked path
    if not multi_seqs and H in _FWD_SPLIT_HEADS and g is not None:
        def grid_s1(meta):
            return (triton.cdiv(V, meta['BLOCK_SIZE']), HV)
        pre_process_fwd_stage1_h[grid_s1](
            k=k,
            v=u if v is None else v,
            w=w,
            g=g,
            gk=gk,
            bg=bg,
            u=u,
            hm=hm,
            cu_seqlens=cu_seqlens,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            USE_BG=bg is not None,
        )

        def grid_s2(meta):
            return (triton.cdiv(K, meta['BLOCK_SIZE']), HV)
        pre_process_fwd_stage2_m[grid_s2](
            k=k if bg is None else bg,
            w=w,
            g=g,
            gk=gk,
            hm=hm,
            cu_seqlens=cu_seqlens,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            BK1=BK,
            USE_BG=bg is not None,
        )
    else:
        num_subseqs = hm.shape[0] if multi_seqs else 1

        def grid(meta):
            return ((triton.cdiv(V, meta['BLOCK_SIZE']) + triton.cdiv(K, meta['BLOCK_SIZE'])) * HV * num_subseqs,)
        pre_process_fwd_kernel_merged[grid](
            k=k,
            v=u if v is None else v,
            w=w,
            g=g,
            gk=gk,
            bg=bg,
            u=u,
            hm=hm,
            cu_seqlens=cu_seqlens,
            T=0 if multi_seqs else T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            BK1=BK,
            MULTI_SEQS=multi_seqs,
        )


def chunk_cp_bwd_dh_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    dhm: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    bg: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    context: FLACPContext | None = None,
) -> None:
    """PPU counterpart of chunk_cp_bwd_dh; writes the same [K, V+K] backward summaries."""
    _, T, H, K = q.shape
    HV, V = do.shape[2:]
    BK = triton.next_power_of_2(K)
    k_param = k if bg is None else bg
    # g=None: fall back to merged to keep the gate handling on the benchmarked path
    if context is not None and _bwd_split_worth_it(HV, context, T) and g is not None:
        def grid_s1(meta):
            return (triton.cdiv(V, meta['BLOCK_SIZE']), HV)
        pre_process_bwd_stage1_dh[grid_s1](
            q=q,
            k=k_param,
            w=w,
            g=g,
            gk=gk,
            do=do,
            dhm=dhm,
            dv=dv,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            USE_BG=bg is not None,
        )

        def grid_s2(meta):
            return (triton.cdiv(K, meta['BLOCK_SIZE']), HV)
        pre_process_bwd_stage2_dm_v2[grid_s2](
            k=k_param,
            w=w,
            g=g,
            gk=gk,
            dhm=dhm,
            cu_seqlens=cu_seqlens,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            BK1=BK,
            USE_BG=bg is not None,
        )
    else:
        BLOCK_SIZE = 32 if K <= 64 else 64
        grid = (triton.cdiv(V, BLOCK_SIZE) + triton.cdiv(K, BLOCK_SIZE), HV)
        pre_process_bwd_kernel_merged[grid](
            q=q,
            k=k_param,
            w=w,
            g=g,
            gk=gk,
            do=do,
            dhm=dhm,
            dv=dv,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            BK1=BK,
            BLOCK_SIZE=BLOCK_SIZE,
            USE_BG=bg is not None,
        )


def chunk_gated_delta_rule_fwd_h_pre_process(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    bg: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    initial_state: torch.Tensor | None = None,
    context: FLACPContext | None = None,
    use_graph: bool = False,
) -> torch.Tensor | None:
    if context is None or context.group is None:
        return initial_state
    assert initial_state is None, "When enable CP, the provided initial_state must be None."
    _check_cp_device(k.device)
    rank = dist.get_rank(group=context.group)

    B, _, _, K = k.shape
    HV, V = u.shape[2:]

    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    if context.layout == 'zigzag':
        if use_graph:
            raise NotImplementedError("use_graph is not supported with zigzag CP layout")
        front_num_seqs = context.front_num_seqs
        hm = k.new_zeros(2, HV, K, V + K, dtype=torch.float32)
        if state_v_first:
            initial_state = k.new_zeros(N, HV, V, K, dtype=torch.float32)
        else:
            initial_state = k.new_zeros(N, HV, K, V, dtype=torch.float32)
        # each part exports the affine chain of its last segment, skipped when chain-last
        for i_part, (cu_seqlens_part, is_last) in enumerate(zip(
            (cu_seqlens[front_num_seqs - 1: front_num_seqs + 1], cu_seqlens[-2:]),
            context.is_last_by_part,
        )):
            if not is_last:
                chunk_cp_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    hm=hm[i_part],
                    g=g,
                    gk=gk,
                    bg=bg,
                    v=v,
                    cu_seqlens=cu_seqlens_part,
                    chunk_size=chunk_size,
                )
        ag_hm, _ = all_gather_into_tensor(hm, group=context.group)
        # chain order: rank fronts in ascending order, then rank backs in descending order
        hm_chain = torch.cat([ag_hm[:, 0], ag_hm[:, 1].flip(0)])
        world_size = dist.get_world_size(group=context.group)

        for i_part in range(2):
            if not context.is_first_by_part[i_part]:
                chunk_cp_merge(
                    h=initial_state[0] if i_part == 0 else initial_state[front_num_seqs],
                    ag_hm=hm_chain,
                    num_ranks=context.pre_num_ranks_by_part[i_part],
                    rank=rank if i_part == 0 else 2 * world_size - 1 - rank,
                    state_v_first=state_v_first,
                    forward=True,
                    h_seq_idx=None,
                    use_graph=False,
                )
        return initial_state

    hm = k.new_zeros(HV, K, V + K, dtype=torch.float32)
    if state_v_first:
        initial_state = k.new_zeros(N, HV, V, K, dtype=torch.float32)
    else:
        initial_state = k.new_zeros(N, HV, K, V, dtype=torch.float32)
    cu_seqlens_last = cu_seqlens[-2:]
    if use_graph:
        assert context.pre_num_ranks_dev is not None, "use_graph with CP requires context.pre_num_ranks_dev"
        # skip zero-length tail padding when selecting the last sequence during graph replay
        i_last = (cu_seqlens[1:] > cu_seqlens[:-1]).sum() - 1
        cu_seqlens_last = cu_seqlens.index_select(0, torch.stack((i_last, i_last + 1)))
    # every rank participates during graph replay because host-side flags are frozen at capture
    if use_graph or not context.is_last_rank:
        if IS_PPU and not use_graph:
            # graph replay keeps the upstream kernel: the PPU autotune spaces are not
            # validated under capture, and the summaries are layout-compatible either way
            chunk_cp_fwd_h_ppu(
                k=k,
                w=w,
                u=u,
                hm=hm,
                g=g,
                gk=gk,
                bg=bg,
                v=v,
                cu_seqlens=cu_seqlens_last,
                chunk_size=chunk_size,
            )
        else:
            chunk_cp_fwd_h(
                k=k,
                w=w,
                u=u,
                hm=hm,
                g=g,
                gk=gk,
                bg=bg,
                v=v,
                cu_seqlens=cu_seqlens_last,
                chunk_size=chunk_size,
            )
    ag_hm, _ = all_gather_into_tensor(hm, group=context.group)
    # a zero-rank merge would only re-store the existing zeros
    if use_graph or not context.is_first_rank:
        chunk_cp_merge(
            h=initial_state[0],
            ag_hm=ag_hm,
            num_ranks=context.pre_num_ranks_dev if use_graph else context.pre_num_ranks,
            rank=rank,
            state_v_first=state_v_first,
            forward=True,
            h_seq_idx=None,
            use_graph=use_graph,
        )
    return initial_state


def chunk_gated_delta_rule_bwd_dhu_pre_process(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    bg: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    dht: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    context: FLACPContext | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if context is None or context.group is None:
        return dht, initial_state
    assert dht is None, "When enable CP, the provided dht must be None."
    _check_cp_device(k.device)
    rank = dist.get_rank(group=context.group)

    B, _, _, K = q.shape
    HV, V = do.shape[2:]
    assert K <= 256, "current kernel does not support head dimension being larger than 256."

    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    if context.layout == 'zigzag':
        if use_graph:
            raise NotImplementedError("use_graph is not supported with zigzag CP layout")
        front_num_seqs = context.front_num_seqs
        dhm = q.new_zeros(2, HV, K, V + K, dtype=torch.float32)
        if state_v_first:
            dht = q.new_zeros(N, HV, V, K, dtype=torch.float32)
        else:
            dht = q.new_zeros(N, HV, K, V, dtype=torch.float32)
        # each part exports the backward affine chain of its first segment, skipped when chain-first
        for i_part, (cu_seqlens_part, is_first) in enumerate(zip(
            (cu_seqlens[:2], cu_seqlens[front_num_seqs: front_num_seqs + 2]),
            context.is_first_by_part,
        )):
            if not is_first:
                chunk_cp_bwd_dh(
                    q=q,
                    k=k,
                    w=w,
                    do=do,
                    dv=dv,
                    dhm=dhm[i_part],
                    g=g,
                    gk=gk,
                    bg=bg,
                    scale=scale,
                    cu_seqlens=cu_seqlens_part,
                    chunk_size=chunk_size,
                )
        ag_dhm, _ = all_gather_into_tensor(dhm, group=context.group)
        # chain order: rank fronts in ascending order, then rank backs in descending order
        dhm_chain = torch.cat([ag_dhm[:, 0], ag_dhm[:, 1].flip(0)])
        world_size = dist.get_world_size(group=context.group)

        for i_part in range(2):
            if not context.is_last_by_part[i_part]:
                chunk_cp_merge(
                    h=dht[front_num_seqs - 1] if i_part == 0 else dht[-1],
                    ag_hm=dhm_chain,
                    num_ranks=context.post_num_ranks_by_part[i_part],
                    rank=rank if i_part == 0 else 2 * world_size - 1 - rank,
                    state_v_first=state_v_first,
                    forward=False,
                    h_seq_idx=None,
                    use_graph=False,
                )
        return dht, None

    dhm = q.new_zeros(HV, K, V + K, dtype=torch.float32)
    if state_v_first:
        dht = q.new_zeros(N, HV, V, K, dtype=torch.float32)
    else:
        dht = q.new_zeros(N, HV, K, V, dtype=torch.float32)

    # every rank participates during graph replay because host-side flags are frozen at capture
    if use_graph or not context.is_first_rank:
        if IS_PPU and not use_graph:
            # graph replay keeps the upstream kernel, mirroring the forward guard
            chunk_cp_bwd_dh_ppu(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=dv,
                dhm=dhm,
                g=g,
                gk=gk,
                bg=bg,
                scale=scale,
                cu_seqlens=cu_seqlens[:2],
                chunk_size=chunk_size,
                context=context,
            )
        else:
            chunk_cp_bwd_dh(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=dv,
                dhm=dhm,
                g=g,
                gk=gk,
                bg=bg,
                scale=scale,
                cu_seqlens=cu_seqlens[:2],
                chunk_size=chunk_size,
            )

    ag_dhm, _ = all_gather_into_tensor(dhm, group=context.group)

    # a zero-rank merge would only re-store the existing zeros
    if use_graph or not context.is_last_rank:
        h_seq_idx = None
        h = dht[-1]
        if use_graph:
            assert context.post_num_ranks_dev is not None, "use_graph with CP requires context.post_num_ranks_dev"
            # skip zero-length tail padding when selecting the merge target during graph replay
            h_seq_idx = (cu_seqlens[1:] > cu_seqlens[:-1]).sum() - 1
            h = dht

        chunk_cp_merge(
            h=h,
            ag_hm=ag_dhm,
            num_ranks=context.post_num_ranks_dev if use_graph else context.post_num_ranks,
            rank=rank,
            state_v_first=state_v_first,
            forward=False,
            h_seq_idx=h_seq_idx,
            use_graph=use_graph,
        )

    return dht, None


def compress_h0(h0: torch.Tensor | None, context: FLACPContext) -> torch.Tensor | None:
    if h0 is None or len(context.cu_seqlens) == 2:
        return h0
    if context.layout == 'zigzag':
        if len(context.cu_seqlens) == 3:
            # both parts can carry a cross-rank state
            return h0
        # only the first segment of each part can carry a cross-rank state
        return h0[[0, context.front_num_seqs]]
    # clone so autograd does not retain storage for all local sequences
    return h0[:1].clone()


def expand_h0(h0: torch.Tensor | None, context: FLACPContext) -> torch.Tensor | None:
    if h0 is None or len(context.cu_seqlens) == 2:
        return h0
    B = len(context.cu_seqlens) - 1
    if context.layout == 'zigzag':
        if B == 2:
            return h0
        expanded = h0.new_zeros(B, *h0.shape[1:])
        expanded[[0, context.front_num_seqs]] = h0
        return expanded
    expanded = h0.new_zeros(B, *h0.shape[1:])
    expanded[:1] = h0
    return expanded
