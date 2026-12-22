# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Chunk output and backward kernels for PPU (T-Head ZW boards).

PPU variant of the shared chunk_o kernels: a widened fwd_o sweep, a pinned
dv_local launch config, and a split-dw dqkwg with autotuned BK and NK_MAX dg.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import AutotuneKey, fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.ops.utils.ppu import _IS_AIU_ENABLED, sum_group_heads
from fla.utils import IS_PPU_810E, IS_PPU_M890, autotune_cache_kwargs

# Minimum BK value in chunk_bwd_kernel_dqkwg autotune configs.
# Must match the smallest BK in the autotune configs below.
# Used to allocate dg with NK_MAX = cdiv(K, BK_MIN) slices.
_DQKWG_BK_MIN = 64
_M890_AIU = tl.constexpr(IS_PPU_M890 and _IS_AIU_ENABLED)
_ON_810E = tl.constexpr(IS_PPU_810E)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 128]
        for BV in [128]
        for num_warps in [4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    g_gamma,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    FOLD_O_SCALE: tl.constexpr,
    FULL_TILES: tl.constexpr = False,
    PRELOAD_V: tl.constexpr = False,
):
    AIU_STATE: tl.constexpr = (
        _M890_AIU and not STATE_V_FIRST and h.dtype.element_ty == tl.bfloat16
        and BT == 64 and K == 128 and BK == 32 and V == 128 and BV == V
    )
    QK_FIRST: tl.constexpr = AIU_STATE and H < HV and USE_G and q.dtype.element_ty == tl.bfloat16

    DENSE_ROWS: tl.constexpr = (
        _ON_810E and H == HV and HV == 16 and K == 128 and V == 128 and BT == 64 and BK == K and BV == V
        and USE_G and not USE_G_GAMMA and not STATE_V_FIRST
        and q.dtype.element_ty == tl.bfloat16 and k.dtype.element_ty == tl.bfloat16
        and v.dtype.element_ty == tl.bfloat16 and h.dtype.element_ty == tl.bfloat16
    )
    # FULL_TILES is only set for non-varlen launches with T % BT == 0, so every
    # token mask is provably all-true and can be dropped at compile time.
    FULL_K: tl.constexpr = FULL_TILES and K % BK == 0
    FULL_V: tl.constexpr = FULL_TILES and V % BV == 0
    AIU_V: tl.constexpr = (
        _M890_AIU and H < HV and HV <= 32 and BK == 32 and V == BV and V == 128
        and K == 128 and BT == 64 and v.dtype.element_ty == tl.bfloat16
    )
    PRELOAD_V_EARLY: tl.constexpr = PRELOAD_V and not AIU_V
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    HEAD_MAJOR: tl.constexpr = QK_FIRST and HV >= 6 and HV <= 32 and k.dtype.element_ty == tl.bfloat16
    if HEAD_MAJOR:
        # schedule adjacent value heads together to reuse their shared Q/K rows
        index = i_h * tl.num_programs(0).to(tl.int64) + i_t
        i_t, i_h = index // HV, index % HV

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # keep the global state index when rebasing token pointers
    if HEAD_MAJOR or DENSE_ROWS or (
        _ON_810E and H < HV and HV >= 8 and HV <= 32 and BT == 64 and K == 128 and V == 128
        and k.dtype.element_ty == tl.bfloat16
    ):
        bos += i_t * BT
        T -= i_t * BT
        i_t = 0

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    v += (bos * HV + i_h) * V
    o += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K*V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    if PRELOAD_V_EARLY:
        # v_new does not depend on the state loop; issue its load first so the
        # memory latency overlaps the q/k/h loads and the dots below.
        p_v_early = v + o_t[:, None] * (HV*V) + o_v[None, :]
        if FULL_TILES and FULL_V:
            b_v = tl.load(p_v_early)
        elif FULL_TILES:
            b_v = tl.load(p_v_early, mask=(o_v < V)[None, :], other=0.0)
        else:
            b_v = tl.load(p_v_early, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (H*K)
        if STATE_V_FIRST:
            p_h = h + o_v[:, None] * K + o_k[None, :]
            m_h = (o_v[:, None] < V) & m_k[None, :]
        else:
            p_h = h + o_k[:, None] * V + o_v[None, :]
            m_h = m_k[:, None] & (o_v[None, :] < V)
        # [BT, BK]
        if FULL_TILES and FULL_K:
            b_q = tl.load(p_q)
            # [BK, BT]
            b_k = tl.load(p_k)
        elif FULL_TILES:
            b_q = tl.load(p_q, mask=m_k[None, :], other=0.0)
            b_k = tl.load(p_k, mask=m_k[:, None], other=0.0)
        else:
            b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0.0)
            # [BK, BT]
            b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        if AIU_STATE:
            b_h = tl.aiu_load(h, (i_k * BK, 0), (BK, BV), (K, V), tl.bfloat16, (1, 0))
        elif FULL_K and FULL_V:
            b_h = tl.load(p_h)
        else:
            b_h = tl.load(p_h, mask=m_h, other=0.0)

        # overlap the independent QK product with the state load
        if QK_FIRST or DENSE_ROWS:
            b_A = tl.dot(b_q, b_k, b_A)
        # [BT, BK] @ [BK, BV] -> [BT, BV]
        if STATE_V_FIRST:
            b_o = tl.dot(b_q, tl.trans(b_h), b_o)
        else:
            b_o = tl.dot(b_q, b_h, b_o)
        if not QK_FIRST and not DENSE_ROWS:
            b_A = tl.dot(b_q, b_k, b_A)

    if USE_G:
        g += bos * HV + i_h
        p_g = g + o_t * HV
        if FULL_TILES:
            b_g = tl.load(p_g)
        else:
            b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_o = b_o * exp2(b_g)[:, None]
        b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_o = b_o * exp2(b_g)[:, None]
        b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
    if FULL_TILES:
        m_A = o_t[:, None] >= o_t[None, :]
    else:
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
    p_o = o + o_t[:, None] * (HV*V) + o_v[None, :]

    if AIU_V:
        p_rows = v + i_t * BT * (HV*V)
        b_v = tl.aiu_load(p_rows, (0, 0), (BT, BV), (T - i_t * BT, HV*V), tl.bfloat16, (1, 0))
    elif not PRELOAD_V_EARLY:
        if FULL_TILES and FULL_V:
            b_v = tl.load(p_v)
        elif FULL_TILES:
            b_v = tl.load(p_v, mask=(o_v < V)[None, :], other=0.0)
        else:
            b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    if FOLD_O_SCALE:
        # Accumulate A@v into b_o and scale the sum once, so a second [BT, BV]
        # fp32 temporary is not live alongside the inter-chunk accumulator.
        # On 810E the folded form wins at the power-of-two value-head counts but
        # regresses under GQA at HV=24, so the launcher drops it there and above
        # HV=32; the separate form below is the faster one in those regions.
        b_o = tl.dot(b_A.to(b_v.dtype), b_v, b_o) * scale
    else:
        # to fix mma -> mma layout conversion
        # already solved by triton v3.2 or higher
        b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    if FULL_TILES and FULL_V:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty))
    elif FULL_TILES:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=(o_v < V)[None, :])
    else:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :])


def _prune_dqkwg_configs(configs, named_args, **kwargs):
    """For large K (>192) prefer BK=128 to reduce the number of K tiles and
    the associated bf16 dot accumulation error in dk."""
    K = kwargs.get('K', 0)
    if K > 192:
        return [c for c in configs if c.kwargs.get('BK', 64) >= 128]
    return configs


def _dqkwg_autotune_configs():
    """dqkwg candidate space; the PPU boards add narrow-V BK=128 tiles.

    BK=128 halves NK and with it the per-program prologue/epilogue (the [BT,BT]
    b_ds masking/exp2 and the q/k loads). Wide V tiles stage enough shared memory
    to cap residency at one block per CU; narrow V tiles leave room for two.
    On M890 the epilogue q/k load (QK_EPILOGUE) keeps those tiles out of the loop
    staging, so the wide BV tile fits as well and wins. On 810E the hoisted dg
    reduction (HOIST_DG) additionally makes BV=16 pay: it removes the per-iteration
    cross-warp reduction that would otherwise scale with the doubled V-loop trip
    count.
    """
    configs = [
        triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=ns, maxnreg=mr)
        for ns in [2, 3, 4, 5, 6]
        for mr in [128, 192, 255]
    ] + [
        triton.Config({'BK': 64, 'BV': 128}, num_warps=8, num_stages=ns, maxnreg=mr)
        for ns in [5, 6]
        for mr in [192]
    ]
    if IS_PPU_M890:
        # Only measured winners are listed: every extra candidate is compiled and
        # benchmarked on the first call at a new autotune key.
        configs += [
            triton.Config({'BK': 128, 'BV': 32}, num_warps=8, num_stages=ns, maxnreg=mr)
            for ns in [3, 4]
            for mr in [128, 192]
        ]
    if IS_PPU_810E:
        # Both variants won measured 810E shapes. BV=16 only pays together with
        # the hoisted dg reduction (HOIST_DG): the narrower V tile doubles the
        # loop trip count, so the per-iteration cross-warp reduction it removes
        # is what makes the smaller staging buffers worthwhile.
        configs += [
            triton.Config({'BK': 128, 'BV': 32}, num_warps=8, num_stages=4, maxnreg=128),
            triton.Config({'BK': 128, 'BV': 16}, num_warps=8, num_stages=6, maxnreg=128),
        ]
    return configs


def _dw_autotune_configs():
    """dw candidate space.

    M890P pins the steady-state launch geometry (nw=4/ns=3, BV=64): the kernel
    is memory-pipe bound and the runtime pick among near-tied configs is
    unstable, so the pick is forced rather than benchmarked. BK is pruned to the
    K tile so non-128 K still adapts. 810E keeps the full sweep it was tuned on.
    """
    if IS_PPU_M890:
        return [
            triton.Config({'BK': bk, 'BV': 64}, num_warps=4, num_stages=3)
            for bk in [64, 128]
        ]
    return [
        triton.Config({'BK': bk, 'BV': bv}, num_warps=nw, num_stages=ns)
        for bk in [64, 128] for bv in [32, 64, 128]
        for nw in [4, 8] for ns in [2, 3, 4]
    ]


def _prune_dw_configs(configs, named_args, **kwargs):
    """Force the M890P dw pick to the K-matched tile, skipping the device sweep."""
    if IS_PPU_M890:
        bk = min(max(triton.next_power_of_2(kwargs.get('K', 128)), 16), 128)
        sel = [c for c in configs if c.kwargs.get('BK') == bk]
        if sel:
            return sel
    return configs


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_dw_autotune_configs(),
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_dw_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dw(
    dv,
    h,
    dw,
    cu_seqlens,
    chunk_indices,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    if HEAD_MAJOR:
        # Blocks dispatch program_id(0)-fastest, so the plain order co-schedules the K
        # tiles and time chunks of one head, whose dv/h rows are far apart. Head-major
        # order co-schedules the heads of one (K tile, chunk) instead: adjacent heads
        # read adjacent dv and h rows. Each block still does the same work.
        nk = tl.cdiv(K, BK)
        n0 = tl.num_programs(0).to(tl.int64)
        nbh = tl.num_programs(1).to(tl.int64)
        lin = i_bh * n0 + i_t * nk + i_k
        i_bh = lin % nbh
        i_k, i_t = (lin // nbh) % nk, (lin // nbh) // nk
    i_b, i_h = i_bh // HV, i_bh % HV

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    dv += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K * V
    dw += (bos * HV + i_h) * K

    o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_qk = m_t[:, None] & m_k[None, :]
    if TRANSPOSED:
        # Accumulate dw^T so h is read in its native [K, V] order; the transpose
        # moves to the small dv operand and the store stays coalesced along K.
        b_dw = tl.zeros([BK, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_hv = m_t[:, None] & m_v[None, :]
            p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
            if STATE_V_FIRST:
                p_h = h + o_v[None, :] * K + o_k[:, None]
            else:
                p_h = h + o_v[None, :] + o_k[:, None] * V
            m_h = m_k[:, None] & m_v[None, :]
            # [BT, BV]
            b_dv = tl.load(p_dv, mask=m_hv, other=0.0)
            # [BK, BV]
            b_h = tl.load(p_h, mask=m_h, other=0.0)
            # [BK, BV] @ [BV, BT] -> [BK, BT]
            b_dw += tl.dot(b_h.to(b_dv.dtype), tl.trans(b_dv))
        p_dw = dw + o_k[:, None] + o_t[None, :] * (HV*K)
        tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_k[:, None] & m_t[None, :])
    else:
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V
            m_hv = m_t[:, None] & m_v[None, :]
            p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
            if STATE_V_FIRST:
                p_h = h + o_v[:, None] * K + o_k[None, :]
            else:
                p_h = h + o_v[:, None] + o_k[None, :] * V
            m_h = m_v[:, None] & m_k[None, :]
            # [BT, BV]
            b_dv = tl.load(p_dv, mask=m_hv, other=0.0)
            # [BV, BK]
            b_h = tl.load(p_h, mask=m_h, other=0.0)
            # [BT, BV] @ [BV, BK] -> [BT, BK]
            b_dw += tl.dot(b_dv, b_h.to(b_dv.dtype))

        p_dw = dw + o_t[:, None] * (HV*K) + o_k[None, :]
        tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_qk)


@triton.jit
def _gated_qk_dot(ds, x):
    # TF32 rounding of Q or K breaks cancellation in the FP32 gate gradient.
    if x.dtype == tl.float32:
        return tl.dot(ds, x, input_precision='ieee')
    return tl.dot(ds, x)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_DW': lambda args: args['dw'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'QK_EPILOGUE': lambda args: IS_PPU_M890,
})
@fla_cache_autotune(
    configs=_dqkwg_autotune_configs(),
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_G_GAMMA', 'USE_DW', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_dqkwg_configs},
    restore_value=['dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dqkwg(
    q,
    k,
    v,
    g,
    g_gamma,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_DW: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    QK_EPILOGUE: tl.constexpr,
    HOIST_DG: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV

    # The dg hoist only pays when the V loop has multiple trips; at BV >= V it
    # would just hold a register tile for a single reduction.
    HOIST: tl.constexpr = HOIST_DG.value and (V.value > BV.value)

    all = (B * T).to(tl.int64)
    FULL_STATE: tl.constexpr = (
        USE_G and not USE_DW and not STATE_V_FIRST and HV <= 32
        and (H < HV or (_ON_810E and H == HV and HV == 16 and not USE_G_GAMMA))
        and K == 128 and V == 128 and BT == 64 and BK == K and BV == V
        and q.dtype.element_ty == tl.bfloat16 and k.dtype.element_ty == tl.bfloat16
        and v.dtype.element_ty == tl.bfloat16 and do.dtype.element_ty == tl.bfloat16
    )
    WIDE_GROUP: tl.constexpr = _ON_810E and FULL_STATE
    EARLY_STATE: tl.constexpr = WIDE_GROUP and IS_VARLEN and not USE_G_GAMMA
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        # the global chunk index locates both states before the sequence bounds are known
        if EARLY_STATE:
            state_start = (i_tg.to(tl.int64) * HV + i_h) * K*V
            state_offsets = tl.arange(0, BV)[:, None] + tl.arange(0, BK)[None, :] * V
            early_h = tl.load(h + state_start + state_offsets, cache_modifier='.cg')
            early_dh = tl.load(dh + state_start + state_offsets, cache_modifier='.cg')
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    v += (bos * HV + i_h) * V
    do += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K*V
    dh += (i_tg * HV + i_h).to(tl.int64) * K*V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq += (bos * HV + i_h) * K
    dk += (bos * HV + i_h) * K

    # for delta rule only (computed in the dedicated chunk_bwd_kernel_dw)
    if USE_DW:
        dw += (bos * HV + i_h) * K
        dv += (bos * HV + i_h) * V

    if USE_G:
        dg += i_k * all * HV
        b_dg_last = tl.zeros([1], dtype=tl.float32) if USE_G else None
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - i_t * BT)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32) if USE_DW else None
    # On 810E, accumulate the h*dh product in registers and reduce once after the
    # V loop: the per-iteration full reduction costs a cross-warp smem round trip
    # and barrier inside the loop. Same fp32 precision, different summation order.
    b_hd = tl.zeros([BV, BK], dtype=tl.float32) if (USE_G and HOIST) else None

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_qk = m_t[:, None] & m_k[None, :]
    if not QK_EPILOGUE:
        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        if not WIDE_GROUP:
            b_q = tl.load(p_q, mask=m_qk, other=0.0)
            b_k = tl.load(p_k, mask=m_qk, other=0.0)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_hv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
        if STATE_V_FIRST:
            p_h = h + o_v[:, None] * K + o_k[None, :]
            p_dh = dh + o_v[:, None] * K + o_k[None, :]
        else:
            p_h = h + o_v[:, None] + o_k[None, :] * V
            p_dh = dh + o_v[:, None] + o_k[None, :] * V
        m_h = m_v[:, None] & m_k[None, :]
        # [BT, BV]
        b_v = tl.load(p_v, mask=m_hv, other=0.0, cache_modifier='.cg')
        b_do = tl.load(p_do, mask=m_hv, other=0.0, cache_modifier='.cg')
        # [BV, BK]
        if EARLY_STATE:
            b_h, b_dh = early_h, early_dh
        else:
            b_h = tl.load(p_h, mask=m_h, other=0.0, cache_modifier='.cg')
            b_dh = tl.load(p_dh, mask=m_h, other=0.0, cache_modifier='.cg')
        if USE_G:
            if HOIST:
                b_hd += b_h * b_dh
            else:
                b_dg_last += (tl.sum(b_h * b_dh))
        # [BT, BV] @ [BV, BT] -> [BT, BT]
        b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)
        if USE_DW:
            p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
            b_dv = tl.load(p_dv, mask=m_hv, other=0.0, cache_modifier='.cg')
            b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype), b_dw)

    if USE_G and HOIST:
        b_dg_last += tl.sum(b_hd)

    if QK_EPILOGUE:
        # q/k are only consumed in the gated epilogue. Loading them here keeps
        # their tiles out of the V-loop shared-memory staging, so a wide BV tile
        # no longer caps residency at one block per CU.
        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_qk, other=0.0)
        b_k = tl.load(p_k, mask=m_qk, other=0.0)

    if USE_DW:
        p_dw = dw + o_t[:, None] * (HV*K) + o_k[None, :]
        tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), mask=m_qk)

    p_dq = dq + o_t[:, None] * (HV*K) + o_k[None, :]
    p_dk = dk + o_t[:, None] * (HV*K) + o_k[None, :]

    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G:
        g += bos * HV + i_h
        dg += bos * HV + i_h
        p_g = g + o_t * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * HV)
        # precompute exp2 values to eliminate redundant exp2() calls
        b_g_exp = exp2(b_g)
        b_dg_last *= exp2(b_g_last)

        b_ds = tl.where(m_A, b_ds * exp2(b_g[:, None] - b_g[None, :]) * scale, 0)
        if WIDE_GROUP:
            b_k = tl.load(p_k, mask=m_qk, other=0.0)
        b_ds = b_ds.to(b_k.dtype)
        if WIDE_GROUP:
            # finish the key reduction before loading the query tile
            b_dk = b_dk * tl.where(m_t, exp2(-b_g + b_g_last), 0)[:, None]
            b_dg_last += tl.sum(b_dk * b_k)
        b_dq = b_dq * b_g_exp[:, None] * scale + _gated_qk_dot(b_ds, b_k)
        if WIDE_GROUP:
            b_q = tl.load(p_q, mask=m_qk, other=0.0)
        if not _ON_810E:
            b_dg = tl.sum(b_q * b_dq, axis=1)

        if not WIDE_GROUP:
            b_dk = b_dk * tl.where(m_t, exp2(-b_g + b_g_last), 0)[:, None]
            b_dg_last += tl.sum(b_dk * b_k)
        b_dk += _gated_qk_dot(tl.trans(b_ds), b_q)
        if _ON_810E:
            # combine the fp32 terms before the cross-warp reduction
            b_dg = tl.sum(b_q * b_dq - b_k * b_dk, axis=1)
        else:
            b_dg -= tl.sum(b_k * b_dk, axis=1)

        p_dg = dg + o_t * HV
        # reverse cumsum runs in a separate kernel to avoid a Triton compiler issue.
        b_dg = tl.where(o_t < min(i_t * BT + BT, T) - 1, b_dg, b_dg + b_dg_last)
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_qk)
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)

    elif USE_G_GAMMA:
        b_dq = b_dq * exp2(b_g)[:, None] * scale
        b_dk = b_dk * tl.where(m_t, exp2(-b_g + b_g_last), 0)[:, None]
        b_ds = tl.where(m_A, b_ds * exp2(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds = b_ds.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_ds, b_k, b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, b_dk)
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_qk)

    else:
        b_ds = tl.where(m_A, b_ds, 0)
        b_ds = b_ds.to(b_k.dtype)
        b_dq = tl.dot(b_ds, b_k, b_dq)
        b_dk += tl.dot(tl.trans(b_ds), b_q) * scale
        b_dq *= scale
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_qk)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_qk)


def _dv_local_autotune_kwargs():
    """Autotune options for `chunk_bwd_kernel_dv_local`.

    PPU pins one launch config and takes BK/BV from `chunk_bwd_dv_local` instead of benchmarking
    them: the runtime pick is unstable there (the same H128/T16384 shape lands on configs worth
    1.44 ms and 1.90 ms in different processes), while the pinned tiling holds at 1.21 ms.
    """
    # num_warps=2 beats 4 by ~20% on PPU for every tiling of the 32/64/128 sweep
    return {
        'configs': [triton.Config({}, num_warps=2, num_stages=3)],
        'key': ['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV', 'USE_G'],
    }


def _dv_local_tile_kwargs(K, V):
    """Pin one K block and two V blocks for the PPU dv_local sweep."""
    # one K block and two V blocks; the 16-wide floor keeps small heads on a single block
    return {
        'BK': min(max(triton.next_power_of_2(K), 16), 128),
        'BV': min(max(triton.next_power_of_2(V) // 2, 16), 64),
    }


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'USE_A': lambda args: args['A'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    **_dv_local_autotune_kwargs(),
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dv_local(
    q,
    k,
    g,
    g_gamma,
    A,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_A: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if HEAD_MAJOR:
        # Blocks dispatch program_id(0)-fastest, so the plain order co-schedules NT time
        # chunks of one head. Head-major order co-schedules the heads of one time chunk
        # instead: they share the GQA group's q/k rows and their do/dv rows are adjacent.
        # Each block still does the same work.
        nt = tl.num_programs(0).to(tl.int64)
        i_b, i_h = i_bh // HV, i_bh % HV
        lin = i_h * nt + i_t
        i_t, i_bh = lin // HV, i_b * HV + lin % HV
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    FULL_K_DV: tl.constexpr = (
        H < HV and HV > 4 and USE_G and not USE_G_GAMMA and not USE_A
        and BK == K and K == 128 and BV == 64 and V == 128 and BT == 64
        and k.dtype.element_ty == tl.bfloat16 and q.dtype.element_ty == tl.bfloat16
        and do.dtype.element_ty == tl.bfloat16
    )
    EARLY_DECAY: tl.constexpr = _ON_810E and FULL_K_DV and HV <= 16
    LOCAL_ROWS: tl.constexpr = (
        _ON_810E and H < HV and HV == 32 and K == 128 and V == 128 and BT == 64
        and do.dtype.element_ty == tl.bfloat16
    )
    if EARLY_DECAY or LOCAL_ROWS:
        bos += i_t * BT
        T -= i_t * BT
        i_t = 0

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    # a full key tile needs masking only along the token axis
    STAGE_DV: tl.constexpr = _M890_AIU and FULL_K_DV and HV <= 32
    if USE_A:
        p_A = A + (bos * HV + i_h) * BT + tl.arange(0, BT)[:, None] + o_t[None, :] * (HV*BT)
        b_A = tl.load(p_A, mask=m_t[None, :], other=0.0)
    else:
        if USE_G:
            g += bos * HV + i_h
            p_g = g + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0)
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)

        if EARLY_DECAY:
            b_decay = exp2(b_g[None, :] - b_g[:, None])
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            if STAGE_DV:
                row = i_t * BT
                p_k = k + row * (H*K)
                p_q = q + row * (H*K)
                b_k = tl.aiu_load(p_k, (0, 0), (BT, BK), (T - row, H*K), tl.bfloat16, (1, 0))
                b_q = tl.aiu_load(p_q, (0, 0), (BK, BT), (H*K, T - row), tl.bfloat16, (0, 1))
            else:
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
                p_q = q + o_k[:, None] + o_t[None, :] * (H*K)
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0.0)
                b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0.0)
            b_A += tl.dot(b_k, b_q) * scale
        if EARLY_DECAY:
            b_A *= b_decay
        elif USE_G or USE_G_GAMMA:
            b_A *= exp2(b_g[None, :] - b_g[:, None])
    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0).to(do.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def chunk_fwd_o_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, K, V, HV = *q.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    # Compile-time gate (M890P only; 810E unverified): both the full-tile
    # specialization and the early value load require non-varlen launches
    # with T % BT == 0 (bit-exact scheduling only). Varlen/tail launches keep
    # the original masked path; other archs keep the exact base compilation
    # (the new constexprs fold to dead branches).
    borrow_fwd = IS_PPU_M890
    full_tiles = borrow_fwd and cu_seqlens is None and T % BT == 0

    o = torch.empty_like(v)
    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * HV)
    chunk_fwd_kernel_o[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        g_gamma=g_gamma,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        FOLD_O_SCALE=IS_PPU_M890 or (IS_PPU_810E and HV <= 32 and not (HV == 24 and H < HV)),
        FULL_TILES=full_tiles,
        PRELOAD_V=full_tiles,
    )
    return o


def chunk_bwd_dv_local_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    from fla.utils import IS_PPU_810E, IS_PPU_M890

    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dv = torch.empty_like(do)
    grid = (NT, B * HV)
    chunk_bwd_kernel_dv_local[grid](
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        A=A,
        do=do,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        # Head-major dispatch needs enough value heads per chunk to pay off;
        # at small HV the reordered window regresses in the full bwd pipeline.
        HEAD_MAJOR=IS_PPU_M890 or (IS_PPU_810E and HV >= 8),
        **_dv_local_tile_kwargs(K, V),
    )
    return dv


def chunk_bwd_dqkwg_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # BK is autotuned; allocate dg with NK_MAX to accommodate all BK configs.
    # Dynamic grid: each config uses its own NK = cdiv(K, BK), no extra programs.
    # restore_value only clones dg and copies it back around autotune benchmarking;
    # the slices [NK, NK_MAX) that a config does not write are zeroed by the explicit
    # zero-fill below. On a warm cache hit no benchmark runs, so a config with
    # NK == NK_MAX stores every slice and that zero-fill is dead: skip it.
    NK_MAX = triton.cdiv(K, _DQKWG_BK_MIN)
    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dg = torch.empty(NK_MAX, *g.shape, dtype=torch.float32, device=g.device) if g is not None else None
    dw = torch.empty_like(w) if w is not None else None

    def grid(meta):
        return (triton.cdiv(K, meta['BK']) * NT, B * HV)

    # Compute dw in a dedicated kernel to reduce the register pressure of the main
    # dqkwg kernel (removes the b_dw accumulator and the b_dv load from its V loop).
    if w is not None:
        chunk_bwd_kernel_dw[grid](
            dv=dv,
            h=h,
            dw=dw,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            B=B,
            T=T,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
            # Transposed accumulator: the native-order h load cuts shared-memory
            # staging conflicts. It pays only at large HV; below that the
            # narrow-BV native body stays faster.
            TRANSPOSED=IS_PPU_810E and HV >= 32,
            HEAD_MAJOR=IS_PPU_810E or (IS_PPU_M890 and HV >= 16),
        )

    dqkwg_kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        g_gamma=g_gamma,
        h=h,
        do=do,
        dh=dh,
        dw=None,
        dq=dq,
        dk=dk,
        dv=None,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        HOIST_DG=IS_PPU_810E,
    )
    if dg is not None:
        # Reconstruct the autotuner's cache key (launch kwargs + heuristic flags,
        # in the order triton.heuristics appends them) to read the chosen config.
        # A miss zero-fills, and so does any case where the launch may still settle on
        # a different config: should_check_fla_cache() is true in FLA_CACHE_MODE=always
        # even on a warm cache, and a rejected disk config pops the entry and re-sweeps.
        # A wider BK writes fewer dg slices, so the skip is only safe when the config
        # read here is the one that will run. An absent BK is unknown, not narrowest.
        # Varlen always zero-fills: stores are masked to each sequence, so rows past
        # cu_seqlens[-1] would stay uninitialized, and reading that bound costs a sync.
        autotuner = chunk_bwd_kernel_dqkwg.fn
        key_kwargs = dict(
            dqkwg_kwargs,
            USE_G=g is not None,
            USE_G_GAMMA=g_gamma is not None,
            USE_DW=False,
            IS_VARLEN=cu_seqlens is not None,
        )
        key = AutotuneKey.build(autotuner.arg_names, autotuner.keys, (), key_kwargs)
        best = autotuner.cache.get(key.autotune_key)
        bk = best.kwargs.get('BK') if best is not None else None
        if (cu_seqlens is not None or bk is None or triton.cdiv(K, bk) != NK_MAX
                or autotuner.should_check_fla_cache(key)):
            dg.zero_()
    chunk_bwd_kernel_dqkwg[grid](**dqkwg_kwargs)

    if H != HV:
        dq = sum_group_heads(dq, HV // H)
        dk = sum_group_heads(dk, HV // H)
    if dg is not None:
        if IS_PPU_M890 and NK_MAX == 1:
            # Single K tile: reducing over one slice is a copy, so take the
            # contiguous view instead of launching a sum kernel (bit-identical).
            dg = dg[0]
        else:
            dg = dg.sum(0)
    return dq, dk, dw, dg
