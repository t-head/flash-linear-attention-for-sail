# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_chunk_cumsum
from fla.ops.kda.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2
from fla.ops.utils.ppu import _aiu_enabled_for
from fla.utils import (
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    IS_PPU_M890,
    TRITON_ABOVE_3_6_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

BK_LIST = [32, 64] if check_shared_mem() else [16, 32]
BV_LIST = [64, 128] if check_shared_mem('ampere') else [16, 32]
NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]


def _m890_dqkg_hoist(v, cu_seqlens, chunk_indices, use_graph):
    """Whether the dv2 block of the WY backward may run ahead of the key loop.

    Moving it out of the loop drops the warp-wide barrier that otherwise sits between the
    key-tile dots and their epilogue. It reorders the fp32 db reduction, so db can move in the
    last bits. The kernel itself still decides whether the value axis fits one tile.
    """
    if not IS_PPU_M890 or cu_seqlens is not None or chunk_indices is not None or use_graph:
        return False
    return v.shape[-1] == 128


def _m890_aiu_h(h, dh, cu_seqlens, T, BT):
    """Whether the M890P may stage the dqkg state tiles through the AIU.

    Staging can amplify rounding errors in A_log and bias gradients. Limit it to
    bf16 on the long, chunk-aligned Triton path and on a single partial chunk,
    where ordinary loads regress the bounded gate gradients. The kernel still
    checks that both state axes tile evenly.
    """
    if not IS_PPU_M890 or cu_seqlens is not None:
        return False
    if h.dtype != torch.bfloat16 or dh.dtype != torch.bfloat16:
        return False
    return (T < BT or (T >= 1024 and T % BT == 0)) and _aiu_enabled_for(h, dh)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_dAv(
    q,
    k,
    v,
    A,
    do,
    dv,
    dA,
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
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    do += (bos * HV + i_hv) * V
    dv += (bos * HV + i_hv) * V
    dA += (bos * HV + i_hv) * BT

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_A = tl.arange(0, BT)
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    p_A = A + (bos * HV + i_hv) * BT + o_A[:, None] + o_t[None, :] * (HV*BT)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)

    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0).to(do.dtype.element_ty)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_vT = m_v[:, None] & m_t[None, :]
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_v[:, None] + o_t[None, :] * (HV*V)
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        # [BV, BT]
        b_v = tl.load(p_v, mask=m_vT, other=0.0)
        # [BT, BV]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        # [BT, BT]
        b_dA = tl.dot(b_do, b_v, b_dA)
        # [BT, BV]
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)

    m_dA = m_t[:, None] & (o_A[None, :] < BT)
    p_dA = dA + o_t[:, None] * (HV*BT) + o_A[None, :]
    b_dA = tl.where(o_t[:, None] >= o_t, b_dA * scale, 0.)
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_dA)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BK_LIST
        for BV in BV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
        if not (IS_NVIDIA_HOPPER and BK == 32 and num_warps == 4)
        if not (IS_NVIDIA_SM100 and BK == 32 and num_warps != 2)
    ],
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V'] + (
        ['M890_DQKG', 'ALIGNED', 'M890_AIU_H', 'HEAD_MAJOR'] if IS_PPU_M890 else []
    ),
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_wy_dqkg_fused(
    q,
    k,
    v,
    v_new,
    g,
    beta,
    A,
    h,
    do,
    dh,
    dq,
    dk,
    dv,
    dv2,
    dg,
    db,
    dA,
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
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
    M890_DQKG: tl.constexpr = False,
    ALIGNED: tl.constexpr = False,
    M890_AIU_H: tl.constexpr = False,
    HEAD_MAJOR: tl.constexpr = False,
    STATE_PRECISION: tl.constexpr = None,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if HEAD_MAJOR:
        # blocks dispatch program_id(0)-fastest, so the plain order co-schedules the time
        # chunks of one head, whose h/dh tiles are HV*K*V apart; remapping the flat index
        # co-schedules the heads of one time chunk instead. It only moves which program owns
        # which tile, so no output element changes.
        flat = i_bh * tl.num_programs(0).to(tl.int64) + i_t
        i_t, i_bh = flat // tl.num_programs(1).to(tl.int64), flat % tl.num_programs(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    # the aiu accessor reads whole tiles with no row predicate, so it is only taken where
    # both state axes divide evenly into the tile
    AIU_H: tl.constexpr = M890_AIU_H and K % BK == 0 and V % BV == 0
    DT_H = h.dtype.element_ty
    DT_DH = dh.dtype.element_ty

    # ALIGNED drops the row predicates that are all-true once every chunk is full; a tile that
    # does not divide its axis still needs its column predicate, so it keeps the masked path.
    ALIGNED_K: tl.constexpr = ALIGNED and K % BK == 0
    ALIGNED_V: tl.constexpr = ALIGNED and V % BV == 0

    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    v_new += (bos * HV + i_hv) * V
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    h += (i_tg * HV + i_hv) * K*V
    do += (bos * HV + i_hv) * V
    dh += (i_tg * HV + i_hv) * K*V
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dv += (bos * HV + i_hv) * V
    dv2 += (bos * HV + i_hv) * V
    dg += (bos * HV + i_hv) * K
    db += bos * HV + i_hv
    dA += (bos * HV + i_hv) * BT

    p_beta = beta + o_t * HV
    o_A = tl.arange(0, BT)
    p_A = A + o_A[:, None] + o_t[None, :] * (HV * BT)
    if ALIGNED:
        b_beta = tl.load(p_beta)
        b_A = tl.load(p_A)
    else:
        m_AT = (o_A[:, None] < BT) & m_t[None, :]
        b_beta = tl.load(p_beta, mask=m_t, other=0.0)
        b_A = tl.load(p_A, mask=m_AT, other=0.0)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)

    SINGLE_V_TILE: tl.constexpr = V > 0 and V <= BV
    if SINGLE_V_TILE:
        # a single v tile is independent of the key tile, so load it once instead of once per key tile
        o_v0 = tl.arange(0, BV)
        p_v_new_0 = v_new + o_t[:, None] * (HV*V) + o_v0[None, :]
        p_do_0 = do + o_t[:, None] * (HV*V) + o_v0[None, :]
        p_dv_0 = dv + o_t[:, None] * (HV*V) + o_v0[None, :]
        p_v_0 = v + o_t[:, None] * (HV*V) + o_v0[None, :]
        p_dv2_0 = dv2 + o_t[:, None] * (HV*V) + o_v0[None, :]
        if ALIGNED_V:
            b_v_new_0 = tl.load(p_v_new_0)
            b_do_0 = tl.load(p_do_0)
            b_dv_0 = tl.load(p_dv_0)
        else:
            m_tv0 = m_t[:, None] & (o_v0[None, :] < V)
            b_v_new_0 = tl.load(p_v_new_0, mask=m_tv0, other=0.0)
            b_do_0 = tl.load(p_do_0, mask=m_tv0, other=0.0)
            b_dv_0 = tl.load(p_dv_0, mask=m_tv0, other=0.0)
        if M890_DQKG:
            # dv2 and the dA / db terms it feeds read the v tile only, so the whole block can
            # run once here instead of behind a warp-wide barrier inside the key loop. Moving it
            # lets the compiler reassociate the fp32 db reduction, which shifts db in the last bits.
            if ALIGNED_V:
                b_v_0 = tl.load(p_v_0)
            else:
                b_v_0 = tl.load(p_v_0, mask=m_tv0, other=0.0)
            b_dA = tl.dot(b_dv_0, tl.trans(b_v_0), b_dA)
            b_dvb_0 = tl.dot(b_A, b_dv_0)
            b_db += tl.sum(b_dvb_0 * b_v_0, 1)
            b_dv2_0 = b_dvb_0 * b_beta[:, None]
            if ALIGNED_V:
                tl.store(p_dv2_0, b_dv2_0.to(dv2.dtype.element_ty))
            else:
                tl.store(p_dv2_0, b_dv2_0.to(dv2.dtype.element_ty), mask=m_tv0)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]

        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_g = g + o_t[:, None] * (HV*K) + o_k[None, :]

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_tv = m_t[:, None] & (o_v[None, :] < V)
            m_h = (o_v[:, None] < V) & m_k[None, :]
            if STATE_V_FIRST:
                p_h = h + o_v[:, None] * K + o_k[None, :]
                p_dh = dh + o_v[:, None] * K + o_k[None, :]
            else:
                p_h = h + o_v[:, None] + o_k[None, :] * V
                p_dh = dh + o_v[:, None] + o_k[None, :] * V
            # [BT, BV]
            if SINGLE_V_TILE:
                b_v_new, b_do, b_dv = b_v_new_0, b_do_0, b_dv_0
            else:
                b_v_new = tl.load(v_new + o_t[:, None] * (HV*V) + o_v[None, :], mask=m_tv, other=0.0)
                b_do = tl.load(do + o_t[:, None] * (HV*V) + o_v[None, :], mask=m_tv, other=0.0)
                b_dv = tl.load(dv + o_t[:, None] * (HV*V) + o_v[None, :], mask=m_tv, other=0.0)
            # [BV, BK]
            if AIU_H:
                if STATE_V_FIRST:
                    b_h = tl.aiu_load(h, (i_v * BV, i_k * BK), (BV, BK), (V, K), DT_H, (1, 0))
                    b_dh = tl.aiu_load(dh, (i_v * BV, i_k * BK), (BV, BK), (V, K), DT_DH, (1, 0))
                else:
                    b_h = tl.aiu_load(h, (i_v * BV, i_k * BK), (BV, BK), (V, K), DT_H, (0, 1))
                    b_dh = tl.aiu_load(dh, (i_v * BV, i_k * BK), (BV, BK), (V, K), DT_DH, (0, 1))
            else:
                b_h = tl.load(p_h, mask=m_h, other=0.0)
                b_dh = tl.load(p_dh, mask=m_h, other=0.0)

            b_dgk += tl.sum(b_h * b_dh, axis=0)
            # keep the two b_h dots adjacent: interleaving them with the b_dh dot spills
            # the register file on this kernel
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq, input_precision=STATE_PRECISION)
            b_dw = tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype), b_dw, input_precision=STATE_PRECISION)
            b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk, input_precision=STATE_PRECISION)
            if not (M890_DQKG and SINGLE_V_TILE):
                tl.debug_barrier()  # DO NOT REMOVE THIS LINE!
                if i_k == 0:
                    p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
                    p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]

                    b_v = tl.load(p_v, mask=m_tv, other=0.0)

                    b_dA = tl.dot(b_dv, tl.trans(b_v), b_dA)

                    b_dvb = tl.dot(b_A, b_dv)
                    b_dv2 = b_dvb * b_beta[:, None]
                    b_db += tl.sum(b_dvb * b_v, 1)

                    tl.store(p_dv2, b_dv2.to(p_dv2.dtype.element_ty), mask=m_tv)

        # the key, gate and query tiles are only needed after the value loop, so load them
        # there instead of carrying them through every value tile
        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        if ALIGNED_K:
            b_k = tl.load(p_k)
            b_g = tl.load(p_g).to(tl.float32)
            b_q = tl.load(p_q)
        else:
            b_k = tl.load(p_k, mask=m_tk, other=0.0)
            b_g = tl.load(p_g, mask=m_tk, other=0.0).to(tl.float32)
            b_q = tl.load(p_q, mask=m_tk, other=0.0)

        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * HV*K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)

        b_gk_exp = exp2(b_g)
        b_gb = b_gk_exp * b_beta[:, None]
        b_dgk *= exp2(b_gn)
        b_dq = b_dq * b_gk_exp * scale
        if ALIGNED:
            b_dk = b_dk * exp2(b_gn[None, :] - b_g)
        else:
            b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0)

        b_kg = b_k * b_gk_exp

        b_dw = -b_dw.to(b_A.dtype)
        b_dA = tl.dot(b_dw, tl.trans(b_kg.to(b_A.dtype)), b_dA)

        b_dkgb = tl.dot(b_A, b_dw)
        b_db += tl.sum(b_dkgb * b_kg, 1)

        b_kdk = b_k * b_dk
        b_dgk += tl.sum(b_kdk, axis=0)
        b_dg = b_q * b_dq - b_kdk + m_last[:, None] * b_dgk + b_kg * b_dkgb * b_beta[:, None]
        b_dk = b_dk + b_dkgb * b_gb

        p_dq = dq + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dk = dk + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dg = dg + o_t[:, None] * (HV*K) + o_k[None, :]
        if ALIGNED_K:
            tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty))
            tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty))
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty))
        else:
            tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_tk)
            tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_tk)
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_tk)

    m_A = (o_t[:, None] > o_t[None, :]) if ALIGNED else (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_dA = tl.where(m_A, b_dA * b_beta[None, :], 0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA, 0)

    p_dA = dA + o_t[:, None] * (HV * BT) + o_A[None, :]
    p_db = db + o_t * HV
    if ALIGNED:
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty))
        tl.store(p_db, b_db.to(p_db.dtype.element_ty))
    else:
        m_dA = m_t[:, None] & (o_A[None, :] < BT)
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_dA)
        tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)


@dispatch('kda')
def chunk_kda_bwd_dAv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    A: torch.Tensor | None = None,
    scale: float = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, HV, V = *k.shape, do.shape[2], do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    # H100 can have larger block size
    if check_shared_mem('hopper', k.device.index):
        CONST_TILING = 128
    elif check_shared_mem:
        CONST_TILING = 64
    else:
        CONST_TILING = 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if use_graph:
        dA = get_static_buffer("dAv_dA", (B, T, HV, BT), torch.float, v.device)
        dv = get_static_buffer("dAv_dv", tuple(do.shape), do.dtype, do.device)
    else:
        dA = v.new_empty(B, T, HV, BT, dtype=torch.float)
        dv = torch.empty_like(do)
    grid = (NT, B * HV)
    chunk_kda_bwd_kernel_dAv[grid](
        q=q,
        k=k,
        v=v,
        A=A,
        do=do,
        dv=dv,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_GRAPH=use_graph,
    )
    return dA, dv


@dispatch('kda')
def chunk_kda_bwd_wy_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
):
    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size
    m890_dqkg = _m890_dqkg_hoist(v, cu_seqlens, chunk_indices, use_graph)

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # dq, dk are allocated at HV dimension; caller reduces to H if GVA
    if use_graph:
        dq = get_static_buffer("wy_dq", (B, T, HV, K), torch.float, q.device)
        dk = get_static_buffer("wy_dk", (B, T, HV, K), torch.float, q.device)
        dv2 = get_static_buffer("wy_dv2", tuple(v.shape), v.dtype, v.device)
        dg = get_static_buffer("wy_dg", tuple(g.shape), torch.float, g.device)
        db = get_static_buffer("wy_db", tuple(beta.shape), torch.float, beta.device)
        dA = get_static_buffer("wy_dA", tuple(A.shape), torch.float, A.device)
    else:
        dq = g.new_empty(B, T, HV, K, dtype=torch.float)
        dk = g.new_empty(B, T, HV, K, dtype=torch.float)
        dv2 = torch.empty_like(v)
        dg = torch.empty_like(g, dtype=torch.float)
        db = torch.empty_like(beta, dtype=torch.float)
        dA = torch.empty_like(A, dtype=torch.float)

    # the kernel can drop its row predicates when every chunk is full; this was only measured
    # on M890P, so other platforms keep the masked path
    aligned = IS_PPU_M890 and cu_seqlens is None and T % BT == 0
    head_major = IS_PPU_M890 and cu_seqlens is None and not use_graph
    # Avoid rounding the recomputed state products to TF32. The BF16 decomposition
    # needs ordinary loads here: staging the FP32 tiles via AIU changes the result.
    state_precision = None
    if IS_PPU_M890 and q.dtype != v.dtype and v.dtype == torch.float32:
        state_precision = 'bf16x3' if q.dtype == torch.bfloat16 and TRITON_ABOVE_3_6_0 else 'ieee'

    grid = (NT, B * HV)
    chunk_kda_bwd_kernel_wy_dqkg_fused[grid](
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dv=dv,
        dv2=dv2,
        dg=dg,
        db=db,
        dA=dA,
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
        USE_GRAPH=use_graph,
        M890_DQKG=m890_dqkg,
        ALIGNED=aligned,
        M890_AIU_H=state_precision is None and _m890_aiu_h(h, dh, cu_seqlens, T, BT),
        HEAD_MAJOR=head_major,
        STATE_PRECISION=state_precision,
    )
    dv = dv2
    return dq, dk, dv, db, dg, dA


def chunk_kda_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    g: torch.Tensor | None = None,
    g_org: torch.Tensor | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    use_graph: bool = False,
    chunk_offsets: torch.LongTensor | None = None,
    leaf_dtype: torch.dtype | None = None,
    needs_dA: bool = False,
    **kwargs,
):
    H, HV = q.shape[2], v.shape[2]
    G = HV // H

    # Rounding the two FP32 boundary states before the signed gate reduction
    # can dominate the A_log gradient when the contributions cancel.
    precise_boundaries = (
        IS_PPU_M890 and safe_gate and use_gate_in_kernel
        and A_log is not None and needs_dA
        and initial_state is not None and dht is not None
        and initial_state.dtype == dht.dtype == torch.float32
        and cp_context is None and not use_graph and not disable_recompute
        and q.dtype == k.dtype == v.dtype and q.dtype in (torch.bfloat16, torch.float16)
    )
    if disable_recompute is False:
        if precise_boundaries and q.shape[1] <= chunk_size:
            k, v, beta, Akk, do = k.float(), v.float(), beta.float(), Akk.float(), do.float()
        if use_gate_in_kernel:
            g = kda_gate_chunk_cumsum(
                g=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=RCP_LN2,
                chunk_size=chunk_size,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                lower_bound=lower_bound,
                use_graph=use_graph,
            )
        w, u, qg, kg = recompute_w_u_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            A=Akk,
            gk=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
        if cp_context is not None:
            # Restore the full initial_state tensor from the compressed version.
            # Only the first sequence's state is non-zero as it's the only one that could be cross-rank.
            initial_state = expand_h0(initial_state, context=cp_context)
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )
    else:
        w, u, qg, kg, v_new, h = kwargs["w"], kwargs["u"], kwargs["qg"], kwargs["kg"], kwargs["v_new"], kwargs["h"]
        if cp_context is not None:
            # Restore the full initial_state tensor from the compressed version.
            # Only the first sequence's state is non-zero as it's the only one that could be cross-rank.
            initial_state = expand_h0(initial_state, context=cp_context)

    # dAqk = do @ v.T
    # dv = A @ do
    dAqk, dv = chunk_kda_bwd_dAv(
        q=q,
        k=k,
        v=v_new,
        do=do,
        A=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )

    if cp_context is not None:
        # initial_state is None in the CP mode
        # We only need to compute dht of current rank and pass it to the backward kernel
        dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
            q=qg,
            k=kg,
            w=w,
            do=do,
            dv=dv,
            gk=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            dht=dht,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            use_graph=use_graph,
        )

    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=qg,
        k=kg,
        w=w,
        gk=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        state_v_first=state_v_first,
    )

    dq, dk, dv, db, dg, dAkk = chunk_kda_bwd_wy_dqkg_fused(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        state_v_first=state_v_first,
        use_graph=use_graph,
    )

    dq, dk, db, dg = chunk_kda_bwd_intra(
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        use_graph=use_graph,
        leaf_dtype=leaf_dtype,
    )

    # For GVA, reduce dq and dk from [B, T, HV, K] back to [B, T, H, K]
    if HV > H:
        dq = dq.view(*dq.shape[:2], H, G, dq.shape[-1]).sum(dim=3)
        dk = dk.view(*dk.shape[:2], H, G, dk.shape[-1]).sum(dim=3)

    dA, dbias = None, None
    dg = chunk_local_cumsum(
        dg,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
        # a reverse scan over reversed rows is much cheaper here, and only this path has been
        # validated against the reference with it
        flip_reverse=True,
    )
    if precise_boundaries and cu_seqlens is None and q.shape[1] > chunk_size:
        # A short final chunk can pass a large part of dht into its predecessor.
        # Recompute them together to avoid rounding that intermediate state.
        # The inner call uses scanned gates so the gate derivative runs only once.
        nt = h.shape[1]
        tail = nt - (2 if q.shape[1] % chunk_size else 1)
        boundaries = ((0, 1), (tail, nt)) if tail else ((0, nt),)
        for start, end in boundaries:
            s = slice(start * chunk_size, end * chunk_size)
            edge_dg = chunk_kda_bwd(
                q=q[:, s].contiguous(),
                k=k[:, s].float().contiguous(),
                v=v[:, s].float().contiguous(),
                beta=beta[:, s].float().contiguous(),
                Aqk=Aqk[:, s].contiguous(),
                Akk=Akk[:, s].float().contiguous(),
                scale=scale,
                initial_state=initial_state if start == 0 else h[:, start].float().contiguous(),
                do=do[:, s].float().contiguous(),
                dht=dht if end == nt else dh[:, end - 1].float().contiguous(),
                g=g[:, s].contiguous(),
                state_v_first=state_v_first,
                chunk_size=chunk_size,
                safe_gate=True,
                use_gate_in_kernel=False,
            )[4]
            dg[:, s].copy_(edge_dg)
    if use_gate_in_kernel:
        dg, dA, dbias = kda_gate_bwd(
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            dyg=dg,
            lower_bound=lower_bound,
        )

    return dq, dk, dv, db, dg, dh0, dA, dbias
