# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_BF16X3_SUPPORTED, IS_NPU, IS_NVIDIA, autotune_cache_kwargs, check_shared_mem, device_torch_lib

# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BK', 'NC', 'BT', 'HV'],
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    total_tokens = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_ck = m_c[:, None] & m_k[None, :]
    m_dAf = m_c[:, None] & (o_i[None, :] < BT)
    p_g = g + o_c[:, None] * (HV*K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_ck, other=0.0).to(tl.float32)

    p_b = beta + o_c * HV
    b_b = tl.load(p_b, mask=m_c, other=0.0)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        # [1, BK]
        b_gn = tl.load(g + i_ti * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_jk = (o_j < T)[:, None] & m_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            # [BC, BK]
            b_k = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp2(b_gn - b_gk)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAf, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAf, other=0.0)
            # [BC, BK]
            b_dq = tl.dot(b_dAqk, b_kg, b_dq)
            b_dk = tl.dot(b_dAkk, b_kg, b_dk)
        b_gqn = exp2(b_g - b_gn)
        b_dq *= b_gqn
        b_dk *= b_gqn

    o_i = tl.arange(0, BC)
    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * HV*BT + i_i * BC
    p_kj = k + i_ti * H*K + o_k
    p_gkj = g + i_ti * HV*K + o_k

    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)

    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    o_dAt = i_ti * HV * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_bj = beta + i_ti * HV
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        m_i = (o_i >= j) & m_dA
        m_it = (o_i <= j) & m_dA
        # [BC]
        b_dAqk = tl.load(dAqk + o_dA + j, mask=m_i, other=0.0)
        b_dAkk = tl.load(dAkk + o_dA + j, mask=m_i, other=0.0)
        b_dAqkt = tl.load(dAqk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        b_dAkkt = tl.load(dAkk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        # [BK]
        b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        b_bj = tl.load(p_bj).to(tl.float32)
        # [BC, BK]
        b_gqk = tl.where(m_i[:, None], exp2(tl.where(m_i[:, None], b_g - b_gkj[None, :], 0.0)), 0.0)
        b_dq += b_dAqk[:, None] * b_kj[None, :] * b_gqk
        b_dk += b_dAkk[:, None] * b_kj[None, :] * b_gqk
        b_gkq = tl.where(m_it[:, None], exp2(tl.where(m_it[:, None], b_gkj[None, :] - b_g, 0.0)), 0.0)
        b_dkt += (b_dAqkt[:, None] * b_qj[None, :] + b_dAkkt[:, None] * (b_kj * b_bj)[None, :]) * b_gkq

        p_qj += H * K
        p_kj += H * K
        p_gkj += HV * K
        p_bj += HV

    b_db = tl.sum(b_dk * b_k, 1)
    b_dk *= b_b[:, None]

    p_dq = dq + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dg = b_q * b_dq
    b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        b_dkt2 = tl.zeros([BC, BK], dtype=tl.float32)
        # [1, BK]
        b_gn = tl.load(g + (min(i_ti + BC, T) - 1) * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = (o_i[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H*K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_b = beta + o_j * HV
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            # [BC]
            b_b = tl.load(p_b, mask=m_j, other=0.0)
            # [BC, BK]
            b_q = tl.load(p_q, mask=m_jk, other=0.0)
            b_kb = tl.load(p_k, mask=m_jk, other=0.0) * b_b[:, None]
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAj, other=0.0)

            # [BC, BK]
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_q * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kb * tl.where(m_j[:, None], b_gkn, 0)
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dkt2 = tl.dot(b_dAqk, b_qg, b_dkt2)
            b_dkt2 = tl.dot(b_dAkk, b_kbg, b_dkt2)
        b_dkt += b_dkt2 * exp2(b_gn - b_g)
    p_dk = dk + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV*K) + o_k[None, :]

    b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk += b_dkt

    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


_V900P = IS_NVIDIA and device_torch_lib.get_device_name(0) in ('ZW-V900P', 'ZW-M890P')


@triton.jit
def _v900_bf16_parts(x):
    hi = x.to(tl.bfloat16)
    # BF16 occupies the high half of the corresponding FP32 value.
    bits = hi.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
    lo = (x - bits.to(tl.float32, bitcast=True)).to(tl.bfloat16)
    return hi, lo


@triton.jit
def _v900_bf16x3_dot(a, b):
    a_hi, a_lo = _v900_bf16_parts(a)
    b_hi, b_lo = _v900_bf16_parts(b)
    cross = tl.dot(a_lo, b_hi, input_precision='ieee')
    cross = tl.dot(a_hi, b_lo, acc=cross, input_precision='ieee')
    # Match the BF16x3 correction before the high product.
    cross = tl.where(cross == cross, cross, 0.0)
    return tl.dot(a_hi, b_hi, acc=cross, input_precision='ieee')


def _use_v900_kda(args):
    return (
        _V900P
        and args['B'] == 1 and args['K'] == 128
        and args['H'] == args['HV'] and args['H'] in (48, 96)
        and args['T'] > 0
        and (args['BT'], args['BC'], args['BK']) == (64, 16, 64)
        and args['cu_seqlens'] is None and not args.get('USE_GRAPH', False)
        and args['q'].dtype == args['k'].dtype == torch.bfloat16
        and args['dq2'].dtype == args['dk2'].dtype == torch.bfloat16
        and all(args[name].dtype == torch.float32 for name in ('g', 'beta', 'dAqk', 'dAkk', 'dq', 'dk', 'dg'))
        and device_torch_lib.get_device_name(args['q'].device) in ('ZW-V900P', 'ZW-M890P')
    )


def _prune_safe_gate_configs(configs, nargs, **kwargs):
    if not kwargs.get('V900_KDA', (nargs or {}).get('V900_KDA', False)):
        return configs
    return [c for c in configs if c.num_warps == 2 and c.num_stages == 3 and c.maxnreg is None]


@triton.heuristics({
    'V900_KDA': _use_v900_kda,
    'V900_TAIL': lambda args: _V900P and args['T'] % args['BT'] != 0 and _use_v900_kda(args),
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ] + [
        triton.Config({}, num_warps=4, num_stages=num_stages, maxnreg=128)
        for num_stages in ([2, 3] if IS_NVIDIA else [])
    ],
    key=['BK', 'NC', 'BT', 'HV'] + (['V900_KDA'] if _V900P else []),
    prune_configs_by={'early_config_prune': _prune_safe_gate_configs} if _V900P else None,
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra_safe_gate(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
    V900_TAIL: tl.constexpr = False,
    V900_KDA: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    if V900_KDA:
        i_kc, i_t = i_kc.to(tl.int32), i_t.to(tl.int32)
        i_bh = tl.program_id(1)
        if not V900_TAIL:
            i_b, i_hv = 0, i_bh
        else:
            i_b, i_hv = i_bh // HV, i_bh % HV
        if not IS_VARLEN and HV % 16 == 0:
            if i_t // 16 < T // (16 * BT):
                group_t = i_t % 16
                i_t = i_t // 16 * 16 + i_hv % 16
                i_hv = i_hv // 16 * 16 + group_t
    else:
        i_bh = tl.program_id(1).to(tl.int64)
        i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    if V900_KDA:
        # Stagger sub-chunk order across heads without changing the reduction order.
        i_i = i_i ^ (i_hv % NC)
        # Keep the sequence offset wide and use chunk-relative indices below.
        total_tokens = T.to(tl.int64)
        bos = i_t.to(tl.int64) * BT
        T = tl.minimum(T - bos, BT).to(tl.int32) if V900_TAIL else BT
        i_t = 0
    else:
        total_tokens = B * T
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            if USE_GRAPH and i_n < 0:
                return
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        else:
            bos, eos = i_b * T, i_b * T + T
        T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if not V900_KDA or V900_TAIL:
        if i_ti >= T:
            return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    if V900_KDA and not V900_TAIL:
        g_base = g + (bos * HV + i_hv) * K
        edge = tl.arange(0, 2)[None, :, None]
        edge_row = i_ti + edge * (BC - 1)
        group = tl.arange(0, 4)[:, None, None]
        edge_col = i_k * BK + (group & 1) * 32 + (group & 2) * 8 + tl.arange(0, 16)[None, None, :]
        edge_off = edge_row * (HV * K) + edge_col
        edge_mask = ((edge == 0) | (i_i < NC - 1)) & (edge_col < K)
        edge_raw = tl.load(g_base + edge_off, mask=edge_mask, other=0.0).to(tl.float32)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    if V900_KDA:
        if not V900_TAIL:
            da_index = tl.arange(0, 2 * BC)
            da_row = da_index % BC
            da_base = tl.where(da_index < BC, dAqk, dAkk)
            da_offset = (i_ti + da_row) * (HV * BT)
            if SAFE_GATE_DOT_PRECISION == 'bf16x3':
                diag_rows = tl.load(da_base[:, None] + (da_offset[:, None] + o_Ai[None, :])).to(tl.float32)
        if not V900_TAIL:
            edge_pair = tl.permute(tl.reshape(edge_raw, (2, 2, 2, 16)), (1, 0, 3, 2))
            start_vec, end_vec = tl.split(tl.reshape(edge_pair, (BK, 2)))
        off_ck = o_c[:, None] * (HV * K) + o_k[None, :]
        off_ii = o_c[:, None] * (HV * BT) + o_Ai[None, :]
    m_c = tl.full([BC], True, tl.int1) if V900_KDA and not V900_TAIL else o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = i_ti + BC - 1 if V900_KDA and not V900_TAIL else min(i_ti + BC, T) - 1

    # run the future-block dkt loop first while only b_dkt is live to cut peak register pressure
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    if not V900_KDA or V900_TAIL:
        NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        if V900_KDA and not V900_TAIL:
            b_gn_end = end_vec[None, :]
        else:
            b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = tl.full([BC], True, tl.int1) if V900_KDA and not V900_TAIL else o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]
            if V900_KDA:
                off_jk = o_j[:, None] * (HV * K) + o_k[None, :]
                off_ji = o_j[:, None] * (HV * BT) + o_Ai[None, :]

            if V900_KDA:
                b_gk = tl.load(g + off_jk, mask=m_jk, other=0.0).to(tl.float32)
            else:
                b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gkn = tl.where(m_j[:, None], exp2(b_gk - b_gn_end), 0.0)
            if V900_KDA:
                b_q = tl.load(q + off_jk, mask=m_jk, other=0.0)
            else:
                b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            # load row-contiguous tiles and transpose in registers to keep dA loads coalesced
            if V900_KDA:
                b_dAqk = tl.trans(tl.load(dAqk + off_ji, mask=m_dAj, other=0.0))
            else:
                b_dAqk = tl.trans(tl.load(dAqk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAqk, b_q * b_gkn, b_dkt)

            if V900_KDA:
                b_beta_col = tl.load(beta + o_j[:, None] * HV, mask=m_j[:, None], other=0.0)
                b_kb = tl.load(k + off_jk, mask=m_jk, other=0.0) * b_beta_col
                b_dAkk = tl.trans(tl.load(dAkk + off_ji, mask=m_dAj, other=0.0))
            else:
                b_b = tl.load(beta + o_j * HV, mask=m_j, other=0.0)
                b_kb = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_b[:, None]
                b_dAkk = tl.trans(tl.load(dAkk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAkk, b_kb * b_gkn, b_dkt)

    if V900_KDA:
        # Each 128-element FP32 group covers eight rows of a single MMA column tile.
        group_fp = tl.arange(0, 8)[:, None]
        lane_fp = tl.arange(0, 128)[None, :]
        o_row_fp = i_ti.to(tl.int32) + (group_fp // 4) * 8 + lane_fp // 16
        o_col_fp = i_k.to(tl.int32) * BK + (group_fp % 4) * 16 + lane_fp % 16
        # Clamp padded reads to the last valid row. Stores retain their row mask.
        if V900_TAIL:
            o_row_fp = tl.minimum(o_row_fp, T - 1)
        o_group_fp = o_row_fp * (HV * K) + o_col_fp
        # Match MMA lane bits to columns 2 and 4 followed by rows 1, 2 and 4.
        group_pair = tl.arange(0, 16)[:, None, None]
        lane_pair = tl.arange(0, 32)[None, :, None]
        elem_pair = tl.arange(0, 2)[None, None, :]
        o_row_pair = i_ti.to(tl.int32) + (group_pair & 2) * 4 + lane_pair // 4
        o_blk_pair = (group_pair & 8) * 4 + (group_pair & 1) * 16 + (group_pair & 4) * 2
        o_col_pair = i_k.to(tl.int32) * BK + o_blk_pair + (lane_pair % 4) * 2 + elem_pair
        if V900_TAIL:
            o_row_pair = tl.minimum(o_row_pair, T - 1)
        o_group_pair = o_row_pair * (HV * K) + o_col_pair
        b_g_raw = tl.load(g + o_group_pair)
        b_g_tile = tl.permute(tl.reshape(b_g_raw, (2, 2, 2, 2, 8, 8)), (2, 4, 0, 3, 1, 5))
        b_g = tl.reshape(b_g_tile, (BC, BK)).to(tl.float32)
        if not V900_TAIL:
            history = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    if V900_KDA and not V900_TAIL:
        b_gn = start_vec[None, :]
    else:
        b_gn = tl.load(g + i_ti * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)
            if V900_KDA:
                off_jk = o_j[:, None] * (HV * K) + o_k[None, :]
                off_ij = o_c[:, None] * (HV * BT) + o_Aj[None, :]

            # prior sub-chunks (i_j < i_i) are strictly within T since i_ti < T
            if V900_KDA:
                b_k = tl.load(k + off_jk, mask=m_k[None, :], other=0.0)
                b_gk = tl.load(g + off_jk, mask=m_k[None, :], other=0.0).to(tl.float32)
            else:
                b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
                b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            if V900_KDA:
                if not V900_TAIL:
                    da_ij = tl.load(da_base[:, None] + (da_offset[:, None] + o_Aj[None, :]))
                    history = tl.dot(da_ij, b_kg, history)
                else:
                    b_dAqk = tl.load(dAqk + off_ij, mask=m_dAf, other=0.0)
                    b_dAkk = tl.load(dAkk + off_ij, mask=m_dAf, other=0.0)
                    b_dq = tl.dot(b_dAqk, b_kg, b_dq)
                    b_dk = tl.dot(b_dAkk, b_kg, b_dk)
            else:
                b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
                b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
                b_dq = tl.dot(b_dAqk, b_kg, b_dq)
                b_dk = tl.dot(b_dAkk, b_kg, b_dk)

    if not V900_KDA:
        b_g = tl.load(g + o_c[:, None] * (HV * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC - 1:
        if V900_KDA and not V900_TAIL:
            b_gn_end = end_vec[None, :]
        else:
            b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dkt *= exp2(b_gn_end - b_g)
    if V900_KDA:
        if not V900_TAIL and dAqk.dtype.element_ty == dAkk.dtype.element_ty and SAFE_GATE_DOT_PRECISION == 'bf16x3':
            if i_i > 0:
                b_gqn = exp2(b_g - b_gn)
                history_gate = tl.reshape(tl.broadcast_to(b_gqn[None, :, :], (2, BC, BK)), (2 * BC, BK))
                history *= history_gate
        else:
            if not V900_TAIL:
                b_dq, b_dk = tl.split(tl.permute(tl.reshape(history, (2, BC, BK)), (1, 2, 0)))
            if i_i > 0:
                b_gqn = exp2(b_g - b_gn)
                b_dq *= b_gqn
                b_dk *= b_gqn
    else:
        if i_i > 0:
            b_gqn = exp2(b_g - b_gn)
            b_dq *= b_gqn
            b_dk *= b_gqn

    b_b = tl.load(beta + o_c * HV, mask=m_c, other=0.0)
    if V900_KDA:
        # A BF16 group fits the full 16 by 16 tile.
        group_bf = tl.arange(0, 4)[:, None]
        lane_bf = tl.arange(0, 256)[None, :]
        o_row_bf = i_ti.to(tl.int32) + lane_bf // 16
        o_col_bf = i_k.to(tl.int32) * BK + group_bf * 16 + lane_bf % 16
        if V900_TAIL:
            o_row_bf = tl.minimum(o_row_bf, T - 1)
        o_group_bf = o_row_bf * (H * K) + o_col_bf
        qk_base = tl.where(tl.arange(0, 2) == 0, q, k)
        qk_pair = tl.load(qk_base[:, None, None] + o_group_bf[None, :, :])
        b_q_raw, b_k_raw = tl.split(tl.permute(qk_pair, (1, 2, 0)))
        b_q_tile = tl.permute(tl.reshape(b_q_raw, (4, 16, 16)), (1, 0, 2))
        b_q = tl.reshape(b_q_tile, (BC, BK))
        b_k_tile = tl.permute(tl.reshape(b_k_raw, (4, 16, 16)), (1, 0, 2))
        b_k = tl.reshape(b_k_tile, (BC, BK))
    else:
        b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
        b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)

    # match the forward anchor so shared query/key diagonal gate factors cancel
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
    m_dAf = m_c[:, None] & m_Ai[None, :]
    if V900_KDA:
        if not V900_TAIL and dAqk.dtype.element_ty == dAkk.dtype.element_ty and SAFE_GATE_DOT_PRECISION == 'bf16x3':
            diag_rows = tl.where(da_row[:, None] >= o_i[None, :], diag_rows, 0.0)
        else:
            b_dAqk = tl.load(dAqk + off_ii, mask=m_dAf, other=0.0).to(tl.float32)
            b_dAkk = tl.load(dAkk + off_ii, mask=m_dAf, other=0.0).to(tl.float32)
            m_i = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
            b_dAqk = tl.where(m_i, b_dAqk, 0.0)
            b_dAkk = tl.where(m_i, b_dAkk, 0.0)
        if V900_TAIL:
            dq_raw = tl.load(dq + o_group_fp)
        else:
            dq_raw = tl.load(dq + o_group_fp, cache_modifier=".cg")
        dq_tile = tl.permute(tl.reshape(dq_raw, (2, 4, 8, 16)), (0, 2, 1, 3))
        b_old_dq = tl.reshape(dq_tile, (BC, BK))
        if not V900_TAIL and i_ti + BC <= T:
            b_g_diag = b_g - b_gn
            b_gk_diag = exp2(-b_g_diag)
        else:
            b_g_diag = tl.where(m_c[:, None], b_g - b_gn, 0.0)
            b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)
    else:
        b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)
        b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)

        m_i = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
        b_dAqk = tl.where(m_i, b_dAqk, 0.0)
        b_dAkk = tl.where(m_i, b_dAkk, 0.0)
        b_g_diag = tl.where(m_c[:, None], b_g - b_gn, 0.0)
        b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
        b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)

    b_kg = b_k * b_gk_diag
    if V900_KDA:
        if not V900_TAIL and dAqk.dtype.element_ty == dAkk.dtype.element_ty and SAFE_GATE_DOT_PRECISION == 'bf16x3':
            direct = _v900_bf16x3_dot(diag_rows, b_kg) + 0.0
        else:
            if SAFE_GATE_DOT_PRECISION == 'bf16x3':
                b_dq_diag = _v900_bf16x3_dot(b_dAqk, b_kg) + 0.0
                b_dk_diag = _v900_bf16x3_dot(b_dAkk, b_kg) + 0.0
            else:
                b_dq_diag = tl.dot(b_dAqk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION)
                b_dk_diag = tl.dot(b_dAkk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION)
        if not V900_TAIL and i_ti + BC <= T:
            b_gq_diag = exp2(b_g_diag)
        else:
            b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
        if not V900_TAIL and dAqk.dtype.element_ty == dAkk.dtype.element_ty and SAFE_GATE_DOT_PRECISION == 'bf16x3':
            direct_gate = tl.reshape(tl.broadcast_to(b_gq_diag[None, :, :], (2, BC, BK)), (2 * BC, BK))
            updated = history + direct * direct_gate
            b_dq, b_dk = tl.split(tl.permute(tl.reshape(updated, (2, BC, BK)), (1, 2, 0)))
            b_dAqk, b_dAkk = tl.split(tl.permute(tl.reshape(diag_rows, (2, BC, BC)), (1, 2, 0)))
        else:
            b_dq += b_dq_diag * b_gq_diag
    else:
        b_dq += tl.dot(b_dAqk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
        b_dk += tl.dot(b_dAkk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag

    # finish and store dq before diagonal dkt dots to keep b_dq out of the peak live set
    if V900_KDA:
        p_dq2 = dq2 + off_ck
    else:
        p_dq = dq + o_c[:, None] * (HV * K) + o_k[None, :]
        p_dq2 = dq2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dg = b_q * b_dq
    if V900_KDA:
        b_dq += b_old_dq
    else:
        b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)

    if V900_KDA:
        if not (not V900_TAIL and dAqk.dtype.element_ty == dAkk.dtype.element_ty and SAFE_GATE_DOT_PRECISION == 'bf16x3'):
            b_dk += b_dk_diag * b_gq_diag
    b_db = tl.sum(b_dk * b_k, axis=1)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)
    if V900_KDA:
        if not V900_TAIL:
            # Match the gate read to the layout of its final store.
            dg_raw = tl.load(dg + o_group_pair, cache_modifier=".cg")
            dg_tile = tl.permute(tl.reshape(dg_raw, (2, 2, 2, 2, 8, 8)), (2, 4, 0, 3, 1, 5))
            b_old_dg = tl.reshape(dg_tile, (BC, BK))
    b_dk *= b_b[:, None]

    if V900_KDA:
        if SAFE_GATE_DOT_PRECISION == 'bf16x3':
            b_dkt_diag = _v900_bf16x3_dot(tl.trans(b_dAqk), b_q * b_gq_diag) + 0.0
        else:
            b_dkt_diag = tl.dot(tl.trans(b_dAqk), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION)
        p_dg = dg + off_ck
        if V900_TAIL:
            # Both tensors use the same eight 8x16 groups. The outer axis selects the tensor.
            grad_base = tl.where(tl.arange(0, 2) == 0, dk, dg)
            grad_pair = tl.load(grad_base[:, None, None] + o_group_fp[None, :, :])
            dk_raw, dg_raw = tl.split(tl.permute(grad_pair, (1, 2, 0)))
            dk_tile = tl.permute(tl.reshape(dk_raw, (2, 4, 8, 16)), (0, 2, 1, 3))
            dg_tile = tl.permute(tl.reshape(dg_raw, (2, 4, 8, 16)), (0, 2, 1, 3))
            b_old_dk = tl.reshape(dk_tile, (BC, BK))
            b_old_dg = tl.reshape(dg_tile, (BC, BK))
        else:
            dk_group = tl.arange(0, 8)[:, None, None]
            dk_lane = tl.arange(0, 32)[None, :, None]
            dk_elem = tl.arange(0, 4)[None, None, :]
            dk_row = i_ti.to(tl.int32) + (dk_group // 2) * 4 + dk_lane // 8
            dk_col = i_k.to(tl.int32) * BK + (dk_group % 2) * 32 + (dk_lane % 8) * 4 + dk_elem
            dk_offsets = dk_row * (HV * K) + dk_col
            dk_packet = tl.load(dk + dk_offsets, cache_modifier=".cg")
        if SAFE_GATE_DOT_PRECISION == 'bf16x3':
            b_dkt_diag = _v900_bf16x3_dot(tl.trans(b_dAkk), b_k * b_b[:, None] * b_gq_diag) + b_dkt_diag
        else:
            b_dkt_diag = tl.dot(
                tl.trans(b_dAkk),
                b_k * b_b[:, None] * b_gq_diag,
                acc=b_dkt_diag,
                input_precision=SAFE_GATE_DOT_PRECISION,
            )
    else:
        b_dkt_diag = tl.dot(tl.trans(b_dAqk), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION)
        b_dkt_diag = tl.dot(
            tl.trans(b_dAkk),
            b_k * b_b[:, None] * b_gq_diag,
            acc=b_dkt_diag,
            input_precision=SAFE_GATE_DOT_PRECISION,
        )
    b_dkt += b_dkt_diag * b_gk_diag

    if V900_KDA:
        p_dk2 = dk2 + off_ck
    else:
        p_dk = dk + o_c[:, None] * (HV * K) + o_k[None, :]
        p_dk2 = dk2 + o_c[:, None] * (HV * K) + o_k[None, :]
        p_dg = dg + o_c[:, None] * (HV * K) + o_k[None, :]

    if V900_KDA:
        b_dg += (b_dk - b_dkt) * b_k + b_old_dg
        if not V900_TAIL:
            dk_blocks = tl.reshape(b_dk, (4, 4, 2, 32))
            dk_direct = tl.reshape(tl.permute(dk_blocks, (0, 2, 1, 3)), (8, 32, 4))
            dkt_blocks = tl.reshape(b_dkt, (4, 4, 2, 32))
            dk_trans = tl.reshape(tl.permute(dkt_blocks, (0, 2, 1, 3)), (8, 32, 4))
            dk_updated = (dk_direct + dk_packet) + dk_trans
            tl.store(dk2 + dk_offsets, dk_updated.to(p_dk2.dtype.element_ty))
        else:
            dk_updated = (b_dk + b_old_dk) + b_dkt
            tl.store(p_dk2, dk_updated.to(p_dk2.dtype.element_ty), mask=m_ck)
        if not V900_TAIL and i_ti + BC <= T:
            out_dg = tl.reshape(b_dg.to(p_dg.dtype.element_ty), (2, 8, 2, 2, 2, 8))
            tile_dg = tl.permute(out_dg, (2, 4, 0, 3, 1, 5))
            tl.store(dg + o_group_pair, tl.reshape(tile_dg, (16, 32, 2)))
        else:
            tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)
    else:
        b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
        b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
        b_dk += b_dkt

        tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


@dispatch
def chunk_kda_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
):
    B, T, H, K, HV = *k.shape, g.shape[2]
    BT = chunk_size
    BC = min(16, BT)
    BK = min(64 if check_shared_mem() else 32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    if dg.dtype != torch.float:
        dg = dg.float()
    if use_graph:
        db2 = get_static_buffer("intra_db2", (NK, *beta.shape), torch.float, beta.device, zero=IS_NPU)
    else:
        db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dq2 = dq if output_dtype is None or output_dtype == dq.dtype else dq.new_empty(dq.shape, dtype=output_dtype)
    dk2 = dk if output_dtype is None or output_dtype == dk.dtype else dk.new_empty(dk.shape, dtype=output_dtype)
    grid = (NK * NC * NT, B * HV)
    kernel = chunk_kda_bwd_kernel_intra_safe_gate if safe_gate else chunk_kda_bwd_kernel_intra
    gate_kwargs = {'GATE_SHIFT': (-lower_bound if lower_bound is not None else 2.0) * RCP_LN2} if safe_gate else {}
    kernel[grid](
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        **gate_kwargs,
        USE_GRAPH=use_graph,
    )
    db = db2.sum(0).add_(db)

    return dq2, dk2, db, dg
