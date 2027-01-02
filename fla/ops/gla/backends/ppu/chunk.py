# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.backends.ppu.autotune import fla_cache_autotune
from fla.ops.utils.backends.ppu.hardware import IS_PPU_V900P
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_PPU_M890, autotune_cache_kwargs


def _m890_fwd_o_full(q, cu_seqlens, BT):
    """Whether the M890P output kernel can drop its row guards for this call.

    A chunk-aligned, non-varlen sequence has no partial chunk, so every `o_t < T` guard is
    true and the predicated loads and stores only cost issue slots.
    """
    if not IS_PPU_M890:
        return False
    T = q.shape[1]
    return cu_seqlens is None and T > 0 and T % BT == 0


def _m890_fwd_o_head_major(q, v, cu_seqlens, chunk_indices, use_graph, BT):
    """Whether the M890P adjacent-head order applies to this output call.

    The remap flattens both grid axes into one running index, so it needs a single sequence
    whose length tiles into whole chunks and no varlen or static graph buffers. It only pays with
    enough value heads to fill a co-scheduled window. Every block still does the same work;
    only the block-to-tile assignment changes.
    """
    if not IS_PPU_M890 or cu_seqlens is not None or chunk_indices is not None or use_graph:
        return False
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    return (
        B == 1 and T > 0 and T % BT == 0
        and H == HV and HV >= 16 and (K, V) == (128, 128)
    )


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64]
        for BV in [64, 128]
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V'] + (['M890_HEAD_MAJOR', 'FULL'] if IS_PPU_M890 else []),
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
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
    M890_HEAD_MAJOR: tl.constexpr = False,
    FULL: tl.constexpr = False,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    if M890_HEAD_MAJOR:
        # blocks dispatch program_id(0)-fastest, so the plain order co-schedules the V tiles
        # and time chunks of one head, whose q/g/h rows are far apart; remapping the flat
        # index co-schedules the heads of one (V tile, chunk) instead
        nv = tl.cdiv(V, BV)
        nbh = tl.num_programs(1).to(tl.int64)
        flat = i_bh * tl.num_programs(0).to(tl.int64) + tl.program_id(0).to(tl.int64)
        i_bh = flat % nbh
        pid = flat // nbh
        i_v, i_t = pid % nv, pid // nv
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

    q += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    o += (bos * HV + i_hv) * V
    h += (i_tg * HV + i_hv).to(tl.int64) * K * V
    A += (bos * HV + i_hv) * BT

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    o_i = tl.arange(0, BT)
    if FULL:
        # A chunk-aligned sequence has no partial chunk, so the row guards are all true and
        # the loads need no predication. `o_i < BT` is tautological either way.
        m_t = tl.full([BT], True, tl.int1)
        m_A = tl.full([BT, BT], True, tl.int1)
    else:
        m_t = o_t < T
        m_A = m_t[:, None] & (o_i[None, :] < BT)
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_qk = m_t[:, None] & m_k[None, :]
        p_q = q + o_t[:, None] * (H*K) + o_k[None, :]
        p_g = g + o_t[:, None] * (HV*K) + o_k[None, :]
        if STATE_V_FIRST:
            p_h = h + o_v[:, None] * K + o_k[None, :]
            m_h = m_v[:, None] & m_k[None, :]
        else:
            p_h = h + o_k[:, None] * V + o_v[None, :]
            m_h = m_k[:, None] & m_v[None, :]

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_qk, other=0.0)
        # [BT, BK]
        b_g = tl.load(p_g, mask=m_qk, other=0.0).to(tl.float32)
        # [BT, BK]
        b_qg = (b_q * exp2(b_g)).to(b_q.dtype)
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        if i_k >= 0:
            if STATE_V_FIRST:
                b_o = tl.dot(b_qg, tl.trans(b_h).to(b_qg.dtype), b_o)
            else:
                b_o = tl.dot(b_qg, b_h.to(b_qg.dtype), b_o)
    b_o *= scale
    p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
    p_o = o + o_t[:, None] * (HV*V) + o_v[None, :]
    p_A = A + o_t[:, None] * (HV*BT) + o_i[None, :]
    # [BT, BV]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    # [BT, BT]
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    b_A = tl.where(m_s, b_A, 0.).to(b_v.dtype)
    b_o = tl.dot(b_A, b_v, b_o)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
):
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if IS_PPU_V900P and cu_seqlens is None and v.shape[1] == T:
        # every program owns one (chunk, V tile) of one head and stores the whole [BT, BV]
        # block, so no element of o is left for a fill to initialize
        o = torch.empty_like(v)
    else:
        # Please ensure zeros, since vllm will use padding v
        o = torch.zeros_like(v)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * HV)
    chunk_gla_fwd_kernel_o[grid](
        q=q,
        v=v,
        g=g,
        h=h,
        o=o,
        A=A,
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
        M890_HEAD_MAJOR=_m890_fwd_o_head_major(q, v, cu_seqlens, chunk_indices, use_graph, BT),
        FULL=_m890_fwd_o_full(q, cu_seqlens, BT),
    )
    return o
