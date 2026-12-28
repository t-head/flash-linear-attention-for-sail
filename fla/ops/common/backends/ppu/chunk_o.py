# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors


import torch
import triton
import triton.language as tl

from fla.backends import PPUBackend, register
from fla.ops.common.chunk_o import chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.ops.utils.ppu import USE_AIU, supports_gdn
from fla.utils import autotune_cache_kwargs
from fla.utils.hardware import IS_PPU_810E, IS_PPU_M890

_M890_AIU = tl.constexpr(IS_PPU_M890 and USE_AIU)
_ON_810E = tl.constexpr(IS_PPU_810E)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_G_GAMMA': lambda args: args['g_gamma'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': 128}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 128]
        for num_warps in [4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_o_ppu(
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
    USE_GRAPH: tl.constexpr,
):
    AIU_STATE: tl.constexpr = (
        _M890_AIU and not STATE_V_FIRST and h.dtype.element_ty == tl.bfloat16
        and BT == 64 and K == 128 and BK == 32 and V == 128 and BV == V
    )
    QK_FIRST: tl.constexpr = AIU_STATE and H <= HV and USE_G and q.dtype.element_ty == tl.bfloat16

    DENSE_ROWS: tl.constexpr = (
        _ON_810E and H == HV and HV == 16 and K == 128 and V == 128 and BT == 64 and BK == K and BV == V
        and USE_G and not USE_G_GAMMA and not STATE_V_FIRST
        and q.dtype.element_ty == tl.bfloat16 and k.dtype.element_ty == tl.bfloat16
        and v.dtype.element_ty == tl.bfloat16 and h.dtype.element_ty == tl.bfloat16
    )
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
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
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
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        if AIU_STATE:
            b_h = tl.aiu_load(h, (i_k * BK, 0), (BK, BV), (K, V), tl.bfloat16, (1, 0))
        else:
            b_h = tl.load(p_h, mask=m_h, other=0.0)

        # overlap the independent QK product with the state load
        if QK_FIRST:
            b_A = tl.dot(b_q, b_k, b_A)
        # [BT, BK] @ [BK, BV] -> [BT, BV]
        if STATE_V_FIRST:
            b_o = tl.dot(b_q, tl.trans(b_h), b_o)
        else:
            b_o = tl.dot(b_q, b_h, b_o)
        if not QK_FIRST:
            b_A = tl.dot(b_q, b_k, b_A)

    if USE_G:
        g += bos * HV + i_h
        p_g = g + o_t * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_o = b_o * exp2(b_g)[:, None]
        b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_o = b_o * exp2(b_g)[:, None]
        b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
    p_o = o + o_t[:, None] * (HV*V) + o_v[None, :]

    if (
        _M890_AIU and H <= HV and HV <= 32 and BK == 32 and V == BV and V == 128
        and K == 128 and BT == 64 and v.dtype.element_ty == tl.bfloat16
    ):
        p_rows = v + i_t * BT * (HV*V)
        b_v = tl.aiu_load(p_rows, (0, 0), (BT, BV), (T - i_t * BT, HV*V), tl.bfloat16, (1, 0))
    else:
        b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    b_o = b_o * scale + tl.dot((b_A * scale).to(b_v.dtype), b_v)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :])


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dv_local_ppu(
    q,
    k,
    g,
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
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if HEAD_MAJOR:
        # Schedule adjacent value heads together to reuse the query and key rows.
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
    GROUPED: tl.constexpr = H < HV and HV > 4
    EARLY_DECAY: tl.constexpr = _ON_810E and GROUPED and HV <= 16
    LOCAL_ROWS: tl.constexpr = _ON_810E and H < HV and HV == 32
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
    b_g = tl.load(g + bos * HV + i_h + o_t * HV, mask=m_t, other=0.0)
    if EARLY_DECAY:
        b_decay = exp2(b_g[None, :] - b_g[:, None])

    if _M890_AIU and GROUPED and HV <= 32:
        row = i_t * BT
        b_k = tl.aiu_load(k + row * (H*K), (0, 0), (BT, K), (T - row, H*K), tl.bfloat16, (1, 0))
        b_q = tl.aiu_load(q + row * (H*K), (0, 0), (K, BT), (H*K, T - row), tl.bfloat16, (0, 1))
    else:
        o_k = tl.arange(0, K)
        p_k = k + o_t[:, None] * (H*K) + o_k[None, :]
        p_q = q + o_k[:, None] + o_t[None, :] * (H*K)
        b_k = tl.load(p_k, mask=m_t[:, None], other=0.0)
        b_q = tl.load(p_q, mask=m_t[None, :], other=0.0)
    b_A = tl.dot(b_k, b_q) * scale
    if EARLY_DECAY:
        b_A *= b_decay
    else:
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


def _verify_fwd_o(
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
    use_graph: bool = False,
) -> tuple[bool, str | None]:
    if g_gamma is not None:
        return False, 'per-head slopes use the default kernel'
    return supports_gdn(k, v, g, chunk_size, q, h)


@register(chunk_fwd_o, backend=PPUBackend, verifier=_verify_fwd_o)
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
    use_graph: bool = False,
) -> torch.Tensor:
    B, T, H, K, V, HV = *q.shape, v.shape[-1], v.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.empty_like(v)
    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * HV)
    chunk_fwd_kernel_o_ppu[grid](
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
        USE_GRAPH=use_graph,
    )
    return o


def _verify_bwd_dv_local(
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
) -> tuple[bool, str | None]:
    if g_gamma is not None or A is not None:
        return False, 'per-head slopes and supplied attention use the default kernel'
    if scale is None:
        return False, 'requires an explicit scale'
    return supports_gdn(k, do, g, chunk_size, q)


@register(chunk_bwd_dv_local, backend=PPUBackend, verifier=_verify_bwd_dv_local)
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
    B, T, H, K, V, HV = *k.shape, do.shape[-1], do.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dv = torch.empty_like(do)
    grid = (NT, B * HV)
    chunk_bwd_kernel_dv_local_ppu[grid](
        q=q,
        k=k,
        g=g,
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
        BV=64,
        HEAD_MAJOR=IS_PPU_M890 or HV >= 8,
        num_warps=2,
        num_stages=3,
    )
    return dv
