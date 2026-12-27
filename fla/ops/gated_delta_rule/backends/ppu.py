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
from fla.ops.gated_delta_rule.chunk_bwd_wy import (
    chunk_gated_delta_rule_bwd_kernel_wy_dqkg,
    chunk_gated_delta_rule_bwd_wy_dqkg,
)
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2
from fla.ops.utils.ppu import USE_AIU, supports_gdn
from fla.utils import autotune_cache_kwargs
from fla.utils.hardware import IS_PPU_810E, IS_PPU_M890

_AIU_WY = tl.constexpr(USE_AIU)
_ON_810E = tl.constexpr(IS_PPU_810E)


def _prune_wy_configs(configs, named_args, **kwargs):
    if IS_PPU_810E and {**named_args, **kwargs}['H'] < 64:
        return [c for c in configs if c.num_stages != 1]
    return configs


if IS_PPU_810E:
    _CONFIGS = [
        triton.Config({'BK': 64, 'BV': 64}, num_warps=nw, num_stages=ns)
        for nw in [2, 4, 8]
        for ns in [2, 3, 4]
    ] + [
        triton.Config({'BK': 64, 'BV': 128}, num_warps=8, num_stages=1),
        triton.Config({'BK': 64, 'BV': 128}, num_warps=4, num_stages=3),
    ]
else:
    _CONFIGS = [
        triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),
        triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=5),
    ]


@triton.jit
def _project_values(v, u, b_A, b_b, bos, i_h, o_t, m_t, HV: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        p_u = u + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_CONFIGS,
    key=['H', 'HV', 'K', 'V', 'BT', 'IS_VARLEN', 'SWAP_GRID'],
    prune_configs_by={'early_config_prune': _prune_wy_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_wy_ppu(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SWAP_GRID: tl.constexpr,
    USE_GRAPH: tl.constexpr,
):
    if SWAP_GRID:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    PAIRED_COLUMNS: tl.constexpr = (
        SWAP_GRID and HV > 6 and HV <= 32 and USE_G and K == 128 and V == 128 and BT == 64
        and BK == 64 and BV == BK and A.dtype.element_ty == tl.bfloat16
        and k.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )
    LOCAL_ROWS: tl.constexpr = (
        SWAP_GRID and USE_G and HV <= 6 and HV >= 3 * H and BT == 64 and K == 128 and V == 128
        and BK == K and BV == V and k.dtype.element_ty == tl.bfloat16
    )
    # keep the chunk base in the pointer so row offsets stay local
    if LOCAL_ROWS or PAIRED_COLUMNS:
        bos += i_t * BT
        T -= i_t * BT
        i_t = 0
    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_b = beta + bos*HV + i_h + o_t * HV
    b_b = tl.load(p_b, mask=m_t, other=0.0)

    # overlap the gate load with the full-width value projection
    EARLY_GATE: tl.constexpr = _ON_810E and H < HV and BV == 128 and V == 128 and K == 128 and BT == 64
    if USE_G and EARLY_GATE:
        p_g = g + (bos*HV + i_h) + o_t * HV
        b_g = exp2(tl.load(p_g, mask=m_t, other=0.0))

    DENSE_INVERSE: tl.constexpr = (
        H == HV and HV == 16 and K == 128 and V == 128 and USE_G
        and k.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )
    if (
        _AIU_WY and ((H < HV and HV <= 32) or DENSE_INVERSE)
        and BT == 64 and BK == 64 and BV == 64 and A.dtype.element_ty == tl.bfloat16
    ):
        p_A = A + ((bos + i_t * BT) * HV + i_h) * BT
        b_A = tl.aiu_load(p_A, (0, 0), (BT, BT), (T - i_t * BT, HV*BT), tl.bfloat16, (1, 0))
    else:
        p_A = A + (bos*HV + i_h) * BT + o_t[:, None] * (HV*BT) + o_A[None, :]
        b_A = tl.load(p_A, mask=m_A, other=0.0)

    # reuse the inverse tile for both projections of each column block
    if PAIRED_COLUMNS:
        base_k = k + (bos*H + i_h // (HV // H)) * K
        base_v = v + (bos*HV + i_h) * V
        base_w = w + (bos*HV + i_h) * K
        base_u = u + (bos*HV + i_h) * V
        for i in tl.static_range(K // BK):
            o_col = i * BK + tl.arange(0, BK)
            o_hv = o_t[:, None] * (HV*V) + o_col[None, :]
            o_hk = o_t[:, None] * (H*K) + o_col[None, :]
            b_v = tl.load(base_v + o_hv, mask=m_t[:, None], other=0.0)
            if i == 0:
                b_g = exp2(tl.load(g + bos*HV + i_h + o_t * HV, mask=m_t, other=0.0))
            b_k = tl.load(base_k + o_hk, mask=m_t[:, None], other=0.0)
            b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
            b_u = tl.dot(b_A, b_vb, allow_tf32=False)
            b_kbg = (b_k * b_b[:, None] * b_g[:, None]).to(b_k.dtype)
            tl.store(base_u + o_hv, b_u.to(u.dtype.element_ty), mask=m_t[:, None])
            b_w = tl.dot(b_A, b_kbg)
            tl.store(base_w + o_hv, b_w.to(w.dtype.element_ty), mask=m_t[:, None])
        return

    _project_values(v, u, b_A, b_b, bos, i_h, o_t, m_t, HV, V, BV)

    if USE_G and not EARLY_GATE:
        p_g = g + (bos*HV + i_h) + o_t * HV
        b_g = exp2(tl.load(p_g, mask=m_t, other=0.0))

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k[None, :]
        p_w = w + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = b_k * b_b[:, None]
        if USE_G:
            b_kb *= b_g[:, None]
        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def _supports_wy(k, v, beta, A, g, chunk_size, *others) -> tuple[bool, str | None]:
    if beta.shape != v.shape[:3] or beta.device != v.device or not beta.is_contiguous():
        return False, 'requires contiguous scalar beta'
    if A.shape != (*v.shape[:3], chunk_size):
        return False, 'requires an inverse tile for each value head'
    return supports_gdn(k, v, g, chunk_size, A, *others)


def _verify_fwd_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[bool, str | None]:
    return _supports_wy(k, v, beta, A, g, A.shape[-1])


@register(chunk_gated_delta_rule_fwd_wy, backend=PPUBackend, verifier=_verify_fwd_wy)
def chunk_gated_delta_rule_fwd_wy_ppu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    w = k.new_empty(B, T, HV, K)
    u = torch.empty_like(v)
    # Packed documents can exceed the limit on the second grid dimension.
    swap = IS_PPU_M890 and NT <= 65535
    grid = (B*HV, NT) if swap else (NT, B*HV)
    chunk_gated_delta_rule_fwd_kernel_wy_ppu[grid](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        SWAP_GRID=swap,
        USE_GRAPH=use_graph,
    )
    return w, u


@triton.jit
def group_heads_sum_kernel_ppu(x, out, rows, K: tl.constexpr, BLOCK_R: tl.constexpr, I64: tl.constexpr):
    if I64:
        i_r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    else:
        i_r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    m_r = i_r < rows
    o_k = tl.arange(0, K)
    b_acc = tl.zeros([BLOCK_R, K], dtype=tl.float32)
    for i in tl.static_range(2):
        p_x = x + (i_r * 2 + i)[:, None] * K + o_k[None, :]
        b_acc += tl.load(p_x, mask=m_r[:, None], other=0.0)
    tl.store(out + i_r[:, None] * K + o_k[None, :], b_acc.to(out.dtype.element_ty), mask=m_r[:, None])


def _sum_head_pairs(x: torch.Tensor) -> torch.Tensor:
    B, T, HV, K = x.shape
    H = HV // 2
    rows = B * T * H
    out = x.new_empty(B, T, H, K)
    block_r = 1024 // K
    group_heads_sum_kernel_ppu[(triton.cdiv(rows, block_r),)](
        x, out, rows, K=K, BLOCK_R=block_r, I64=x.numel() >= 2**31, num_warps=4,
    )
    return out


def _verify_bwd_wy_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[bool, str | None]:
    B, T, H, _ = k.shape
    # Two value heads require just one FP32 addition. Larger groups can change the reduction order.
    if not IS_PPU_M890 or v.shape[2] != 2 * H or B * T * H < 16384:
        return False, 'requires a large two-head reduction on M890P'
    return _supports_wy(k, v, beta, A, g, chunk_size, q, v_new, h, do, dh, dv)


@register(chunk_gated_delta_rule_bwd_wy_dqkg, backend=PPUBackend, verifier=_verify_bwd_wy_dqkg)
def chunk_gated_delta_rule_bwd_wy_dqkg_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dv2 = torch.empty_like(v)
    db = torch.empty_like(beta)
    dg = torch.empty_like(g, dtype=torch.float32) if g is not None else None

    chunk_gated_delta_rule_bwd_kernel_wy_dqkg[(NT, B * HV)](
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
        dv=dv,
        dq=dq,
        dk=dk,
        dv2=dv2,
        db=db,
        dg=dg,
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
    )
    dq = _sum_head_pairs(dq)
    dk = _sum_head_pairs(dk)
    return dq, dk, dv2, db, dg
