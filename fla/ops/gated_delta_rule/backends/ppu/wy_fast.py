# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU WY-representation kernels for GDN (recompute_w_u fwd, prepare_wy_repr bwd)."""

import torch
import triton
import triton.language as tl

from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.ops.utils.ppu import _IS_AIU_ENABLED, sum_group_heads
from fla.utils import IS_PPU_810E, IS_PPU_M890, autotune_cache_kwargs

RECOMPUTE_W_U_NUM_WARPS = [2, 4, 8]
_AIU_WY = tl.constexpr(IS_PPU_810E and _IS_AIU_ENABLED)
_ON_810E = tl.constexpr(IS_PPU_810E)
_VALUE_FIRST = tl.constexpr(IS_PPU_M890 or IS_PPU_810E)

# M890P: heads on the fastest grid axis run the GQA-group heads sharing a k tile
# back-to-back. The launchers read this same constant so the grid cannot drift.
_SWAP_GRID = tl.constexpr(IS_PPU_M890)
# Grid axes 1 and 2 are limited to 65535 blocks; axis 0 is not. Swapping puts NT on
# axis 1, so the swap is only legal while NT fits there. Packed varlen inputs can
# exceed it (one chunk per document), and those must keep NT on axis 0.
_GRID_AXIS1_MAX = 65535


def _prune_rwu_fwd_configs(configs, named_args, **kwargs):
    """The nw8/ns1 128-column tile was measured at H >= 64; below that autotune can
    pick it on a reading that does not hold in steady state. The nw4/ns3 128-column
    tile is measured at the GQA shapes and stays for all H."""
    if kwargs.get('H', 0) < 64:
        return [c for c in configs
                if c.kwargs.get('BV', 64) <= 64 or (c.num_warps, c.num_stages) != (8, 1)]
    return configs


def _rwu_fwd_autotune_kwargs():
    # Issue #29: each PPU board autotunes over only its own tiles, never the other board's.
    kwargs = {'key': ['H', 'HV', 'K', 'V', 'BT', 'IS_VARLEN']}
    if IS_PPU_810E:
        # Its 64x64 tile keeps the whole warp/stage sweep: at GQA (HV != H) the winner
        # is a combination the group=1 measurements behind the two winners never covered.
        configs = [
            triton.Config({'BK': 64, 'BV': 64}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in RECOMPUTE_W_U_NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
        configs.append(triton.Config({'BK': 64, 'BV': 128}, num_warps=8, num_stages=1))  # H >= 64
        # V=128 fits one full-width v pass, collapsing the two-iteration BV=64 loop into
        # a single wide dot: less loop overhead and better lane utilization on the memory
        # pipe. BV is the dot's N dim, so the BT contraction and numerics are unchanged.
        configs.append(triton.Config({'BK': 64, 'BV': 128}, num_warps=4, num_stages=3))
        kwargs['prune_configs_by'] = {'early_config_prune': _prune_rwu_fwd_configs}
    elif IS_PPU_M890:
        configs = [
            # --- PPU M890P best configs ---
            triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),   # H=8,16,32,48
            triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=5),  # H=64,128
        ]
    else:
        # Other devices keep upstream's fixed 64x64 tile and warp sweep;
        # the per-board BK/BV winners above are PPU-specific.
        configs = [
            triton.Config({'BK': 64, 'BV': 64}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in RECOMPUTE_W_U_NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
    return {'configs': configs, **kwargs}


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
    **_rwu_fwd_autotune_kwargs(),
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def recompute_w_u_fwd_kernel(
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
):
    if SWAP_GRID:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    PAIRED_COLUMNS: tl.constexpr = (
        SWAP_GRID and H < HV and HV > 6 and HV <= 32 and USE_G and K == 128 and V == 128 and BT == 64
        and BK == 64 and BV == BK and A.dtype.element_ty == tl.bfloat16
        and k.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )
    LOCAL_ROWS: tl.constexpr = (
        SWAP_GRID and USE_G and HV <= 6 and HV >= 3 * H and BT == 64 and K == 128 and V == 128
        and BK == K and BV == V and k.dtype.element_ty == tl.bfloat16
    )
    # Single-K-block / two-tile specializations, scoped to the M890P
    # K=64/V=128 tuning shapes. The paired-column and local-row paths are
    # K=128 paths and never take these branches; full-width BV=V configs
    # (e.g. BV=128 at V=128) stay on the generic single-pass projection.
    PRELOAD_K: tl.constexpr = _SWAP_GRID and K == 64 and V == 128 and K <= BK
    TWO_TILE_V: tl.constexpr = _SWAP_GRID and K == 64 and V == 128 and BV < V and V <= 2 * BV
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

    # Issue the k load before the value projection so its latency overlaps
    # the v dots; the tile is reused in the K loop below.
    if PRELOAD_K:
        o_k0 = tl.arange(0, BK)
        m_k0 = m_t[:, None] & (o_k0[None, :] < K)
        p_k0 = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k0[None, :]
        b_k0 = tl.load(p_k0, mask=m_k0, other=0.0)

    if TWO_TILE_V:
        # Two-tile value projection: load both v tiles before the first dot
        # so the second load overlaps the first dot/store. Same dots and
        # stores as the generic loop, only the load order changes.
        o_v0 = tl.arange(0, BV)
        m_v0 = m_t[:, None] & (o_v0[None, :] < V)
        p_v0 = v + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v0[None, :]
        b_v0 = tl.load(p_v0, mask=m_v0, other=0.0)
        o_v1 = BV + tl.arange(0, BV)
        m_v1 = m_t[:, None] & (o_v1[None, :] < V)
        p_v1 = v + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v1[None, :]
        b_v1 = tl.load(p_v1, mask=m_v1, other=0.0)
        p_u0 = u + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v0[None, :]
        b_u0 = tl.dot(b_A, (b_v0 * b_b[:, None]).to(b_v0.dtype), allow_tf32=False)
        tl.store(p_u0, b_u0.to(p_u0.dtype.element_ty), mask=m_v0)
        p_u1 = u + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v1[None, :]
        b_u1 = tl.dot(b_A, (b_v1 * b_b[:, None]).to(b_v1.dtype), allow_tf32=False)
        tl.store(p_u1, b_u1.to(p_u1.dtype.element_ty), mask=m_v1)
    else:
        _project_values(v, u, b_A, b_b, bos, i_h, o_t, m_t, HV, V, BV)

    if USE_G and not EARLY_GATE:
        p_g = g + (bos*HV + i_h) + o_t * HV
        b_g = exp2(tl.load(p_g, mask=m_t, other=0.0))

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k[None, :]
        p_w = w + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        if PRELOAD_K:
            b_k = b_k0
        else:
            b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = b_k * b_b[:, None]
        if USE_G:
            b_kb *= b_g[:, None]
        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def _prune_wy_bwd_configs(configs, named_args, **kwargs):
    """For large K (>192) use larger BK tiles to reduce the number of K splits
    and the bf16 dot accumulation error in dk."""
    K = kwargs.get('K', 0)
    if K > 192:
        return [c for c in configs if c.kwargs.get('BK', 32) >= 64]
    return configs


def _wy_bwd_autotune_kwargs():
    configs = [
        triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=2),
        triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=4),
        triton.Config({'BK': 16, 'BV': 32}, num_warps=4, num_stages=3),
        triton.Config({'BK': 16, 'BV': 32}, num_warps=4, num_stages=4),
        # Large-K hardening tiles; only active when K > 192 via early_config_prune.
        triton.Config({'BK': 64, 'BV': 32}, num_warps=4, num_stages=2),
        triton.Config({'BK': 64, 'BV': 32}, num_warps=4, num_stages=3),
        triton.Config({'BK': 128, 'BV': 32}, num_warps=8, num_stages=2),
        triton.Config({'BK': 128, 'BV': 32}, num_warps=8, num_stages=3),
    ]
    if IS_PPU_M890 or IS_PPU_810E:
        # M890P: a finer V tile trades occupancy for L2 locality and latency hiding
        # on the GQA-shared k tile. 810E is memory-pipe bound with the grid already
        # full, so there the win is latency hiding alone, not L2.
        # BV != 32 repartitions the fp32 db/dA reductions: same precision, different
        # summation order. BK < 64, so early_config_prune still drops this tile once
        # K > 192.
        configs.append(triton.Config({'BK': 32, 'BV': 16}, num_warps=2, num_stages=3))
    return {
        'configs': configs,
        'key': ['H', 'HV', 'K', 'V', 'BT', 'IS_VARLEN'],
        'prune_configs_by': {'early_config_prune': _prune_wy_bwd_configs},
    }


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    **_wy_bwd_autotune_kwargs(),
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def prepare_wy_repr_bwd_kernel(
    k,
    v,
    beta,
    g,
    A,
    dw,
    du,
    dk,
    dv,
    db,
    dg,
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
    EL: tl.constexpr,
    EF: tl.constexpr,
):
    if SWAP_GRID:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    VALUE_FIRST: tl.constexpr = (
        _VALUE_FIRST and USE_G and H < HV and BT == 64 and K == 128 and V == 128
        and BK == 32 and BV == 16 and v.dtype.element_ty == tl.bfloat16
    )
    # three products per key tile cover the next load with a shorter pipeline
    SHORT_DK: tl.constexpr = (
        _SWAP_GRID and VALUE_FIRST and HV > 6 and HV <= 32 and k.dtype.element_ty == tl.bfloat16
        and dw.dtype.element_ty == tl.bfloat16 and du.dtype.element_ty == tl.bfloat16
    )
    LOCAL_WY: tl.constexpr = VALUE_FIRST and HV <= 12 and k.dtype.element_ty == tl.bfloat16
    STORE_DV_EARLY: tl.constexpr = _ON_810E and LOCAL_WY
    # Narrow the key tile only while accumulating dA.
    NARROW_DA: tl.constexpr = SHORT_DK and IS_VARLEN and HV > 12
    BK_DA: tl.constexpr = 16 if NARROW_DA else BK
    # Single-K-block specialization, scoped to the M890P K=64/V=128 tuning
    # shapes: both K loops read the same k/dw tiles when K fits in one BK
    # tile and the dA loop is not narrowed to BK_DA.
    SINGLE_K: tl.constexpr = _SWAP_GRID and K == 64 and V == 128 and K <= BK and BK_DA == BK
    if LOCAL_WY:
        bos += i_t * BT
        T -= i_t * BT
        i_t = 0
    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    p_b = beta + (bos*HV + i_h) + o_t * HV
    p_A = A + (bos*HV + i_h) * BT + o_A[:, None] + o_t[None, :] * (HV*BT)

    b_b = tl.load(p_b, mask=m_t, other=0.0)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_A = tl.load(p_A, mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_G:
        p_g = g + (bos*HV + i_h) + o_t * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_g_exp = exp2(b_g)
        b_bg = b_b * b_g_exp
        b_dg = tl.zeros([BT], dtype=tl.float32)

    # Load the shared k/dw tiles once; the dk/dw loop below reuses them
    # instead of re-reading the same addresses. The hoisted loads carry the
    # dA-loop eviction hint (the backend drops these hints before lowering;
    # they only key the compile). The multi-block path keeps the original
    # per-iteration loads and their respective hints.
    if SINGLE_K:
        o_k0 = tl.arange(0, BK)
        m_k0 = m_t[:, None] & (o_k0[None, :] < K)
        p_k0 = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k0[None, :]
        b_k0 = tl.load(p_k0, mask=m_k0, other=0.0, eviction_policy=EL)
        p_dw0 = dw + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k0[None, :]
        b_dw0 = tl.load(p_dw0, mask=m_k0, other=0.0, eviction_policy=EL)

    # The backend drops eviction_policy before LLVM lowering, so these hints emit
    # no machine code. They change the compile key, which changes the config the
    # sweep settles on; that selection effect is what is measured. M890P only.
    for i_k in tl.range(tl.cdiv(K, BK_DA), num_stages=4 if NARROW_DA else None):
        o_k = i_k * BK_DA + tl.arange(0, BK_DA)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k[None, :]
        p_dw = dw + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        # [BT, BK_DA]
        if SINGLE_K:
            b_k = b_k0
            b_dw = b_dw0
        else:
            b_k = tl.load(p_k, mask=m_k, other=0.0, eviction_policy=EL)
            b_dw = tl.load(p_dw, mask=m_k, other=0.0, eviction_policy=EL)
        if USE_G:
            b_kbg = (b_k * b_bg[:, None]).to(b_dw.dtype)
        else:
            b_kbg = (b_k * b_b[:, None]).to(b_dw.dtype)

        # only accumulate dA here; dkbg=A@dw is deferred to loop3
        # to eliminate the dk1 global store/load round-trip
        b_dA = tl.dot(b_dw, tl.trans(b_kbg), acc=b_dA)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv = dv + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        p_du = du + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0, eviction_policy=EF)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_du = tl.load(p_du, mask=m_v, other=0.0, eviction_policy=EF)
        if VALUE_FIRST:
            b_dvb = tl.dot(b_A, b_du)
        b_dA = tl.dot(b_du, tl.trans(b_vb), b_dA)
        if not VALUE_FIRST:
            b_dvb = tl.dot(b_A, b_du)
        b_dv = b_dvb * b_b[:, None]
        if STORE_DV_EARLY:
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)
        b_db += tl.sum(b_dvb * b_v, 1)
        if not STORE_DV_EARLY:
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_dA = tl.dot(tl.where(m_A, b_dA, 0).to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))

    if USE_G:
        b_dA *= exp2(b_g[:, None] - b_g[None, :])

    b_dA = tl.where(m_A, -b_dA, 0).to(k.dtype.element_ty)

    # hoist (dA*beta)^T out of the i_k loop: reused by all K blocks.
    # folding beta into dA lets both loop3 dots share the same B operand (b_k)
    # (dA^T @ (k*beta) == (dA*beta)^T @ k)
    b_dAbt = tl.trans((b_dA * b_b[:, None]).to(b_dA.dtype))
    tl.debug_barrier()
    for i_k in tl.range(tl.cdiv(K, BK), num_stages=2 if SHORT_DK else None):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k[None, :]
        p_dk = dk + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        p_dw = dw + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        if SINGLE_K:
            b_k = b_k0
            b_dw = b_dw0
        else:
            b_k = tl.load(p_k, mask=m_k, other=0.0)
            b_dw = tl.load(p_dw, mask=m_k, other=0.0, eviction_policy="evict_first")

        # dkb/dAkb share b_k as B-operand; dkbg uses b_dw (evict_first)
        b_dkb = tl.dot(b_dA, b_k)
        b_dAkb = tl.dot(b_dAbt, b_k)
        b_dkbg = tl.dot(b_A, b_dw)

        if USE_G:
            b_dk = b_dkb * b_b[:, None] + b_dAkb + b_dkbg * b_bg[:, None]
            # db/dg from dkbg
            b_t = b_g_exp * tl.sum(b_dkbg * b_k, 1)
            b_db += b_t
            b_dg += b_t * b_b
            # db/dg from dkb
            b_t = tl.sum(b_dkb * b_k, 1)
            b_db += b_t
            b_dg += b_t * b_b
            # dg from dAkb
            b_dg -= tl.sum(b_k * b_dAkb, 1)
        else:
            b_dk = b_dkb * b_b[:, None] + b_dAkb + b_dkbg * b_b[:, None]
            b_db += tl.sum(b_dkb * b_k, 1)
            b_db += tl.sum(b_dkbg * b_k, 1)

        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)

    # compute row offsets after the key loop to shorten their live range
    if SHORT_DK:
        row_base = (bos + i_t * BT) * HV + i_h
        row_offsets = o_A * HV
    else:
        row_base = bos * HV + i_h
        row_offsets = o_t * HV
    p_db = db + row_base + row_offsets
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)
    if USE_G:
        p_dg = dg + row_base + row_offsets
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)


def recompute_w_u_fwd_ppu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    w = k.new_empty(B, T, HV, K)
    u = torch.empty_like(v)
    swap = _SWAP_GRID.value and NT <= _GRID_AXIS1_MAX
    grid = (B*HV, NT) if swap else (NT, B*HV)
    recompute_w_u_fwd_kernel[grid](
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
    )
    return w, u


def prepare_wy_repr_bwd_ppu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *k.shape, v.shape[-1], v.shape[2]
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dk = k.new_empty(B, T, HV, K)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g) if g is not None else None
    db = torch.empty_like(beta)
    swap = _SWAP_GRID.value and NT <= _GRID_AXIS1_MAX
    grid = (B * HV, NT) if swap else (NT, B * HV)
    prepare_wy_repr_bwd_kernel[grid](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=du,
        dk=dk,
        dv=dv,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        SWAP_GRID=swap,
        EL="evict_last" if IS_PPU_M890 else "",
        EF="evict_first" if IS_PPU_M890 else "",
    )
    if H != HV:
        dk = sum_group_heads(dk, HV // H)
    return dk, dv, db, dg
