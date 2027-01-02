# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU chunk-local scalar and vector scans."""

import torch
import triton
import triton.language as tl

from fla.ops.utils.backends.ppu.autotune import fla_cache_autotune
from fla.ops.utils.backends.ppu.hardware import IS_PPU_V900P
from fla.ops.utils.cumsum import BS_LIST
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import unflatten_program_id
from fla.utils import IS_PPU_M890, autotune_cache_kwargs, input_guard


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4]
    ],
    key=['B', 'H', 'BT', 'IS_VARLEN', 'REVERSE'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_bh, i_t = unflatten_program_id(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_s = s + bos*H + i_h + o_t * H
    p_o = o + bos*H + i_h + o_t * H
    # [BT]
    b_s = tl.load(p_s, mask=m_t, other=0.0).to(tl.float32)
    if REVERSE:
        b_o = tl.cumsum(b_s, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_s, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HP': lambda args: triton.next_power_of_2(args['H']),
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8]
    ],
    key=['B', 'H', 'BT', 'IS_VARLEN', 'REVERSE'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_scalar_kernel_heads(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    # One program per chunk covers all heads, so the [BT, H] tile is a contiguous
    # memory block instead of H separate stride-H gathers.
    i_b, i_t = unflatten_program_id(B)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    o_h = tl.arange(0, HP)
    m_t = o_t < T
    m_h = o_h < H
    m_th = m_t[:, None] & m_h[None, :]
    p_s = s + bos*H + o_t[:, None] * H + o_h[None, :]
    p_o = o + bos*H + o_t[:, None] * H + o_h[None, :]
    # [BT, HP]
    b_s = tl.load(p_s, mask=m_th, other=0.0).to(tl.float32)
    if REVERSE:
        b_o = tl.cumsum(b_s, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_s, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_th)


def chunk_local_cumsum_scalar_ppu(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H = g.shape
    assert chunk_size == 2**(chunk_size.bit_length()-1), "chunk_size must be a power of 2"
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if use_graph:
        # zero inactive rows: kda_gate_bwd reduces the entire output buffer
        o = torch.zeros_like(g, dtype=output_dtype or g.dtype)
    else:
        o = torch.empty_like(g, dtype=output_dtype or g.dtype)
    # M890P: the heads-tile kernel coalesces the stride-H gather; 810E keeps the
    # per-head kernel it was tuned on.
    if IS_PPU_M890 and H <= 32:
        kernel = chunk_local_cumsum_scalar_kernel_heads
        grid = (NT * B,)
    else:
        kernel = chunk_local_cumsum_scalar_kernel
        grid = (NT * B * H,)
    kernel[grid](
        s=g,
        o=o,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        BT=BT,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
    )
    return o


# The scan lowers to a different floating-point association for every panel width and warp count,
# so both are pinned rather than autotuned; these are the values the fast path was measured with.
_ALIGNED_SCAN_BS = 32
_ALIGNED_SCAN_WARPS = 1


def _aligned_vector_scan(
    g: torch.Tensor,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    use_graph: bool,
) -> bool:
    """Whether the chunk-local vector cumsum can run on the mask-free, local-offset scan path.

    The path drops the row and column masks, so it only covers dense inputs whose T divides into
    whole chunks and whose S into whole panels. It scans a transposed tile at a pinned panel width
    and warp count, so its prefix sums can differ from the general path's in the last bits, and
    ``flip_reverse`` reassociates a reverse scan further.
    """
    if not IS_PPU_V900P or cu_seqlens is not None or use_graph:
        return False
    _, T, H, S = g.shape
    if T <= 0 or T % chunk_size != 0 or S % _ALIGNED_SCAN_BS != 0:
        return False
    # in-chunk offsets must stay inside int32
    return chunk_size * H * S < 2**31


def _prune_aligned_vector_scan(configs, named_args, **kwargs):
    if not kwargs.get('ALIGNED_SCAN', (named_args or {}).get('ALIGNED_SCAN', False)):
        return configs
    return [triton.Config({'BS': _ALIGNED_SCAN_BS}, num_warps=_ALIGNED_SCAN_WARPS)]


@triton.heuristics({
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BS': BS}, num_warps=num_warps)
        for BS in BS_LIST
        for num_warps in [2, 4, 8]
    ],
    key=['B', 'H', 'S', 'BT', 'IS_VARLEN', 'REVERSE', 'ALIGNED_SCAN'],
    prune_configs_by={'early_config_prune': _prune_aligned_vector_scan},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_vector_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
    ALIGNED_SCAN: tl.constexpr = False,
    FLIP_REVERSE: tl.constexpr = False,
):
    if ALIGNED_SCAN:
        # Whole chunks and whole feature panels, so no masking is needed. The tile is transposed
        # so the scan runs along its last axis, which is cheaper here. The 64-bit part of the
        # address is the chunk base only; every in-chunk offset stays 32-bit.
        panel = tl.program_id(0)
        i_t = panel // (H * (S // BS))
        panel = panel - i_t * (H * (S // BS))
        base = i_t.to(tl.int64) * (BT * H * S)
        cols = panel * BS + tl.arange(0, BS)
        if REVERSE and FLIP_REVERSE:
            # Reading the chunk back to front turns the reverse scan into a forward one, whose
            # shuffle network is far shorter than the reverse scan's butterfly reductions. The
            # prefix sums are the same ones in a different floating-point association.
            tbase = (BT - 1 - tl.arange(0, BT)) * (H * S)
            reverse = False
        else:
            tbase = tl.arange(0, BT) * (H * S)
            reverse = REVERSE
        off = cols[:, None] + tbase[None, :]
        b_s = tl.load(s + base + off).to(tl.float32)
        if reverse:
            b_o = tl.cumsum(b_s, axis=1, reverse=True)
        else:
            b_o = tl.cumsum(b_s, axis=1)
        if HAS_SCALE:
            b_o *= scale
        tl.store(o + base + off, b_o.to(o.dtype.element_ty))
        return

    i_s, i_t = unflatten_program_id(tl.cdiv(S, BS))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_s = s + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    # [BT, BS]
    b_s = tl.load(p_s, mask=m_s, other=0.0).to(tl.float32)
    if REVERSE:
        b_o = tl.cumsum(b_s, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_s, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


def chunk_local_cumsum_vector(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    flip_reverse: bool = False,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    B, T, H, S = g.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    assert chunk_size == 2**(chunk_size.bit_length()-1), "chunk_size must be a power of 2"

    if use_graph:
        # zero inactive rows: kda_gate_bwd reduces the entire output buffer
        o = torch.zeros_like(g, dtype=output_dtype or g.dtype)
    else:
        o = torch.empty_like(g, dtype=output_dtype or g.dtype)

    aligned_scan = _aligned_vector_scan(
        g=g,
        chunk_size=BT,
        cu_seqlens=cu_seqlens,
        use_graph=use_graph,
    )

    def grid(meta):
        if aligned_scan:
            return (triton.cdiv(meta['S'], meta['BS']) * NT * B * H,)
        return (triton.cdiv(meta['S'], meta['BS']) * NT, B * H)

    # keep cumulative normalizer in fp32
    # this kernel is equivalent to the following for full dense chunks without scaling or reversal
    # g.view(B, NT, BT, H, S).cumsum(2, dtype=torch.float32).view(B, T, H, S)
    chunk_local_cumsum_vector_kernel[grid](
        s=g,
        o=o,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
        ALIGNED_SCAN=aligned_scan,
        FLIP_REVERSE=flip_reverse,
    )
    return o


@input_guard
def chunk_local_cumsum_ppu(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
    flip_reverse: bool = False,
    **kwargs,
) -> torch.Tensor:
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    if len(g.shape) == 3:
        return chunk_local_cumsum_scalar_ppu(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
    elif len(g.shape) == 4:
        return chunk_local_cumsum_vector(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
            flip_reverse=flip_reverse,
        )
    else:
        raise ValueError(
            f"Unsupported input shape {g.shape}, "
            f"which should be (B, T, H) or (B, T, H, D)",
        )
