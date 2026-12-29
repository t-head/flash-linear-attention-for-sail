# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Gated delta rule chunk-state kernels for PPU (T-Head ZW boards).

PPU variant of the shared blockdim64 kernels: AIU staging for the repeatedly-read
k/w blocks (and, on M890, for the bwd q/w blocks), an expanded fwd config space
(M890 also sweeps the K-split width BK and times the fwd_h candidates warm), and
a jointly autotuned BK/BV dhu sweep.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2
from fla.ops.utils.ppu import _aiu_enabled_for
from fla.utils import IS_PPU_810E, IS_PPU_M890, autotune_cache_kwargs

# PPU-verified expanded num_warps space (seq=8K, heads=16..128).
GATED_DELTA_RULE_FWD_H_NUM_WARPS = [4, 8, 16]
_ON_M890 = tl.constexpr(IS_PPU_M890)
_ON_810E = tl.constexpr(IS_PPU_810E)

# 810E keeps the historical list (no BK kwarg; the kernel's BK defaults to 64,
# which specializes to exactly the previous fixed 64-wide K split).
_FWD_H_CONFIGS = [
    triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
    for num_warps in GATED_DELTA_RULE_FWD_H_NUM_WARPS
    for num_stages in [2, 3, 4]
    for BV in [32, 64, 128]
]
if IS_PPU_M890:
    # BV=16 doubles the program count the sequential chunk loop needs at small HV;
    # BK=128 folds the two 64-wide K blocks into one, halving the w/k loads, h
    # stores and dots per chunk. Same fp32 accumulation and k order. Listed
    # explicitly because every candidate is compiled on the first call at a new key.
    _FWD_H_CONFIGS += [
        triton.Config({'BV': 16, 'BK': 128}, num_warps=4, num_stages=2),
        triton.Config({'BV': 16, 'BK': 128, 'PREFETCH_NARROW_G': True}, num_warps=4, num_stages=3),
        triton.Config({'BV': 16, 'BK': 128}, num_warps=8, num_stages=3),
        triton.Config({'BV': 16, 'BK': 128}, num_warps=8, num_stages=4),
        triton.Config({'BV': 32, 'BK': 128}, num_warps=8, num_stages=3),
    ]
if IS_PPU_810E:
    # The chunk recurrence is sequential per program, so at low HV the BV>=32 grid
    # leaves most of the 64 CUs idle. BV=16 doubles the program count without
    # changing the reduction order; each program re-loads the same w/k tiles, so
    # it only pays where grid fill dominates and is left to autotune per shape.
    _FWD_H_CONFIGS += [
        triton.Config({'BV': 16, 'PREPARE_DECAY': True}, num_warps=2, num_stages=2),
        triton.Config({'BV': 16}, num_warps=4, num_stages=2),
    ]


def _m890_aiu_qw(q, cu_seqlens, BT):
    """Whether the M890P may stage the dhu q/w blocks through the AIU.

    A staged block is unmasked, so the sequence has to tile into whole chunks; varlen
    stays on the plain path.
    """
    if not IS_PPU_M890 or cu_seqlens is not None:
        return False
    return q.shape[1] > 0 and q.shape[1] % BT == 0


def _prune_fwd_h_configs(configs, named_args, **kwargs):
    """Validate external cache entries as well as the built-in tiles."""
    args = {**named_args, **kwargs}
    hv = args.get('HV')
    # Four K blocks must cover every supported head (K <= 256). Legacy entries
    # omit BK and use the kernel default. Only small M890P grids use BK=128.
    allowed_bk = (64, 128) if IS_PPU_M890 and (hv is None or hv <= 12) else (64,)
    configs = [c for c in configs if c.kwargs.get('BK', 64) in allowed_bk]
    # keep the narrow gate prefetch for grouped scans that save the final state
    if IS_PPU_M890 and hv == 4 and args.get('K') == 128 and args.get('V') == 128:
        grouped = args.get('H', hv) < hv and not args.get('STATE_V_FIRST') and args.get('BT') == 64
        if not (grouped and args.get('STORE_FINAL_STATE') and args.get('USE_G') and not args.get('USE_GK')):
            return [c for c in configs if not c.kwargs.get('PREFETCH_NARROW_G')] or configs
    return configs


def _m890_fwd_h_bench(fn, quantiles=None, **kwargs):
    """Time a fwd_h candidate warm, the way the op is actually called.

    Triton's default benchmarker clears L2 before every repetition. This kernel
    reads the w/k/v tiles its producers have just written and is bound by the
    shared-memory pipe rather than DRAM, so a flushed sweep ranks the tiles by a
    cost the kernel never pays in situ. Keeping the repetitions resident restores
    the production ordering. Cold-path only: the autotuner calls this once per key.
    """
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        fn()
    end.record()
    torch.cuda.synchronize()
    estimate_ms = max(start.elapsed_time(end) / 5, 1e-3)
    for _ in range(max(1, int(5.0 / estimate_ms))):
        fn()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(max(8, int(20.0 / estimate_ms)))]
    for s, e in events:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in events)

    def q(p):
        idx = p * (len(times) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(times) - 1)
        return times[lo] + (times[hi] - times[lo]) * (idx - lo)

    return q(0.5) if quantiles is None else [q(p) for p in quantiles]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_VALUE': lambda args: args['v_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_FWD_H_CONFIGS,
    # h0 and ht can have the same dtype, so the tensor dtypes alone cannot distinguish replay
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST'] + (['STORE_FINAL_STATE', 'USE_G', 'USE_GK'] if IS_PPU_M890 else []),
    do_bench=_m890_fwd_h_bench if IS_PPU_M890 else None,
    prune_configs_by={'early_config_prune': _prune_fwd_h_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_AIU: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BK: tl.constexpr = 64,
    PREFETCH_V: tl.constexpr = False,
    PREFETCH_NARROW_G: tl.constexpr = False,
    PREPARE_DECAY: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    GROUPED_STATE: tl.constexpr = (
        H < HV and not STATE_V_FIRST and K == 128 and V == 128 and BT == 64 and k.dtype.element_ty == tl.bfloat16
    )
    # keep the pipelined scan out of a branch that merges live state tiles at the final store
    EARLY_EMPTY: tl.constexpr = (
        _ON_M890 and GROUPED_STATE and STORE_FINAL_STATE and USE_G and not USE_GK and (BV == 16 or BV == 32)
    )
    if EARLY_EMPTY:
        if NT == 0:
            # the value tiles partition the entire state, so each program can copy a contiguous slice
            offsets = i_nh * (K * V) + i_v * (K * BV) + tl.arange(0, K * BV).to(tl.int64)
            if USE_INITIAL_STATE:
                tl.store(ht + offsets, tl.load(h0 + offsets).to(tl.float32))
            else:
                tl.store(ht + offsets, tl.full((K * BV,), 0.0, tl.float32))
            return

    if STATE_V_FIRST:
        b_h1 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > BK:
            b_h2 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > 2*BK:
            b_h3 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > 3*BK:
            b_h4 = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > BK:
            b_h2 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > 2*BK:
            b_h3 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > 3*BK:
            b_h4 = tl.zeros([BK, BV], dtype=tl.float32)

    # calculate offset
    h += (boh * HV + i_h).to(tl.int64) * K*V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V

    # Resolve the element type once per kernel rather than at each aiu_load / cast site,
    # so the accessor is a single point of edit if it ever has to change. Well defined
    # here because w/k are kernel pointer args advanced only by integer offsets.
    DT_W = w.dtype.element_ty
    DT_K = k.dtype.element_ty

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, BK)
    m_k1 = o_k1 < K
    o_k2 = BK + o_k1
    m_k2 = o_k2 < K
    o_k3 = 2*BK + o_k1
    m_k3 = o_k3 < K
    o_k4 = 3*BK + o_k1
    m_k4 = o_k4 < K
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
            m_h0_1 = m_v[:, None] & m_k1[None, :]
        else:
            p_h0_1 = h0 + o_k1[:, None] * V + o_v[None, :]
            m_h0_1 = m_k1[:, None] & m_v[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
        if K > BK:
            if STATE_V_FIRST:
                p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
                m_h0_2 = m_v[:, None] & m_k2[None, :]
            else:
                p_h0_2 = h0 + o_k2[:, None] * V + o_v[None, :]
                m_h0_2 = m_k2[:, None] & m_v[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
        if K > 2*BK:
            if STATE_V_FIRST:
                p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
                m_h0_3 = m_v[:, None] & m_k3[None, :]
            else:
                p_h0_3 = h0 + o_k3[:, None] * V + o_v[None, :]
                m_h0_3 = m_k3[:, None] & m_v[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
        if K > 3*BK:
            if STATE_V_FIRST:
                p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
                m_h0_4 = m_v[:, None] & m_k4[None, :]
            else:
                p_h0_4 = h0 + o_k4[:, None] * V + o_v[None, :]
                m_h0_4 = m_k4[:, None] & m_v[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    # narrow tiles leave room to prefetch the next gate across the state update
    REPLAY_NARROW: tl.constexpr = (
        _ON_M890 and GROUPED_STATE and not STORE_FINAL_STATE and USE_G and not USE_GK and USE_AIU
        and PREFETCH_NARROW_G and BK == 128 and BV == 16 and HV > 4 and HV <= 10
        and w.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )
    DEFER_VALUE: tl.constexpr = (REPLAY_NARROW and HV >= 8) or (
        _ON_M890 and GROUPED_STATE and STORE_FINAL_STATE
        and (HV > 4 or (HV == 4 and PREFETCH_NARROW_G and USE_G and not USE_GK))
        and ((BK == 128 and BV == 16 and HV <= 8) or (BK == 64 and BV == 32 and HV <= 20))
    )
    DENSE_PREFETCH: tl.constexpr = (
        _ON_810E and H == HV and HV == 16 and PREPARE_DECAY and BV == 16 and BK == 64
        and K == 128 and V == 128 and BT == 64 and USE_G and not USE_GK and not STATE_V_FIRST
        and k.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
        and w.dtype.element_ty == tl.bfloat16 and h.dtype.element_ty == tl.bfloat16
    )
    CARRY_V: tl.constexpr = (PREFETCH_V and BV <= 16) or DENSE_PREFETCH
    STAGE_VALUE: tl.constexpr = (
        _ON_810E and GROUPED_STATE and HV == 24 and H == 8 and BK == 64 and BV == 32
        and USE_AIU and not CARRY_V and STORE_FINAL_STATE and USE_G and not USE_GK
        and v.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16 and h.dtype.element_ty == tl.bfloat16
    )
    EARLY_DECAY: tl.constexpr = STAGE_VALUE or (
        PREPARE_DECAY and CARRY_V and STORE_FINAL_STATE and USE_G and not USE_GK and not STATE_V_FIRST
        and K == 128 and V == 128 and BK == 64 and BT == 64 and k.dtype.element_ty == tl.bfloat16
    )

    PREFETCH_G: tl.constexpr = REPLAY_NARROW or (DEFER_VALUE and (BV == 32 or PREFETCH_NARROW_G))
    # avoid holding the next gate across both projections during recomputation
    LOCAL_GATE: tl.constexpr = HV > 8 and HV <= 16 and BK == 64 and USE_G and not USE_GK
    RECOMPUTE_GATE: tl.constexpr = _ON_M890 and GROUPED_STATE and not STORE_FINAL_STATE and BV == 32 and not LOCAL_GATE
    DECAY_H1_EARLY: tl.constexpr = STAGE_VALUE or (RECOMPUTE_GATE and USE_G and not USE_GK and BK == 64)
    MID_RECOMPUTE: tl.constexpr = DECAY_H1_EARLY and HV <= 20
    CARRY_G: tl.constexpr = USE_G and (CARRY_V or PREFETCH_G or RECOMPUTE_GATE)
    if CARRY_V or CARRY_G:
        o_t0 = tl.arange(0, BT).to(tl.int64)
        m_t0 = o_t0 < T
        if CARRY_V:
            p_v0 = v + o_t0[:, None] * (HV*V) + o_v[None, :]
            b_v_reg = tl.load(p_v0, mask=m_t0[:, None] & m_v[None, :], other=0.0)
        if CARRY_G:
            last_idx0 = min(BT, T) - 1
            # Empty sequences still launch a program to copy the initial state to ht.
            p_g_last0 = g + (bos + last_idx0) * HV + i_h
            b_g_last_reg = tl.load(p_g_last0, mask=T > 0, other=0.0).to(tl.float32)
            p_g0 = g + (bos * HV + i_h).to(tl.int64) + o_t0 * HV
            b_g_reg = tl.load(p_g0, mask=m_t0, other=0.0).to(tl.float32)

    # a paired store covers two complete key blocks at the same value offset
    PAIR_REPLAY: tl.constexpr = (
        H == 2 and HV == 6 and USE_AIU and PREFETCH_V
        and w.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )
    SHORT_PANEL: tl.constexpr = (
        _ON_810E and GROUPED_STATE and H == 2 and HV == 4 and STORE_FINAL_STATE and USE_G and not USE_GK
        and USE_AIU and CARRY_V and BV == 16 and BK == 64 and not PREPARE_DECAY
        and h.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16
    )
    PAIR_STATE: tl.constexpr = DENSE_PREFETCH or SHORT_PANEL or (
        _ON_810E and GROUPED_STATE and BK == 64 and USE_G and not USE_GK and h.dtype.element_ty == tl.bfloat16
        and (
            (BV == 16 and not PREPARE_DECAY and HV > 4 and HV <= 8 and (STORE_FINAL_STATE or PAIR_REPLAY))
            or (BV == 16 and PREPARE_DECAY and HV > 8 and HV <= 16)
            or (BV == V and HV > 16 and HV <= 32)
        )
    )
    PAIR_NARROW: tl.constexpr = PAIR_STATE and BV == 16 and not PREPARE_DECAY
    PAIR_LATE: tl.constexpr = PAIR_STATE and BV == V and not STORE_FINAL_STATE
    LATE_STATE: tl.constexpr = not PAIR_STATE and (
        _ON_810E and GROUPED_STATE and BK == 64 and HV > 8 and HV <= 32
        and (BV == 16 or (BV == 128 and not STORE_FINAL_STATE))
    )
    DEFER_GATE_READ: tl.constexpr = (DENSE_PREFETCH and not STORE_FINAL_STATE) or (
        _ON_810E and GROUPED_STATE and BK == 64 and HV <= 32 and HV != 8 and not STORE_FINAL_STATE
        and CARRY_V and BV == 16 and USE_G and not USE_GK
    )

    MID_VALUE: tl.constexpr = MID_RECOMPUTE or SHORT_PANEL or (PAIR_NARROW and PAIR_REPLAY and not STORE_FINAL_STATE)
    STAGE_RECOMPUTE: tl.constexpr = (
        _ON_M890 and GROUPED_STATE and not STORE_FINAL_STATE and HV > 4 and HV < 8
        and USE_AIU and BK == 128 and BV == 16 and USE_G and not USE_GK
        and w.dtype.element_ty == tl.bfloat16 and v.dtype.element_ty == tl.bfloat16
    )

    STAGGER_STATE: tl.constexpr = (
        _ON_M890 and GROUPED_STATE and USE_AIU and PREFETCH_NARROW_G and USE_G and not USE_GK
        and BK == 128 and BV == 16 and HV > 4 and HV < 8 and w.dtype.element_ty == tl.bfloat16
        and v.dtype.element_ty == tl.bfloat16 and h.dtype.element_ty == tl.bfloat16
    )
    # share the tail bound between the token mask and the last gate index
    LOCAL_ROWS: tl.constexpr = (
        _ON_M890 and GROUPED_STATE and USE_AIU and USE_G and not USE_GK and STORE_FINAL_STATE
        and BK == 64 and BV == 32 and HV > 20 and HV <= 32 and HV <= 2 * H and w.dtype.element_ty == tl.bfloat16
        and v.dtype.element_ty == tl.bfloat16
    )
    if LOCAL_ROWS:
        tail = (T - (NT - 1) * BT).to(tl.int32)
    # empty sequences must skip the pipelined prologue even when they end the packed buffer
    if EARLY_EMPTY or NT > 0:
        for i_t in range(NT):
            i_t_int64 = i_t.to(tl.int64)
            # aiu_load takes 32-bit offsets, while the varlen loop index is int64
            t_aiu = (i_t * BT).to(tl.int32)
            o_t = i_t_int64 * BT + tl.arange(0, BT)
            # share the 64-bit chunk base between the value load and store
            if MID_RECOMPUTE:
                row = tl.arange(0, BT)
                start = i_t_int64 * BT
            else:
                row = o_t
                start = 0
            if LOCAL_ROWS:
                valid = tl.where(i_t_int64 < NT - 1, BT, tail)
                m_t = tl.arange(0, BT) < valid
            else:
                m_t = o_t < T
            if STATE_V_FIRST:
                p_h1 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k1[None, :]
                m_h1 = m_v[:, None] & m_k1[None, :]
            else:
                p_h1 = h + i_t_int64 * HV*K*V + o_k1[:, None] * V + o_v[None, :]
                m_h1 = m_k1[:, None] & m_v[None, :]
            if STAGE_RECOMPUTE:
                b_w = tl.aiu_load(w, (t_aiu, 0), (BT, BK), (T, HV*K), DT_W, (1, 0))
            if STAGGER_STATE:
                # alternate row groups when saving the final state, otherwise write contiguous halves
                ROWS: tl.constexpr = 16 if STORE_FINAL_STATE else 64
                blocks = tl.reshape(b_h1.to(h.dtype.element_ty), (BK // (2 * ROWS), 2, ROWS, BV))
                blocks = tl.reshape(tl.permute(blocks, (0, 2, 3, 1)), (BK // 2, BV, 2))
                low, high = tl.split(blocks)
                offsets = tl.arange(0, BK // 2)
                groups = offsets // ROWS * (2 * ROWS) + offsets % ROWS
                p_rows = h + i_t_int64 * (HV*K*V) + groups[:, None] * V + o_v[None, :]
                tl.store(p_rows, low)
            elif not LATE_STATE and not PAIR_STATE:
                tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
            if K > BK:
                if STATE_V_FIRST:
                    p_h2 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k2[None, :]
                    m_h2 = m_v[:, None] & m_k2[None, :]
                else:
                    p_h2 = h + i_t_int64 * HV*K*V + o_k2[:, None] * V + o_v[None, :]
                    m_h2 = m_k2[:, None] & m_v[None, :]
                if not LATE_STATE and not PAIR_STATE:
                    tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
            if K > 2*BK:
                if STATE_V_FIRST:
                    p_h3 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k3[None, :]
                    m_h3 = m_v[:, None] & m_k3[None, :]
                else:
                    p_h3 = h + i_t_int64 * HV*K*V + o_k3[:, None] * V + o_v[None, :]
                    m_h3 = m_k3[:, None] & m_v[None, :]
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
            if K > 3*BK:
                if STATE_V_FIRST:
                    p_h4 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k4[None, :]
                    m_h4 = m_v[:, None] & m_k4[None, :]
                else:
                    p_h4 = h + i_t_int64 * HV*K*V + o_k4[:, None] * V + o_v[None, :]
                    m_h4 = m_k4[:, None] & m_v[None, :]
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)

            if PAIR_STATE:
                p_state = h + i_t_int64 * HV*K*V + tl.arange(0, K)[:, None] * V + o_v[None, :]
            if PAIR_STATE and not PAIR_NARROW and not PAIR_LATE:
                b_state = tl.reshape(tl.permute(tl.join(b_h1, b_h2), (2, 0, 1)), (K, BV))
                tl.store(p_state, b_state.to(p_state.dtype.element_ty))
            if LOCAL_ROWS:
                last_idx = i_t_int64 * BT + valid - 1
            else:
                last_idx = min((i_t + 1) * BT, T) - 1
            if CARRY_V or CARRY_G:
                # mask the final prefetch and clamp its scalar gate index
                o_tn = o_t + BT
                m_tn = o_tn < T
                if CARRY_V:
                    b_v_in = b_v_reg
                    p_vn = v + o_tn[:, None] * (HV*V) + o_v[None, :]
                    b_v_reg = tl.load(p_vn, mask=m_tn[:, None] & m_v[None, :], other=0.0)
                if CARRY_G:
                    b_g_last = b_g_last_reg
                    b_g = b_g_reg
                    last_idx_n = min((i_t + 2) * BT, T) - 1
                    b_g_last_reg = tl.load(g + (bos * HV + last_idx_n * HV + i_h).to(tl.int64)).to(tl.float32)
                    if not DEFER_GATE_READ:
                        p_gn = g + (bos * HV + i_h).to(tl.int64) + o_tn * HV
                        b_g_reg = tl.load(p_gn, mask=m_tn, other=0.0).to(tl.float32)
            elif USE_G:
                b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
                p_g = g + (bos * HV + i_h).to(tl.int64) + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)

            if EARLY_DECAY:
                b_decay = tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]

            if PAIR_NARROW:
                # cast before packing to keep the paired tile in bf16
                b_paired = tl.join(b_h1.to(p_state.dtype.element_ty), b_h2.to(p_state.dtype.element_ty))
                b_state = tl.reshape(tl.permute(b_paired, (2, 0, 1)), (K, BV))
                tl.store(p_state, b_state)

            if STAGE_VALUE:
                b_v_in = tl.aiu_load(v + i_v * BV, (t_aiu, 0), (BT, BV), (T, HV*V), tl.bfloat16, (1, 0))
            # aiu_load clamps rows only; its BK-wide column block walks the physical row
            # stride (HV*K here), so it is only safe when K tiles into exact BK-wide blocks.
            if STAGE_RECOMPUTE:
                p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
                b_v_in = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0)
            elif USE_AIU and K % BK == 0:
                b_w = tl.aiu_load(w, (t_aiu, 0), (BT, BK), (T, HV*K), DT_W, (1, 0))
            else:
                p_w = w + o_t[:, None] * (HV*K) + o_k1[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            if STAGGER_STATE:
                tl.store(p_rows + ROWS * V, high)
            if STATE_V_FIRST:
                b_v = tl.dot(b_w, tl.trans(b_h1).to(DT_W))
            else:
                b_v = tl.dot(b_w, b_h1.to(DT_W))
            if LATE_STATE:
                tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
            if DEFER_GATE_READ:
                p_gn = g + (bos * HV + i_h).to(tl.int64) + o_tn * HV
                b_g_reg = tl.load(p_gn, mask=m_tn, other=0.0).to(tl.float32)
            if DECAY_H1_EARLY:
                b_h1 *= exp2(b_g_last)
            if K > BK:
                if USE_AIU and K % BK == 0:
                    b_w = tl.aiu_load(w, (t_aiu, BK), (BT, BK), (T, HV*K), DT_W, (1, 0))
                else:
                    p_w = w + o_t[:, None] * (HV*K) + o_k2[None, :]
                    b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_v = tl.dot(b_w, tl.trans(b_h2).to(DT_W), b_v)
                else:
                    b_v = tl.dot(b_w, b_h2.to(DT_W), b_v)
                if LATE_STATE:
                    tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
            if K > 2*BK:
                if USE_AIU and K % BK == 0:
                    b_w = tl.aiu_load(w, (t_aiu, 2*BK), (BT, BK), (T, HV*K), DT_W, (1, 0))
                else:
                    p_w = w + o_t[:, None] * (HV*K) + o_k3[None, :]
                    b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_v = tl.dot(b_w, tl.trans(b_h3).to(DT_W), b_v)
                else:
                    b_v = tl.dot(b_w, b_h3.to(DT_W), b_v)
            if K > 3*BK:
                if USE_AIU and K % BK == 0:
                    b_w = tl.aiu_load(w, (t_aiu, 3*BK), (BT, BK), (T, HV*K), DT_W, (1, 0))
                else:
                    p_w = w + o_t[:, None] * (HV*K) + o_k4[None, :]
                    b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_v = tl.dot(b_w, tl.trans(b_h4).to(DT_W), b_v)
                else:
                    b_v = tl.dot(b_w, b_h4.to(DT_W), b_v)
            if PAIR_LATE:
                b_state = tl.reshape(tl.permute(tl.join(b_h1, b_h2), (2, 0, 1)), (K, BV))
                tl.store(p_state, b_state.to(p_state.dtype.element_ty))
            if CARRY_V or STAGE_RECOMPUTE or STAGE_VALUE:
                b_v = b_v_in - b_v
            else:
                p_v = v + start * (HV*V) + row[:, None] * (HV*V) + o_v[None, :]
                b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

            if SAVE_NEW_VALUE:
                p_v = v_new + start * (HV*V) + row[:, None] * (HV*V) + o_v[None, :]
                b_out = b_v.to(p_v.dtype.element_ty)
                if not DEFER_VALUE and not MID_VALUE:
                    tl.store(p_v, b_out, mask=m_t[:, None] & m_v[None, :])

            if USE_G:
                if EARLY_DECAY:
                    b_v = b_v * b_decay
                else:
                    b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                if not DECAY_H1_EARLY:
                    b_h1 *= b_g_last
                if K > BK:
                    b_h2 *= b_g_last
                if K > 2*BK:
                    b_h3 *= b_g_last
                if K > 3*BK:
                    b_h4 *= b_g_last

            if USE_GK:
                o_k1 = tl.arange(0, BK)
                b_gk_last1 = tl.load(gk + (bos + last_idx) * HV*K + i_h * K + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
                if STATE_V_FIRST:
                    b_h1 *= exp2(b_gk_last1)[None, :]
                else:
                    b_h1 *= exp2(b_gk_last1)[:, None]
                if K > BK:
                    o_k2 = BK + o_k1
                    b_gk_last2 = tl.load(gk + (bos + last_idx) * HV*K + i_h * K + o_k2,
                                         mask=(o_k2 < K), other=0.).to(tl.float32)
                    if STATE_V_FIRST:
                        b_h2 *= exp2(b_gk_last2)[None, :]
                    else:
                        b_h2 *= exp2(b_gk_last2)[:, None]
                if K > 2*BK:
                    o_k3 = 2*BK + o_k1
                    b_gk_last3 = tl.load(gk + (bos + last_idx) * HV*K + i_h * K + o_k3,
                                         mask=(o_k3 < K), other=0.).to(tl.float32)
                    if STATE_V_FIRST:
                        b_h3 *= exp2(b_gk_last3)[None, :]
                    else:
                        b_h3 *= exp2(b_gk_last3)[:, None]
                if K > 3*BK:
                    o_k4 = 3*BK + o_k1
                    b_gk_last4 = tl.load(gk + (bos + last_idx) * HV*K + i_h * K + o_k4,
                                         mask=(o_k4 < K), other=0.).to(tl.float32)
                    if STATE_V_FIRST:
                        b_h4 *= exp2(b_gk_last4)[None, :]
                    else:
                        b_h4 *= exp2(b_gk_last4)[:, None]
            # Delay the b_v cast into each dot: the aiu path feeds DT_K-typed blocks straight
            # in, and per-dot casts avoid a full-tile conversion of an already-loaded value.
            if USE_AIU and K % BK == 0:
                b_k = tl.aiu_load(k, (0, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
            else:
                p_k = k + o_k1[:, None] + o_t[None, :] * (H*K)
                b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h1 += tl.trans(tl.dot(b_k, b_v.to(DT_K)))
            else:
                b_h1 = tl.dot(b_k, b_v.to(DT_K), b_h1)
            if SAVE_NEW_VALUE and MID_VALUE:
                tl.store(p_v, b_out, mask=m_t[:, None] & m_v[None, :])
            if K > BK:
                if USE_AIU and K % BK == 0:
                    b_k = tl.aiu_load(k, (BK, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
                else:
                    p_k = k + o_k2[:, None] + o_t[None, :] * (H*K)
                    b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_h2 += tl.trans(tl.dot(b_k, b_v.to(DT_K)))
                else:
                    b_h2 = tl.dot(b_k, b_v.to(DT_K), b_h2)
            if K > 2*BK:
                if USE_AIU and K % BK == 0:
                    b_k = tl.aiu_load(k, (2*BK, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
                else:
                    p_k = k + o_k3[:, None] + o_t[None, :] * (H*K)
                    b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_h3 += tl.trans(tl.dot(b_k, b_v.to(DT_K)))
                else:
                    b_h3 = tl.dot(b_k, b_v.to(DT_K), b_h3)
            if K > 3*BK:
                if USE_AIU and K % BK == 0:
                    b_k = tl.aiu_load(k, (3*BK, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
                else:
                    p_k = k + o_k4[:, None] + o_t[None, :] * (H*K)
                    b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                if STATE_V_FIRST:
                    b_h4 += tl.trans(tl.dot(b_k, b_v.to(DT_K)))
                else:
                    b_h4 = tl.dot(b_k, b_v.to(DT_K), b_h4)

            if SAVE_NEW_VALUE and DEFER_VALUE:
                tl.store(p_v, b_out, mask=m_t[:, None] & m_v[None, :])

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k1[None, :]
            m_ht = m_v[:, None] & m_k1[None, :]
        else:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            m_ht = m_k1[:, None] & m_v[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > BK:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k2[None, :]
                m_ht = m_v[:, None] & m_k2[None, :]
            else:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                m_ht = m_k2[:, None] & m_v[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 2*BK:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k3[None, :]
                m_ht = m_v[:, None] & m_k3[None, :]
            else:
                p_ht = ht + o_k3[:, None] * V + o_v[None, :]
                m_ht = m_k3[:, None] & m_v[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 3*BK:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k4[None, :]
                m_ht = m_v[:, None] & m_k4[None, :]
            else:
                p_ht = ht + o_k4[:, None] * V + o_v[None, :]
                m_ht = m_k4[:, None] & m_v[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_ht)


def _prune_dhu_configs(configs, named_args, **kwargs):
    """The kernel splits K into at most four BK-wide tiles, so a config has to cover the
    whole head; K > 192 keeps BK=128 to avoid the extra bf16 dot error of narrower tiles.
    Cached configs written before BK existed carry only BV, cannot be checked for
    coverage, and are dropped so the cache entry is retired and re-tuned."""
    a = {**named_args, **kwargs}
    K = a['K']
    configs = [c for c in configs if 'BK' in c.kwargs and 4 * c.kwargs['BK'] >= K]
    if K > 192:
        return [c for c in configs if c.kwargs['BK'] >= 128]
    hv = a.get('HV')
    if IS_PPU_810E and hv is not None and hv <= 8:
        # At small HV the sweep does not reliably rank the narrow tile first, and
        # falling back to a wide one gives up most of the backward-pass gain.
        sel = [c for c in configs
               if (c.kwargs.get('BV'), c.kwargs.get('BK'), c.num_warps, c.num_stages) == (16, 64, 4, 2)]
        if sel:
            return sel
    return configs


# PPU-verified best BK/BV configs (seq=8K, heads=16..128): BK is autotuned
# jointly with BV, replacing the stock kernel's fixed 64-wide K split.
_DHU_CONFIGS = [
    triton.Config({'BV': 128, 'BK': 128}, num_warps=16, num_stages=2),
    triton.Config({'BV': 128, 'BK': 32}, num_warps=8, num_stages=2),
    # lower register pressure (nw=4, ns=1)
    triton.Config({'BV': 128, 'BK': 32}, num_warps=4, num_stages=2),
    triton.Config({'BV': 128, 'BK': 32}, num_warps=4, num_stages=1),
    triton.Config({'BV': 128, 'BK': 32}, num_warps=8, num_stages=1),
    # smaller BV=64 to halve shared mem & dh accumulator regs
    triton.Config({'BV': 64, 'BK': 32}, num_warps=4, num_stages=2),
    triton.Config({'BV': 64, 'BK': 32}, num_warps=4, num_stages=1),
    triton.Config({'BV': 64, 'BK': 32}, num_warps=8, num_stages=2),
    # BK=64 (fewer K-loop iterations)
    triton.Config({'BV': 128, 'BK': 64}, num_warps=8, num_stages=2),
    triton.Config({'BV': 128, 'BK': 64}, num_warps=4, num_stages=2),
]
if IS_PPU_M890:
    # BK=64 halves the number of statically unrolled [BK,BV] fp32 K groups, and the
    # narrower BV tiles raise the program count at small HV. K coverage stays with
    # _prune_dhu_configs (4*BK >= K, BK >= 128 for K > 192), so the BK=64 tiles are
    # pruned above K=192 and the wide-head list is the shared one. Only measured
    # winners are listed: each extra candidate is compiled on the first call at a new key.
    _DHU_CONFIGS += [
        triton.Config({'BV': 16, 'BK': 64}, num_warps=4, num_stages=2),
        triton.Config({'BV': 32, 'BK': 64}, num_warps=8, num_stages=2),
        triton.Config({'BV': 64, 'BK': 64}, num_warps=8, num_stages=2),
        # BK=128 folds K=128 into a single unrolled group; the extra stage keeps
        # the next chunk's k/w/q copies in flight behind the sequential recurrence.
        triton.Config({'BV': 16, 'BK': 128}, num_warps=4, num_stages=3),
    ]
if IS_PPU_810E:
    # The chunk recurrence is sequential per program, so at small HV the coarse-BV
    # grids leave most CUs idle; a narrow BV tile raises the program count to fill
    # the machine, and BK=64 halves the statically unrolled K-group instruction
    # count per program.
    _DHU_CONFIGS += [
        triton.Config({'BV': 16, 'BK': 64}, num_warps=4, num_stages=2),
    ]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_DHU_CONFIGS,
    # BV/BK stay out of the key since PPU shapes are fixed, so re-tuning per V
    # width is pure overhead.
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_dhu_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_AIU: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    AIU_QW: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV] or [BV, BK] per STATE_V_FIRST; BK is autotuned (32..128) instead of
    # the stock kernel's fixed 64-wide K split.
    if STATE_V_FIRST:
        b_dh1 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > BK:
            b_dh2 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > 2*BK:
            b_dh3 = tl.zeros([BV, BK], dtype=tl.float32)
        if K > 3*BK:
            b_dh4 = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_dh1 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > BK:
            b_dh2 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > 2*BK:
            b_dh3 = tl.zeros([BK, BV], dtype=tl.float32)
        if K > 3*BK:
            b_dh4 = tl.zeros([BK, BV], dtype=tl.float32)

    STAGE_QUERY: tl.constexpr = (
        _ON_810E and USE_AIU and USE_G and not USE_GK and not STATE_V_FIRST
        and K == 128 and V == 128 and BT == 64 and BK == 64 and BV == 16
        and HV == 16 and (H == 4 or H == 8 or H == 16)
        and q.dtype.element_ty == tl.bfloat16 and k.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16
        and dv.dtype.element_ty == tl.bfloat16 and do.dtype.element_ty == tl.bfloat16 and dh.dtype.element_ty == tl.bfloat16
    )
    if STAGE_QUERY and IS_VARLEN:
        bos = tl.where(T > 0, bos, 0)

    # calculate offset
    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * K*V
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K*V

    # Same single-point-of-edit rationale as the fwd kernel above.
    DT_K = k.dtype.element_ty

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, BK)
    m_k1 = o_k1 < K
    o_k2 = BK + o_k1
    m_k2 = o_k2 < K
    o_k3 = 2*BK + o_k1
    m_k3 = o_k3 < K
    o_k4 = 3*BK + o_k1
    m_k4 = o_k4 < K
    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht1 = dht + o_v[:, None] * K + o_k1[None, :]
            m_dht1 = m_v[:, None] & m_k1[None, :]
        else:
            p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
            m_dht1 = m_k1[:, None] & m_v[None, :]
        b_dh1 += tl.load(p_dht1, mask=m_dht1, other=0.0)
        if K > BK:
            if STATE_V_FIRST:
                p_dht2 = dht + o_v[:, None] * K + o_k2[None, :]
                m_dht2 = m_v[:, None] & m_k2[None, :]
            else:
                p_dht2 = dht + o_k2[:, None] * V + o_v[None, :]
                m_dht2 = m_k2[:, None] & m_v[None, :]
            b_dh2 += tl.load(p_dht2, mask=m_dht2, other=0.0)
        if K > 2*BK:
            if STATE_V_FIRST:
                p_dht3 = dht + o_v[:, None] * K + o_k3[None, :]
                m_dht3 = m_v[:, None] & m_k3[None, :]
            else:
                p_dht3 = dht + o_k3[:, None] * V + o_v[None, :]
                m_dht3 = m_k3[:, None] & m_v[None, :]
            b_dh3 += tl.load(p_dht3, mask=m_dht3, other=0.0)
        if K > 3*BK:
            if STATE_V_FIRST:
                p_dht4 = dht + o_v[:, None] * K + o_k4[None, :]
                m_dht4 = m_v[:, None] & m_k4[None, :]
            else:
                p_dht4 = dht + o_k4[:, None] * V + o_v[None, :]
                m_dht4 = m_k4[:, None] & m_v[None, :]
            b_dh4 += tl.load(p_dht4, mask=m_dht4, other=0.0)

    GATED_GROUPED_STATE: tl.constexpr = (
        H < HV and USE_G and not USE_GK and not STATE_V_FIRST
        and K == 128 and V == 128 and BT == 64 and k.dtype.element_ty == tl.bfloat16
    )
    GROUPED_DHU: tl.constexpr = (
        _ON_810E and GATED_GROUPED_STATE and HV <= 32
        and q.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16
        and do.dtype.element_ty == tl.bfloat16
    )
    # narrow tiles can prefetch both do and dv for the previous chunk
    CARRY_BOTH: tl.constexpr = STAGE_QUERY or (
        GROUPED_DHU and HV <= 8 and BK == 64 and BV == 16 and dv.dtype.element_ty == tl.bfloat16
    )
    SINGLE_BLOCK_DO: tl.constexpr = _ON_M890 and K == BK and BK == 128 and BV == 16 and BT == 64 and V == 128
    WIDE_REUSE: tl.constexpr = (
        SINGLE_BLOCK_DO and GATED_GROUPED_STATE and USE_AIU and HV > 2 * H and HV >= 8 and HV <= 12
        and q.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16
        and do.dtype.element_ty == tl.bfloat16 and dh.dtype.element_ty == tl.bfloat16
        and dv.dtype.element_ty == tl.bfloat16
    )
    PREFETCH_G: tl.constexpr = SINGLE_BLOCK_DO and H < HV
    CARRY_DO: tl.constexpr = CARRY_BOTH or (
        _ON_M890 and HV == 2 * H and HV >= 6 and HV <= 12 and BV == 16 and BT == 64 and K == 128 and V == 128
        and not STATE_V_FIRST and do.dtype.element_ty == tl.bfloat16
    )
    LOAD_DO_EARLY: tl.constexpr = CARRY_DO or SINGLE_BLOCK_DO or (
        GROUPED_DHU and USE_AIU and HV >= 12 and BK == 32 and BV == 128 and dv.dtype.element_ty == tl.bfloat16
    )

    LATE_DH: tl.constexpr = WIDE_REUSE or CARRY_DO and SINGLE_BLOCK_DO and HV >= 8
    LATE_DV: tl.constexpr = _ON_M890 and GATED_GROUPED_STATE and BK == 64 and BV == 64
    # Issue the first key load between the two state stores.
    DEFER_DH2: tl.constexpr = (
        _ON_M890 and GATED_GROUPED_STATE and USE_AIU and BK == 64 and HV > 16 and HV <= 32 and BV == 64
        and dh.dtype.element_ty == tl.bfloat16 and q.dtype.element_ty == tl.bfloat16
        and w.dtype.element_ty == tl.bfloat16 and do.dtype.element_ty == tl.bfloat16
    )
    SHARE_SIGNED_DV: tl.constexpr = (
        _ON_M890 and GATED_GROUPED_STATE and HV <= 16 and BK == 64 and BV == 32
        and q.dtype.element_ty == tl.bfloat16 and w.dtype.element_ty == tl.bfloat16
        and do.dtype.element_ty == tl.bfloat16
    )
    PAIR_DH: tl.constexpr = dh.dtype.element_ty == tl.bfloat16 and (
        (GROUPED_DHU and LOAD_DO_EARLY and BV == V and BK == 32)
        or (CARRY_BOTH and (HV == 2 * H or HV == 16))
        or (SHARE_SIGNED_DV and USE_AIU and HV > 12)
    )
    # interleave the two halves of the state gradient with gate and key loads
    STAGGER_ROWS: tl.constexpr = (
        USE_AIU and GATED_GROUPED_STATE and LATE_DH
        and q.dtype.element_ty == tl.bfloat16 and dh.dtype.element_ty == tl.bfloat16
    )

    if CARRY_DO or (PREFETCH_G and USE_G):
        t_last = tl.maximum(NT - 1, 0).to(tl.int64) * BT + tl.arange(0, BT)
    if CARRY_BOTH:
        p_last_dv = dv + t_last[:, None] * (HV*V) + o_v[None, :]
        b_next_local = tl.load(p_last_dv, mask=(t_last < T)[:, None] & m_v[None, :], other=0.0)
    if CARRY_DO:
        p_tail = do + t_last[:, None] * (HV*V) + o_v[None, :]
        b_next_do = tl.load(p_tail, mask=(t_last < T)[:, None] & m_v[None, :], other=0.0)
    if PREFETCH_G and USE_G:
        p_gate = g + bos * HV + i_h
        b_prefetch = tl.load(p_gate + t_last * HV, mask=t_last < T, other=0.0).to(tl.float32)
        b_end = tl.load(p_gate + tl.maximum(T - 1, 0) * HV, mask=T > 0, other=0.0).to(tl.float32)
    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        # aiu_load takes 32-bit offsets, while the varlen loop index is int64
        t_aiu = (i_t * BT).to(tl.int32)
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k1[None, :]
            m_dh1 = m_v[:, None] & m_k1[None, :]
        else:
            p_dh1 = dh + i_t_int64*HV*K*V + o_k1[:, None] * V + o_v[None, :]
            m_dh1 = m_k1[:, None] & m_v[None, :]
        if not LATE_DH and not PAIR_DH:
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > BK:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k2[None, :]
                m_dh2 = m_v[:, None] & m_k2[None, :]
            else:
                p_dh2 = dh + i_t_int64*HV*K*V + o_k2[:, None] * V + o_v[None, :]
                m_dh2 = m_k2[:, None] & m_v[None, :]
            if not PAIR_DH and not DEFER_DH2:
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 2*BK:
            if STATE_V_FIRST:
                p_dh3 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k3[None, :]
                m_dh3 = m_v[:, None] & m_k3[None, :]
            else:
                p_dh3 = dh + i_t_int64*HV*K*V + o_k3[:, None] * V + o_v[None, :]
                m_dh3 = m_k3[:, None] & m_v[None, :]
            if not PAIR_DH:
                tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_dh3)
        if K > 3*BK:
            if STATE_V_FIRST:
                p_dh4 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k4[None, :]
                m_dh4 = m_v[:, None] & m_k4[None, :]
            else:
                p_dh4 = dh + i_t_int64*HV*K*V + o_k4[:, None] * V + o_v[None, :]
                m_dh4 = m_k4[:, None] & m_v[None, :]
            if not PAIR_DH:
                tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_dh4)

        if PAIR_DH:
            b_pair = tl.join(b_dh1.to(dh.dtype.element_ty), b_dh2.to(dh.dtype.element_ty))
            b_pair = tl.reshape(tl.permute(b_pair, (2, 0, 1)), (2 * BK, BV))
            p_pair = dh + i_t_int64 * HV*K*V + tl.arange(0, 2 * BK)[:, None] * V + o_v[None, :]
            tl.store(p_pair, b_pair)
        if STAGGER_ROWS:
            part = tl.permute(tl.reshape(b_dh1.to(dh.dtype.element_ty), (2, BK // 2, BV)), (1, 2, 0))
            first_rows, rest_rows = tl.split(part)
            rows = tl.arange(0, BK // 2)
            p_first = dh + i_t_int64 * (HV*K*V) + rows[:, None] * V + o_v[None, :]
            tl.store(p_first, first_rows)
        last_idx = min((i_t_int64 + 1) * BT, T) - 1
        if USE_G:
            if PREFETCH_G:
                bg_last = b_end
                b_g = b_prefetch
                # only the last chunk can be partial
                prev = tl.maximum(o_t - BT, 0)
                end = tl.maximum(i_t_int64 * BT - 1, 0)
                b_prefetch = tl.load(p_gate + prev * HV, mask=o_t >= BT, other=0.0).to(tl.float32)
                b_end = tl.load(p_gate + end * HV, mask=i_t > 0, other=0.0).to(tl.float32)
            else:
                bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
                p_g = g + bos * HV + i_h + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            bg_last_exp = exp2(bg_last)
            b_g_exp = exp2(b_g)
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]
        if LOAD_DO_EARLY:
            if CARRY_DO:
                b_do = b_next_do
                p_prev = do + tl.maximum(o_t - BT, 0)[:, None] * (HV*V) + o_v[None, :]
                b_next_do = tl.load(p_prev, mask=(o_t >= BT)[:, None] & m_v[None, :], other=0.0)
            else:
                b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0, eviction_policy='evict_first')
            if USE_G:
                b_do *= b_g_exp[:, None]

        # Update dv
        # aiu path only when K tiles exactly into BK-wide blocks -- otherwise the tail
        # block reaches into the next head (same reason as the fwd kernel above).
        if USE_AIU and K % BK == 0:
            b_k = tl.aiu_load(k, (t_aiu, 0), (BT, BK), (T, H*K), DT_K, (1, 0))
        else:
            p_k = k + o_t[:, None] * (H*K) + o_k1[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_GK:
            o_k1 = tl.arange(0, BK)
            b_gk_last1 = tl.load(gk + last_idx * HV*K + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
        if DEFER_DH2:
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if STAGGER_ROWS:
            tl.store(p_first + (BK // 2) * V, rest_rows)
        if STATE_V_FIRST:
            b_dv = tl.dot(b_k, tl.trans(b_dh1).to(b_k.dtype))
        else:
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if CARRY_BOTH:
            b_local = b_next_local
            p_local = dv + tl.maximum(o_t - BT, 0)[:, None] * (HV*V) + o_v[None, :]
            b_next_local = tl.load(p_local, mask=(o_t >= BT)[:, None] & m_v[None, :], other=0.0)
        if LATE_DH and not STAGGER_ROWS:
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_dh1)

        if K > BK:
            if USE_AIU and K % BK == 0:
                b_k = tl.aiu_load(k, (t_aiu, BK), (BT, BK), (T, H*K), DT_K, (1, 0))
            else:
                p_k = k + o_t[:, None] * (H*K) + o_k2[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_GK:
                b_gk_last2 = tl.load(gk + last_idx * HV*K + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv = tl.dot(b_k, tl.trans(b_dh2).to(b_k.dtype), b_dv)
            else:
                b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

        if PAIR_DH and K > 2*BK:
            b_pair = tl.join(b_dh3.to(dh.dtype.element_ty), b_dh4.to(dh.dtype.element_ty))
            b_pair = tl.reshape(tl.permute(b_pair, (2, 0, 1)), (2 * BK, V))
            tl.store(p_pair + 2 * BK * V, b_pair)
        if K > 2*BK:
            if USE_AIU and K % BK == 0:
                b_k = tl.aiu_load(k, (t_aiu, 2*BK), (BT, BK), (T, H*K), DT_K, (1, 0))
            else:
                p_k = k + o_t[:, None] * (H*K) + o_k3[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if USE_GK:
                b_gk_last3 = tl.load(gk + last_idx * HV*K + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv = tl.dot(b_k, tl.trans(b_dh3).to(b_k.dtype), b_dv)
            else:
                b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

        if K > 3*BK:
            if USE_AIU and K % BK == 0:
                b_k = tl.aiu_load(k, (t_aiu, 3*BK), (BT, BK), (T, H*K), DT_K, (1, 0))
            else:
                p_k = k + o_t[:, None] * (H*K) + o_k4[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if USE_GK:
                b_gk_last4 = tl.load(gk + last_idx * HV*K + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv = tl.dot(b_k, tl.trans(b_dh4).to(b_k.dtype), b_dv)
            else:
                b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        if USE_G:
            b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
        if CARRY_BOTH:
            b_dv += b_local
        else:
            b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0, eviction_policy='evict_first')

        if not LATE_DV:
            tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])
        # negate dv once for both key blocks
        if SHARE_SIGNED_DV:
            b_signed_dv = -b_dv.to(w.dtype.element_ty)

        if not LOAD_DO_EARLY:
            b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0, eviction_policy='evict_first')
            if USE_G:
                b_do *= b_g_exp[:, None]
        if AIU_QW and K % BK == 0:
            b_w = tl.aiu_load(w, (0, t_aiu), (BK, BT), (HV*K, T), w.dtype.element_ty, (0, 1))
            b_q = tl.aiu_load(q, (0, t_aiu), (BK, BT), (H*K, T), q.dtype.element_ty, (0, 1))
        else:
            p_w = w + o_k1[:, None] + o_t[None, :] * (HV*K)
            p_q = q + o_k1[:, None] + o_t[None, :] * (H*K)
            b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if STAGE_QUERY:
                b_q = tl.aiu_load(q, (0, t_aiu), (BK, BT), (H*K, T), tl.bfloat16, (0, 1))
            else:
                b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_dh1 *= bg_last_exp
        if USE_GK:
            if STATE_V_FIRST:
                b_dh1 *= exp2(b_gk_last1)[None, :]
            else:
                b_dh1 *= exp2(b_gk_last1[:, None])
        # apply scale after the dot to preserve fp32 range
        if STATE_V_FIRST:
            b_dh1 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
        else:
            b_dh1 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale
            if SHARE_SIGNED_DV:
                b_dh1 = tl.dot(b_w, b_signed_dv, acc=b_dh1)
            else:
                b_dh1 = tl.dot((-b_w), b_dv.to(b_w.dtype), acc=b_dh1)
        if K > BK:
            if AIU_QW and K % BK == 0:
                b_w = tl.aiu_load(w, (BK, t_aiu), (BK, BT), (HV*K, T), w.dtype.element_ty, (0, 1))
                b_q = tl.aiu_load(q, (BK, t_aiu), (BK, BT), (H*K, T), q.dtype.element_ty, (0, 1))
            else:
                p_q = q + o_k2[:, None] + o_t[None, :] * (H*K)
                p_w = w + o_k2[:, None] + o_t[None, :] * (HV*K)
                if STAGE_QUERY:
                    b_q = tl.aiu_load(q, (BK, t_aiu), (BK, BT), (H*K, T), tl.bfloat16, (0, 1))
                else:
                    b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh2 *= bg_last_exp
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_dh2 *= exp2(b_gk_last2[:, None])
            if STATE_V_FIRST:
                b_dh2 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh2 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale
                if SHARE_SIGNED_DV:
                    b_dh2 = tl.dot(b_w, b_signed_dv, acc=b_dh2)
                else:
                    b_dh2 = tl.dot((-b_w), b_dv.to(b_w.dtype), acc=b_dh2)
        if K > 2*BK:
            p_q = q + o_k3[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k3[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh3 *= bg_last_exp
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_dh3 *= exp2(b_gk_last3[:, None])
            if STATE_V_FIRST:
                b_dh3 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh3 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale
                b_dh3 = tl.dot((-b_w), b_dv.to(b_w.dtype), acc=b_dh3)
        if K > 3*BK:
            p_q = q + o_k4[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k4[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh4 *= bg_last_exp
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_dh4 *= exp2(b_gk_last4[:, None])
            if STATE_V_FIRST:
                b_dh4 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh4 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale
                b_dh4 = tl.dot((-b_w), b_dv.to(b_w.dtype), acc=b_dh4)
        if LATE_DV:
            tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            m_dh0 = m_v[:, None] & m_k1[None, :]
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            m_dh0 = m_k1[:, None] & m_v[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > BK:
            if STATE_V_FIRST:
                p_dh1 = dh0 + o_v[:, None] * K + o_k2[None, :]
                m_dh1 = m_v[:, None] & m_k2[None, :]
            else:
                p_dh1 = dh0 + o_k2[:, None] * V + o_v[None, :]
                m_dh1 = m_k2[:, None] & m_v[None, :]
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > 2*BK:
            if STATE_V_FIRST:
                p_dh2 = dh0 + o_v[:, None] * K + o_k3[None, :]
                m_dh2 = m_v[:, None] & m_k3[None, :]
            else:
                p_dh2 = dh0 + o_k3[:, None] * V + o_v[None, :]
                m_dh2 = m_k3[:, None] & m_v[None, :]
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 3*BK:
            if STATE_V_FIRST:
                p_dh3 = dh0 + o_v[:, None] * K + o_k4[None, :]
                m_dh3 = m_v[:, None] & m_k4[None, :]
            else:
                p_dh3 = dh0 + o_k4[:, None] * V + o_v[None, :]
                m_dh3 = m_k4[:, None] & m_v[None, :]
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), mask=m_dh3)


def chunk_gated_delta_rule_fwd_h_ppu(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    if state_v_first:
        h = k.new_empty(B, NT, HV, V, K)
        # the kernel stores every element of ht (STORE_FINAL_STATE covers all
        # K/V tiles), so the zero-fill is a redundant memset
        final_state = k.new_empty(N, HV, V, K, dtype=torch.float32) if output_final_state else None
    else:
        h = k.new_empty(B, NT, HV, K, V)
        final_state = k.new_empty(N, HV, K, V, dtype=torch.float32) if output_final_state else None

    v_new = torch.empty_like(u) if save_new_value else None
    def grid(meta): return (triton.cdiv(V, meta['BV']) * N * HV,)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_AIU=_aiu_enabled_for(k, w),
        PREFETCH_V=IS_PPU_810E and H < HV,
    )
    return h, v_new, final_state


def chunk_gated_delta_rule_bwd_dhu_ppu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V, HV = *q.shape, do.shape[-1], do.shape[2]
    # N: the actual number of sequences in the batch with either equal or variable lengths
    BT = chunk_size
    assert K <= 256, "current kernel does not support head dimension being larger than 256."

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    if use_graph:
        if state_v_first:
            dh = get_static_buffer("dhu_dh_vf", (B, NT, HV, V, K), q.dtype, q.device)
        else:
            dh = get_static_buffer("dhu_dh", (B, NT, HV, K, V), q.dtype, q.device)
        dh0 = get_static_buffer("dhu_dh0", tuple(h0.shape), torch.float32, h0.device) if h0 is not None else None
        dv2 = get_static_buffer("dhu_dv2", tuple(dv.shape), dv.dtype, dv.device)
    else:
        if state_v_first:
            dh = q.new_empty(B, NT, HV, V, K)
        else:
            dh = q.new_empty(B, NT, HV, K, V)
        dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
        dv2 = torch.empty_like(dv)

    def grid(meta): return (triton.cdiv(V, meta['BV']) * N * HV,)
    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        dht=dht,
        dh0=dh0,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_AIU=_aiu_enabled_for(k),
        AIU_QW=gk is not None and g is None and _m890_aiu_qw(q, cu_seqlens, BT) and _aiu_enabled_for(q, w),
    )
    return dh, dh0, dv2
