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
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2
from fla.ops.utils.ppu import USE_AIU, supports_gdn
from fla.utils import autotune_cache_kwargs, restore_cuda_stack
from fla.utils.hardware import IS_PPU_810E, IS_PPU_M890

_ON_M890 = tl.constexpr(IS_PPU_M890)
_ON_810E = tl.constexpr(IS_PPU_810E)


@triton.jit
def _load_state(p, o_k, o_v, K: tl.constexpr, V: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    if STATE_V_FIRST:
        return tl.trans(tl.load(p + o_v[:, None] * K + o_k[None, :])).to(tl.float32)
    return tl.load(p + o_k[:, None] * V + o_v[None, :]).to(tl.float32)


@triton.jit
def _store_state(p, b_h, o_k, o_v, K: tl.constexpr, V: tl.constexpr, STATE_V_FIRST: tl.constexpr):
    if STATE_V_FIRST:
        tl.store(p + o_v[:, None] * K + o_k[None, :], tl.trans(b_h.to(p.dtype.element_ty)))
    else:
        tl.store(p + o_k[:, None] * V + o_v[None, :], b_h.to(p.dtype.element_ty))


_FWD_H_CONFIGS = [
    triton.Config({'BV': bv, 'BK': 64}, num_warps=nw, num_stages=ns)
    for nw in [4, 8, 16]
    for ns in [2, 3, 4]
    for bv in [32, 64, 128]
]
# Narrow value tiles expose more independent work when there are few value heads.
if IS_PPU_M890:
    _FWD_H_CONFIGS += [
        triton.Config({'BV': 16, 'BK': 128}, num_warps=4, num_stages=2),
        triton.Config({'BV': 16, 'BK': 128, 'PREFETCH_NARROW_G': True}, num_warps=4, num_stages=3),
        triton.Config({'BV': 16, 'BK': 128}, num_warps=8, num_stages=3),
        triton.Config({'BV': 16, 'BK': 128}, num_warps=8, num_stages=4),
        triton.Config({'BV': 32, 'BK': 128}, num_warps=8, num_stages=3),
    ]
if IS_PPU_810E:
    _FWD_H_CONFIGS += [
        triton.Config({'BV': 16, 'PREPARE_DECAY': True}, num_warps=2, num_stages=2),
        triton.Config({'BV': 16}, num_warps=4, num_stages=2),
    ]


def _prune_fwd_h_configs(configs, named_args, **kwargs):
    hv = {**named_args, **kwargs}['HV']
    keys = (64, 128) if IS_PPU_M890 and hv <= 12 else (64,)
    return [c for c in configs if c.kwargs.get('BK', 64) in keys and c.kwargs['BV'] in (16, 32, 64, 128)]


def _m890_fwd_h_bench(fn, quantiles=None, **kwargs):
    """Time the recurrence with producer data still resident in the cache."""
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
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_VALUE': lambda args: args['v_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_FWD_H_CONFIGS,
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST', 'IS_VARLEN', 'STORE_FINAL_STATE'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_configs},
    **({**autotune_cache_kwargs, 'do_bench': restore_cuda_stack(_m890_fwd_h_bench)} if IS_PPU_M890 else autotune_cache_kwargs),
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_ppu(
    k,
    v,
    w,
    v_new,
    g,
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

    h += (boh * HV + i_h).to(tl.int64) * K*V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V

    DT_W = w.dtype.element_ty
    DT_K = k.dtype.element_ty

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    o_v = i_v * BV + tl.arange(0, BV)
    o_k1 = tl.arange(0, BK)
    o_k2 = o_k1 + BK
    b_h1 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > BK:
        b_h2 = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h1 += _load_state(h0, o_k1, o_v, K, V, STATE_V_FIRST)
        if K > BK:
            b_h2 += _load_state(h0, o_k2, o_v, K, V, STATE_V_FIRST)

    GROUPED: tl.constexpr = H < HV and not STATE_V_FIRST
    REPLAY_NARROW: tl.constexpr = (
        _ON_M890 and GROUPED and not STORE_FINAL_STATE and USE_AIU and PREFETCH_NARROW_G
        and BK == 128 and BV == 16 and HV > 4 and HV <= 10
    )
    DEFER_VALUE: tl.constexpr = (REPLAY_NARROW and HV >= 8) or (
        _ON_M890 and GROUPED and STORE_FINAL_STATE
        and ((BK == 128 and BV == 16 and HV <= 8) or (BK == 64 and BV == 32 and HV <= 20))
    )
    DENSE_PREFETCH: tl.constexpr = (
        _ON_810E and H == HV and HV == 16 and PREPARE_DECAY and BV == 16 and BK == 64 and not STATE_V_FIRST
    )
    CARRY_V: tl.constexpr = (PREFETCH_V and BV <= 16) or DENSE_PREFETCH
    STAGE_VALUE: tl.constexpr = (
        _ON_810E and GROUPED and HV == 24 and H == 8 and BK == 64 and BV == 32 and USE_AIU and STORE_FINAL_STATE
    )
    EARLY_DECAY: tl.constexpr = STAGE_VALUE or (PREPARE_DECAY and CARRY_V and STORE_FINAL_STATE and not STATE_V_FIRST)
    PREFETCH_G: tl.constexpr = REPLAY_NARROW or (DEFER_VALUE and (BV == 32 or PREFETCH_NARROW_G))
    LOCAL_GATE: tl.constexpr = HV > 8 and HV <= 16 and BK == 64
    RECOMPUTE_GATE: tl.constexpr = _ON_M890 and GROUPED and not STORE_FINAL_STATE and BV == 32 and not LOCAL_GATE
    DECAY_H1_EARLY: tl.constexpr = STAGE_VALUE or (RECOMPUTE_GATE and BK == 64)
    MID_RECOMPUTE: tl.constexpr = DECAY_H1_EARLY and HV <= 20
    CARRY_G: tl.constexpr = CARRY_V or PREFETCH_G or RECOMPUTE_GATE
    if CARRY_V or CARRY_G:
        o_t0 = tl.arange(0, BT).to(tl.int64)
        m_t0 = o_t0 < T
        if CARRY_V:
            p_v0 = v + o_t0[:, None] * (HV*V) + o_v[None, :]
            b_v_reg = tl.load(p_v0, mask=m_t0[:, None], other=0.0)
        if CARRY_G:
            last_idx0 = min(BT, T) - 1
            # Empty sequences still launch a program to copy the initial state to ht.
            p_g_last0 = g + (bos + last_idx0) * HV + i_h
            b_g_last_reg = tl.load(p_g_last0, mask=T > 0, other=0.0).to(tl.float32)
            p_g0 = g + (bos * HV + i_h).to(tl.int64) + o_t0 * HV
            b_g_reg = tl.load(p_g0, mask=m_t0, other=0.0).to(tl.float32)

    # A paired store covers both key blocks at the same value offset.
    PAIR_REPLAY: tl.constexpr = H == 2 and HV == 6 and USE_AIU and PREFETCH_V
    SHORT_PANEL: tl.constexpr = (
        _ON_810E and GROUPED and H == 2 and HV == 4 and STORE_FINAL_STATE
        and USE_AIU and CARRY_V and BV == 16 and BK == 64 and not PREPARE_DECAY
    )
    PAIR_STATE: tl.constexpr = DENSE_PREFETCH or SHORT_PANEL or (
        _ON_810E and GROUPED and BK == 64
        and (
            (BV == 16 and not PREPARE_DECAY and HV > 4 and HV <= 8 and (STORE_FINAL_STATE or HV == 8 or PAIR_REPLAY))
            or (BV == 16 and PREPARE_DECAY and HV > 8 and HV <= 16)
            or (BV == V and HV > 16 and HV <= 32)
        )
    )
    PAIR_NARROW: tl.constexpr = PAIR_STATE and BV == 16 and not PREPARE_DECAY
    PAIR_LATE: tl.constexpr = PAIR_STATE and BV == V and not STORE_FINAL_STATE
    LATE_STATE: tl.constexpr = not PAIR_STATE and (
        _ON_810E and GROUPED and BK == 64 and HV > 8 and HV <= 32
        and (BV == 16 or (BV == 128 and not STORE_FINAL_STATE))
    )
    DEFER_GATE_READ: tl.constexpr = (DENSE_PREFETCH and not STORE_FINAL_STATE) or (
        _ON_810E and GROUPED and BK == 64 and HV <= 32 and not STORE_FINAL_STATE
        and CARRY_V and BV == 16
    )

    MID_VALUE: tl.constexpr = MID_RECOMPUTE or SHORT_PANEL or (PAIR_NARROW and PAIR_REPLAY and not STORE_FINAL_STATE)
    STAGE_RECOMPUTE: tl.constexpr = (
        _ON_M890 and GROUPED and not STORE_FINAL_STATE and HV > 4 and HV < 8 and USE_AIU and BK == 128 and BV == 16
    )
    STAGGER_STATE: tl.constexpr = (
        _ON_M890 and GROUPED and USE_AIU and PREFETCH_NARROW_G and BK == 128 and BV == 16 and HV > 4 and HV < 8
    )
    LOCAL_ROWS: tl.constexpr = (
        _ON_M890 and GROUPED and USE_AIU and STORE_FINAL_STATE and BK == 64 and BV == 32
        and HV > 20 and HV <= 32 and HV <= 2 * H
    )
    if LOCAL_ROWS:
        tail = (T - (NT - 1) * BT).to(tl.int32)
    # Empty sequences can start one past the last token, so skip the loop
    # before its pipelined prologue issues loads past the buffer.
    if NT > 0:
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
            p_h = h + i_t_int64 * HV*K*V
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
                _store_state(p_h, b_h1, o_k1, o_v, K, V, STATE_V_FIRST)
            if K > BK and not LATE_STATE and not PAIR_STATE:
                _store_state(p_h, b_h2, o_k2, o_v, K, V, STATE_V_FIRST)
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
                    b_v_reg = tl.load(p_vn, mask=m_tn[:, None], other=0.0)
                if CARRY_G:
                    b_g_last = b_g_last_reg
                    b_g = b_g_reg
                    last_idx_n = min((i_t + 2) * BT, T) - 1
                    b_g_last_reg = tl.load(g + (bos * HV + last_idx_n * HV + i_h).to(tl.int64)).to(tl.float32)
                    if not DEFER_GATE_READ:
                        p_gn = g + (bos * HV + i_h).to(tl.int64) + o_tn * HV
                        b_g_reg = tl.load(p_gn, mask=m_tn, other=0.0).to(tl.float32)
            else:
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

            if STAGE_RECOMPUTE:
                p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
                b_v_in = tl.load(p_v, mask=m_t[:, None], other=0.0)
            elif USE_AIU:
                b_w = tl.aiu_load(w, (t_aiu, 0), (BT, BK), (T, HV*K), DT_W, (1, 0))
            else:
                p_w = w + o_t[:, None] * (HV*K) + o_k1[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None], other=0.0)
            if STAGGER_STATE:
                tl.store(p_rows + ROWS * V, high)
            b_v = tl.dot(b_w, b_h1.to(DT_W))
            if LATE_STATE:
                _store_state(p_h, b_h1, o_k1, o_v, K, V, STATE_V_FIRST)
            if DEFER_GATE_READ:
                p_gn = g + (bos * HV + i_h).to(tl.int64) + o_tn * HV
                b_g_reg = tl.load(p_gn, mask=m_tn, other=0.0).to(tl.float32)
            if DECAY_H1_EARLY:
                b_h1 *= exp2(b_g_last)
            if K > BK:
                if USE_AIU:
                    b_w = tl.aiu_load(w, (t_aiu, BK), (BT, BK), (T, HV*K), DT_W, (1, 0))
                else:
                    p_w = w + o_t[:, None] * (HV*K) + o_k2[None, :]
                    b_w = tl.load(p_w, mask=m_t[:, None], other=0.0)
                b_v = tl.dot(b_w, b_h2.to(DT_W), b_v)
                if LATE_STATE:
                    _store_state(p_h, b_h2, o_k2, o_v, K, V, STATE_V_FIRST)
            if PAIR_LATE:
                b_state = tl.reshape(tl.permute(tl.join(b_h1, b_h2), (2, 0, 1)), (K, BV))
                tl.store(p_state, b_state.to(p_state.dtype.element_ty))
            if CARRY_V or STAGE_RECOMPUTE or STAGE_VALUE:
                b_v = b_v_in - b_v
            else:
                p_v = v + start * (HV*V) + row[:, None] * (HV*V) + o_v[None, :]
                b_v = tl.load(p_v, mask=m_t[:, None], other=0.0) - b_v

            if SAVE_NEW_VALUE:
                p_v = v_new + start * (HV*V) + row[:, None] * (HV*V) + o_v[None, :]
                b_out = b_v.to(p_v.dtype.element_ty)
                if not DEFER_VALUE and not MID_VALUE:
                    tl.store(p_v, b_out, mask=m_t[:, None])

            if EARLY_DECAY:
                b_v = b_v * b_decay
            else:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            if not DECAY_H1_EARLY:
                b_h1 *= b_g_last
            if K > BK:
                b_h2 *= b_g_last

            if USE_AIU:
                b_k = tl.aiu_load(k, (0, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
            else:
                p_k = k + o_k1[:, None] + o_t[None, :] * (H*K)
                b_k = tl.load(p_k, mask=m_t[None, :], other=0.0)
            b_h1 = tl.dot(b_k, b_v.to(DT_K), b_h1)
            if SAVE_NEW_VALUE and MID_VALUE:
                tl.store(p_v, b_out, mask=m_t[:, None])
            if K > BK:
                if USE_AIU:
                    b_k = tl.aiu_load(k, (BK, t_aiu), (BK, BT), (H*K, T), DT_K, (0, 1))
                else:
                    p_k = k + o_k2[:, None] + o_t[None, :] * (H*K)
                    b_k = tl.load(p_k, mask=m_t[None, :], other=0.0)
                b_h2 = tl.dot(b_k, b_v.to(DT_K), b_h2)
            if SAVE_NEW_VALUE and DEFER_VALUE:
                tl.store(p_v, b_out, mask=m_t[:, None])

    if STORE_FINAL_STATE:
        _store_state(ht, b_h1, o_k1, o_v, K, V, STATE_V_FIRST)
        if K > BK:
            _store_state(ht, b_h2, o_k2, o_v, K, V, STATE_V_FIRST)


_DHU_CONFIGS = [
    triton.Config({'BV': bv, 'BK': bk}, num_warps=nw, num_stages=ns)
    for bv, bk, nw, ns in [
        (128, 128, 16, 2),
        (128, 32, 8, 2), (128, 32, 4, 2), (128, 32, 4, 1), (128, 32, 8, 1),
        (64, 32, 4, 2), (64, 32, 4, 1), (64, 32, 8, 2),
        (128, 64, 8, 2), (128, 64, 4, 2),
        (16, 64, 4, 2),
    ]
]
if IS_PPU_M890:
    _DHU_CONFIGS += [
        triton.Config({'BV': 32, 'BK': 64}, num_warps=8, num_stages=2),
        triton.Config({'BV': 64, 'BK': 64}, num_warps=8, num_stages=2),
        triton.Config({'BV': 16, 'BK': 128}, num_warps=4, num_stages=3),
    ]


def _prune_dhu_configs(configs, named_args, **kwargs):
    hv = {**named_args, **kwargs}['HV']
    configs = [c for c in configs if c.kwargs.get('BK') in (32, 64, 128) and c.kwargs['BV'] in (16, 32, 64, 128)]
    if IS_PPU_810E and hv <= 8:
        return [c for c in configs if c.kwargs['BV'] == 16 and c.kwargs['BK'] == 64]
    return configs


@triton.jit
def _update_dh(
    q, w, b_do, b_dv, b_dh, scale, b_g_exp, bg_last_exp,
    o_k, o_t, m_t, t_aiu, T, OFFSET: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, STAGE_QUERY: tl.constexpr,
):
    p_w = w + o_k[:, None] + o_t[None, :] * (HV*K)
    b_w = tl.load(p_w, mask=m_t[None, :], other=0.0)
    if STAGE_QUERY:
        b_q = tl.aiu_load(q, (OFFSET, t_aiu), (BK, BT), (H*K, T), tl.bfloat16, (0, 1))
    else:
        p_q = q + o_k[:, None] + o_t[None, :] * (H*K)
        b_q = tl.load(p_q, mask=m_t[None, :], other=0.0)
    b_dh *= bg_last_exp
    b_q = b_q * b_g_exp[None, :]
    return tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_DHU_CONFIGS,
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST', 'IS_VARLEN'],
    prune_configs_by={'early_config_prune': _prune_dhu_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_ppu(
    q,
    k,
    w,
    g,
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
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_AIU: tl.constexpr,
    IS_VARLEN: tl.constexpr,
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

    STAGE_QUERY: tl.constexpr = (
        _ON_810E and USE_AIU and not STATE_V_FIRST and BK == 64 and BV == 16
        and HV == 16 and (H == 4 or H == 8 or H == 16)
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
    if USE_INITIAL_STATE:
        dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K*V

    DT_K = k.dtype.element_ty

    o_v = i_v * BV + tl.arange(0, BV)
    o_k1 = tl.arange(0, BK)
    o_k2 = BK + o_k1
    o_k3 = 2*BK + o_k1
    o_k4 = 3*BK + o_k1
    b_dh1 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > BK:
        b_dh2 = tl.zeros([BK, BV], dtype=tl.float32)
    if K > 2 * BK:
        b_dh3 = tl.zeros([BK, BV], dtype=tl.float32)
        b_dh4 = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        b_dh1 += _load_state(dht, o_k1, o_v, K, V, STATE_V_FIRST)
        if K > BK:
            b_dh2 += _load_state(dht, o_k2, o_v, K, V, STATE_V_FIRST)
        if K > 2 * BK:
            b_dh3 += _load_state(dht, o_k3, o_v, K, V, STATE_V_FIRST)
            b_dh4 += _load_state(dht, o_k4, o_v, K, V, STATE_V_FIRST)

    GROUPED: tl.constexpr = H < HV and not STATE_V_FIRST
    GROUPED_DHU: tl.constexpr = _ON_810E and GROUPED and HV <= 32
    CARRY_BOTH: tl.constexpr = STAGE_QUERY or (GROUPED_DHU and HV <= 8 and BK == 64 and BV == 16)
    SINGLE_BLOCK_DO: tl.constexpr = _ON_M890 and BK == 128 and BV == 16
    WIDE_REUSE: tl.constexpr = SINGLE_BLOCK_DO and GROUPED and USE_AIU and HV > 2 * H and HV >= 8 and HV <= 12
    PREFETCH_G: tl.constexpr = SINGLE_BLOCK_DO and H < HV
    CARRY_DO: tl.constexpr = CARRY_BOTH or (
        _ON_M890 and HV == 2 * H and HV >= 6 and HV <= 12 and BV == 16 and not STATE_V_FIRST
    )
    LOAD_DO_EARLY: tl.constexpr = CARRY_DO or SINGLE_BLOCK_DO or (
        GROUPED_DHU and USE_AIU and HV >= 12 and BK == 32 and BV == 128
    )
    LATE_DH: tl.constexpr = WIDE_REUSE or (CARRY_DO and SINGLE_BLOCK_DO and HV >= 8)
    LATE_DV: tl.constexpr = _ON_M890 and GROUPED and BK == 64 and BV == 64
    DEFER_DH2: tl.constexpr = LATE_DV and USE_AIU and HV > 16 and HV <= 32
    PAIR_DH: tl.constexpr = (
        (GROUPED_DHU and LOAD_DO_EARLY and BV == V and BK == 32)
        or (CARRY_BOTH and (HV == 2 * H or HV == 16))
        or (_ON_M890 and GROUPED and HV > 12 and HV <= 16 and BK == 64 and BV == 32 and USE_AIU)
    )
    STAGGER_ROWS: tl.constexpr = USE_AIU and GROUPED and LATE_DH

    if CARRY_DO or PREFETCH_G:
        t_last = tl.maximum(NT - 1, 0).to(tl.int64) * BT + tl.arange(0, BT)
    if CARRY_BOTH:
        p_last_dv = dv + t_last[:, None] * (HV*V) + o_v[None, :]
        b_next_local = tl.load(p_last_dv, mask=(t_last < T)[:, None], other=0.0)
    if CARRY_DO:
        p_tail = do + t_last[:, None] * (HV*V) + o_v[None, :]
        b_next_do = tl.load(p_tail, mask=(t_last < T)[:, None], other=0.0)
    if PREFETCH_G:
        p_gate = g + bos * HV + i_h
        b_prefetch = tl.load(p_gate + t_last * HV, mask=t_last < T, other=0.0).to(tl.float32)
        b_end = tl.load(p_gate + tl.maximum(T - 1, 0) * HV, mask=T > 0, other=0.0).to(tl.float32)
    if NT > 0:
        for i_t in range(NT - 1, -1, -1):
            i_t_int64 = i_t.to(tl.int64)
            # aiu_load takes 32-bit offsets, while the varlen loop index is int64
            t_aiu = (i_t * BT).to(tl.int32)
            o_t = i_t_int64 * BT + tl.arange(0, BT)
            m_t = o_t < T
            p_dh = dh + i_t_int64 * HV*K*V
            if not LATE_DH and not PAIR_DH:
                _store_state(p_dh, b_dh1, o_k1, o_v, K, V, STATE_V_FIRST)
            if K > BK and not PAIR_DH and not DEFER_DH2:
                _store_state(p_dh, b_dh2, o_k2, o_v, K, V, STATE_V_FIRST)
            if K > 2 * BK and not PAIR_DH:
                _store_state(p_dh, b_dh3, o_k3, o_v, K, V, STATE_V_FIRST)
                _store_state(p_dh, b_dh4, o_k4, o_v, K, V, STATE_V_FIRST)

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
                    b_next_do = tl.load(p_prev, mask=(o_t >= BT)[:, None], other=0.0)
                else:
                    b_do = tl.load(p_do, mask=m_t[:, None], other=0.0, eviction_policy='evict_first')
            if USE_AIU:
                b_k = tl.aiu_load(k, (t_aiu, 0), (BT, BK), (T, H*K), DT_K, (1, 0))
            else:
                p_k = k + o_t[:, None] * (H*K) + o_k1[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None], other=0.0)
            if DEFER_DH2:
                _store_state(p_dh, b_dh2, o_k2, o_v, K, V, STATE_V_FIRST)
            if STAGGER_ROWS:
                tl.store(p_first + (BK // 2) * V, rest_rows)
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
            if CARRY_BOTH:
                b_local = b_next_local
                p_local = dv + tl.maximum(o_t - BT, 0)[:, None] * (HV*V) + o_v[None, :]
                b_next_local = tl.load(p_local, mask=(o_t >= BT)[:, None], other=0.0)
            if LATE_DH and not STAGGER_ROWS:
                _store_state(p_dh, b_dh1, o_k1, o_v, K, V, STATE_V_FIRST)

            if K > BK:
                if USE_AIU:
                    b_k = tl.aiu_load(k, (t_aiu, BK), (BT, BK), (T, H*K), DT_K, (1, 0))
                else:
                    p_k = k + o_t[:, None] * (H*K) + o_k2[None, :]
                    b_k = tl.load(p_k, mask=m_t[:, None], other=0.0)
                b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

            if PAIR_DH and K > 2*BK:
                b_pair = tl.join(b_dh3.to(dh.dtype.element_ty), b_dh4.to(dh.dtype.element_ty))
                b_pair = tl.reshape(tl.permute(b_pair, (2, 0, 1)), (2 * BK, BV))
                tl.store(p_pair + 2 * BK * V, b_pair)
            if K > 2*BK:
                if USE_AIU:
                    b_k = tl.aiu_load(k, (t_aiu, 2*BK), (BT, BK), (T, H*K), DT_K, (1, 0))
                else:
                    p_k = k + o_t[:, None] * (H*K) + o_k3[None, :]
                    b_k = tl.load(p_k, mask=m_t[:, None], other=0.0)
                b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

            if K > 3*BK:
                if USE_AIU:
                    b_k = tl.aiu_load(k, (t_aiu, 3*BK), (BT, BK), (T, H*K), DT_K, (1, 0))
                else:
                    p_k = k + o_t[:, None] * (H*K) + o_k4[None, :]
                    b_k = tl.load(p_k, mask=m_t[:, None], other=0.0)
                b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

            b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
            if CARRY_BOTH:
                b_dv += b_local
            else:
                b_dv += tl.load(p_dv, mask=m_t[:, None], other=0.0, eviction_policy='evict_first')

            if not LATE_DV:
                tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None])
            b_neg = -b_dv.to(w.dtype.element_ty)
            if not LOAD_DO_EARLY:
                b_do = tl.load(p_do, mask=m_t[:, None], other=0.0, eviction_policy='evict_first')
            b_dh1 = _update_dh(
                q, w, b_do, b_neg, b_dh1, scale, b_g_exp, bg_last_exp, o_k1, o_t, m_t, t_aiu, T,
                0, H, HV, K, BK, BT, STAGE_QUERY,
            )
            if K > BK:
                b_dh2 = _update_dh(
                    q, w, b_do, b_neg, b_dh2, scale, b_g_exp, bg_last_exp, o_k2, o_t, m_t, t_aiu, T,
                    BK, H, HV, K, BK, BT, STAGE_QUERY,
                )
            if K > 2 * BK:
                b_dh3 = _update_dh(
                    q, w, b_do, b_neg, b_dh3, scale, b_g_exp, bg_last_exp, o_k3, o_t, m_t, t_aiu, T,
                    2 * BK, H, HV, K, BK, BT, STAGE_QUERY,
                )
            if K > 3 * BK:
                b_dh4 = _update_dh(
                    q, w, b_do, b_neg, b_dh4, scale, b_g_exp, bg_last_exp, o_k4, o_t, m_t, t_aiu, T,
                    3 * BK, H, HV, K, BK, BT, STAGE_QUERY,
                )
            if LATE_DV:
                tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None])

    if USE_INITIAL_STATE:
        _store_state(dh0, b_dh1, o_k1, o_v, K, V, STATE_V_FIRST)
        if K > BK:
            _store_state(dh0, b_dh2, o_k2, o_v, K, V, STATE_V_FIRST)
        if K > 2 * BK:
            _store_state(dh0, b_dh3, o_k3, o_v, K, V, STATE_V_FIRST)
            _store_state(dh0, b_dh4, o_k4, o_v, K, V, STATE_V_FIRST)


def _verify_fwd_h(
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
) -> tuple[bool, str | None]:
    if gk is not None:
        return False, 'per-channel gates use the default kernel'
    if initial_state is not None and (initial_state.device != k.device or not initial_state.is_contiguous()):
        return False, 'requires contiguous initial states on the same device'
    return supports_gdn(k, u, g, chunk_size, w)


@register(chunk_gated_delta_rule_fwd_h, backend=PPUBackend, verifier=_verify_fwd_h)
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
    chunk_gated_delta_rule_fwd_kernel_h_ppu[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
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
        USE_AIU=USE_AIU,
        PREFETCH_V=IS_PPU_810E and H < HV,
    )
    return h, v_new, final_state


def _verify_bwd_dhu(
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
) -> tuple[bool, str | None]:
    if gk is not None:
        return False, 'per-channel gates use the default kernel'
    if scale is None or any(x is not None and (x.device != k.device or not x.is_contiguous()) for x in (h0, dht)):
        return False, 'requires an explicit scale and contiguous states on the same device'
    return supports_gdn(k, do, g, chunk_size, q, w, dv)


@register(chunk_gated_delta_rule_bwd_dhu, backend=PPUBackend, verifier=_verify_bwd_dhu)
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
    chunk_gated_delta_rule_bwd_kernel_dhu_ppu[grid](
        q=q,
        k=k,
        w=w,
        g=g,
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
        USE_AIU=USE_AIU,
    )
    return dh, dh0, dv2
