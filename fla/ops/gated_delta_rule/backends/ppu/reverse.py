# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.ppu import PPUAIUSharedLayout, PPUMMADistributedLayout
from triton.experimental.gluon.language.ppu.ppu0015 import aiu, async_copy, mma_v2

from fla.ops.gated_delta_rule.backends.ppu.tuning import gdn_autotune


@gluon.jit
def _prefetch(sq, sk, sw, so, sv, q, k, w, do, dv, ci, hk, hv, slab, T,
              H: gl.constexpr, HV: gl.constexpr, BT: gl.constexpr, BV: gl.constexpr):
    aiu.aiu_load(sq, q, [ci * BT, hk * 128], [T, H * 128])
    aiu.aiu_load(sk, k, [ci * BT, hk * 128], [T, H * 128])
    aiu.aiu_load(sw.index(ci % 2), w, [ci * BT, hv * 128], [T, HV * 128])
    aiu.aiu_load(so, do, [ci * BT, hv * 128 + slab * BV], [T, HV * 128])
    aiu.aiu_load(sv, dv, [ci * BT, hv * 128 + slab * BV], [T, HV * 128])
    async_copy.commit_group()


@triton.heuristics({'HAS_DHT': lambda a: a['dht'] is not None, 'HAS_DH0': lambda a: a['dh0'] is not None})
@gdn_autotune(
    configs=[
        triton.Config({'BV': bv}, num_warps=nw, num_stages=ns)
        for bv, nw, ns in [(64, 4, 2), (64, 4, 1), (32, 2, 2)]
    ],
    key=['B', 'H', 'HV', 'HAS_DHT', 'HAS_DH0'],
)
@triton.heuristics({
    'Q_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [a['BT'], 128], 16, 2),
    'V_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [a['BT'], a['BV']], 16, 2),
})
@gluon.jit(do_not_specialize=['T', 'B'])
def _reverse_kernel(q, k, w, g, dht, dh0, do, dh, dv, dv2, scale, T, B,
                    H: gl.constexpr, HV: gl.constexpr, BT: gl.constexpr, BV: gl.constexpr,
                    HAS_DHT: gl.constexpr, HAS_DH0: gl.constexpr, Q_LAYOUT: gl.constexpr, V_LAYOUT: gl.constexpr):
    gl.static_assert(128 % BV == 0)
    slab = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[nw, 1], instr_shape=[16, 16])
    a16: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b16: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    a32: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=1)
    b32: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=1)
    stored: gl.constexpr = gl.BlockedLayout([2, 1], [8, 4], [nw, 1], [0, 1])
    loaded: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [nw, 1], [1, 0])
    sq = gl.allocate_shared_memory(q.dtype.element_ty, [BT, 128], Q_LAYOUT)
    sk = gl.allocate_shared_memory(k.dtype.element_ty, [BT, 128], Q_LAYOUT)
    sw_tiles = gl.allocate_shared_memory(w.dtype.element_ty, [2, BT, 128], Q_LAYOUT)
    so = gl.allocate_shared_memory(do.dtype.element_ty, [BT, BV], V_LAYOUT)
    sv = gl.allocate_shared_memory(dv.dtype.element_ty, [BT, BV], V_LAYOUT)
    vv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, mma))
    kk = gl.arange(0, 128, layout=gl.SliceLayout(0, mma))
    ii = gl.arange(0, BT, layout=gl.SliceLayout(0, mma))
    svv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, stored))
    skk = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    sii = gl.arange(0, BT, layout=gl.SliceLayout(0, stored))
    raw_i = gl.arange(0, BT, layout=gl.SliceLayout(1, loaded))
    nt = gl.cdiv(T, BT)
    state = gl.zeros((BV, 128), gl.float32, layout=mma)
    if HAS_DHT:
        state = gl.load(dht + bh * 128 * 128 + kk[None, :] * 128 + vv[:, None]).to(gl.float32)
    q += batch * T * H * 128
    k += batch * T * H * 128
    w += batch * T * HV * 128
    do += batch * T * HV * 128
    dv += batch * T * HV * 128
    _prefetch(sq, sk, sw_tiles, so, sv, q, k, w, do, dv, nt - 1, hk, hv, slab, T, H, HV, BT, BV)
    for ci in range(nt - 1, -1, -1):
        snapshot = gl.convert_layout(state.to(dh.dtype.element_ty), stored)
        gl.store(dh + ((batch * nt + ci) * HV + hv) * 128 * 128 + skk[None, :] * 128 + svv[:, None], snapshot)
        async_copy.wait_group(0)
        gl.barrier()
        sw = sw_tiles.index(ci % 2)
        tt = ci.to(gl.int64) * BT + ii
        gate = gl.load(g + (batch * T + tt) * HV + hv, mask=tt < T, other=0)
        last = gl.load(g + (batch * T + gl.minimum(ci * BT + BT, T) - 1) * HV + hv)
        raw_gate = gl.load(g + (batch * T + ci * BT + raw_i) * HV + hv, mask=ci * BT + raw_i < T, other=0)
        ha = gl.convert_layout(state.to(k.dtype.element_ty), a16, assert_trivial=True)
        kb = sk.permute((1, 0)).load(b16)
        local_grad = sv.permute((1, 0)).load(mma)
        value_grad = mma_v2(ha, kb, gl.zeros((BV, BT), gl.float32, layout=mma))
        # The BF16 state has been consumed. Decay the FP32 state before the next two products.
        decayed_state = state * gl.exp2(last)
        ot = so.permute((1, 0)).load(mma).to(gl.float32)
        oa = gl.convert_layout(ot, a32)
        raw_q = sq.load(loaded).to(gl.float32)
        value_grad *= gl.where(tt < T, gl.exp2(last - gate), 0.)[None, :]
        value_grad += local_grad
        grad_stored = gl.convert_layout(value_grad.to(dv2.dtype.element_ty), stored)
        stt = ci.to(gl.int64) * BT + sii
        gl.store(dv2 + ((batch * T + stt[None, :]) * HV + hv) * 128 + svv[:, None], grad_stored,
                 mask=stt[None, :] < T)
        va = gl.convert_layout((-value_grad).to(w.dtype.element_ty), a16, assert_trivial=True)
        # Only W is read after this barrier. Refill the other four tiles in place.
        gl.barrier()
        if ci > 0:
            _prefetch(sq, sk, sw_tiles, so, sv, q, k, w, do, dv, ci - 1, hk, hv, slab, T, H, HV, BT, BV)
        qb = gl.convert_layout(raw_q * gl.exp2(raw_gate)[:, None], b32)
        contribution = mma_v2(oa, qb, gl.zeros((BV, 128), gl.float32, layout=mma), input_precision='tf32')
        wb = sw.load(b16)
        update = mma_v2(va, wb, contribution * scale)
        state = decayed_state + update
    if HAS_DH0:
        gl.store(dh0 + bh * 128 * 128 + kk[None, :] * 128 + vv[:, None], state)
