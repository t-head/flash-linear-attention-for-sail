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


@gluon.jit
def _prefetch(sq, sk, su, sw, ss, q, k, u, w, scores, ci, hk, hv, slab, nt, T,
              H: gl.constexpr, HV: gl.constexpr, BV: gl.constexpr):
    slot = ci % 2
    aiu.aiu_load(sq.index(slot), q, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk.index(slot), k, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(su.index(slot), u, [ci * 32, hv * 128 + slab * BV], [T, HV * 128])
    aiu.aiu_load(sw.index(slot), w, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(ss.index(slot), scores, [ci * 32, 0], [nt * 32, 32])
    async_copy.commit_group()


@triton.heuristics({
    'Q_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, 128], 16, 2),
    'COEFF_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, 32], 16, 2),
    'V_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, args['BV']], 16, 2),
})
@gluon.jit(do_not_specialize=['T'])
def _state_kernel(q, k, u, gp, w, scores, h0, output, ht, scale, T,
                  H: gl.constexpr, HV: gl.constexpr, BV: gl.constexpr,
                  Q_LAYOUT: gl.constexpr, COEFF_LAYOUT: gl.constexpr, V_LAYOUT: gl.constexpr):
    gl.static_assert(128 % BV == 0)
    pid = gl.program_id(0).to(gl.int64)
    slabs: gl.constexpr = 128 // BV
    slab, bh = pid % slabs, pid // slabs
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    bos = batch * T
    nt = gl.cdiv(T, 32)
    first = bh * nt
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[nw, 1], instr_shape=[16, 16])
    a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    store_layout: gl.constexpr = gl.BlockedLayout([2, 1], [8, 4], [nw, 1], [0, 1])
    sq_all = gl.allocate_shared_memory(q.dtype.element_ty, [2, 32, 128], Q_LAYOUT)
    sk_all = gl.allocate_shared_memory(k.dtype.element_ty, [2, 32, 128], Q_LAYOUT)
    sw_all = gl.allocate_shared_memory(w.dtype.element_ty, [2, 32, 128], Q_LAYOUT)
    ss_all = gl.allocate_shared_memory(scores.dtype.element_ty, [2, 32, 32], COEFF_LAYOUT)
    su_all = gl.allocate_shared_memory(u.dtype.element_ty, [2, 32, BV], V_LAYOUT)
    vv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, mma))
    kk = gl.arange(0, 128, layout=gl.SliceLayout(0, mma))
    ii = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    svv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, store_layout))
    sii = gl.arange(0, 32, layout=gl.SliceLayout(0, store_layout))
    state_offset = bh * 128 * 128 + kk[None, :] * 128 + vv[:, None]
    if h0 is not None:
        state = gl.load(h0 + state_offset, mask=vv[:, None] < 128, other=0).to(gl.float32)
    else:
        state = gl.full((BV, 128), 0., gl.float32, layout=mma)
    q += bos * H * 128
    k += bos * H * 128
    u += bos * HV * 128
    w += bos * HV * 128
    scores += first * 32 * 32
    _prefetch(sq_all, sk_all, su_all, sw_all, ss_all, q, k, u, w, scores, 0, hk, hv, slab, nt, T, H, HV, BV)
    for ci in range(nt):
        if BV == 64:
            last = gl.load(gp + (bos + gl.minimum(ci * 32 + 31, T - 1)) * HV + hv)
        tt = ci.to(gl.int64) * 32 + ii
        gate = gl.load(gp + (bos + tt) * HV + hv, mask=tt < T, other=0)
        # publish this tile and retire readers of the buffer about to be reused
        async_copy.wait_group(0)
        gl.barrier()
        if ci + 1 < nt:
            _prefetch(
                sq_all, sk_all, su_all, sw_all, ss_all, q, k, u, w, scores,
                ci + 1, hk, hv, slab, nt, T, H, HV, BV,
            )
        sq = sq_all.index(ci % 2)
        sk = sk_all.index(ci % 2)
        su = su_all.index(ci % 2)
        sw = sw_all.index(ci % 2)
        ss = ss_all.index(ci % 2)
        ha = gl.convert_layout(state.to(q.dtype.element_ty), a_layout, assert_trivial=True)
        wb = sw.permute((1, 0)).load(b_layout)
        val = gl.convert_layout(su.permute((1, 0)).load(a_layout), mma, assert_trivial=True)
        prediction = mma_v2(ha, wb, gl.zeros((BV, 32), gl.float32, layout=mma))
        if BV != 64:
            last = gl.load(gp + (bos + gl.minimum(ci * 32 + 31, T - 1)) * HV + hv)
        qb = sq.permute((1, 0)).load(b_layout)
        projection = mma_v2(ha, qb, gl.zeros((BV, 32), gl.float32, layout=mma))
        # apply decay before BF16 rounding only for the state update
        residual = gl.where(tt[None, :] < T, val.to(gl.float32) - prediction, 0.)
        weighted = residual * gl.where(tt < T, gl.exp2(last - gate), 0.)[None, :]
        ea = gl.convert_layout(residual.to(u.dtype.element_ty), a_layout, assert_trivial=True)
        da = gl.convert_layout(weighted.to(k.dtype.element_ty), a_layout, assert_trivial=True)
        sb = ss.permute((1, 0)).load(b_layout)
        correction = mma_v2(ea, sb, gl.zeros((BV, 32), gl.float32, layout=mma))
        kb = sk.load(b_layout)
        state = mma_v2(da, kb, state * gl.exp2(last))
        result = projection * gl.exp2(gate)[None, :] * scale + correction * scale
        stored = gl.convert_layout(result.to(output.dtype.element_ty), store_layout)
        stt = ci.to(gl.int64) * 32 + sii
        out = output + ((bos + stt[None, :]) * HV + hv) * 128 + svv[:, None]
        gl.store(out, stored, mask=(stt[None, :] < T) & (svv[:, None] < 128))
    if ht is not None:
        if h0 is not None:
            # reuse the output layout to shorten the lifetime of initial-state addresses
            skk = gl.arange(0, 128, layout=gl.SliceLayout(0, store_layout)).to(gl.int64)
            final = gl.convert_layout(state, store_layout)
            final_offset = bh * 128 * 128 + skk[None, :] * 128 + svv[:, None]
            gl.store(ht + final_offset, final, mask=svv[:, None] < 128)
        else:
            gl.store(ht + state_offset, state, mask=vv[:, None] < 128)
