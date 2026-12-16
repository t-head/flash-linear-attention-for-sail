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
def _prefetch(sq, sk, sv, sr, sm, q, k, v, r, m, ci, hk, hv, slab, nt, T,
              H: gl.constexpr, HV: gl.constexpr, BV: gl.constexpr):
    slot = ci % 2
    aiu.aiu_load(sq.index(slot), q, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk.index(slot), k, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sv.index(slot), v, [ci * 32, hv * 128 + slab * BV], [T, HV * 128])
    aiu.aiu_load(sr.index(slot), r, [ci * 128, 0], [nt * 128, 32])
    aiu.aiu_load(sm.index(slot), m, [ci * 32, 0], [nt * 32, 32])
    async_copy.commit_group()


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_H0': lambda args: args['h0'] is not None,
    'STORE_HT': lambda args: args['ht'] is not None,
})
@gdn_autotune(
    configs=[
        triton.Config({'BV': bv}, num_warps=nw, num_stages=ns)
        for bv, nw, ns in [(64, 4, 2), (32, 2, 2), (64, 4, 1)]
    ],
    key=['B', 'H', 'HV', 'USE_H0', 'STORE_HT', 'STATE_V_FIRST', 'IS_VARLEN'],
)
@triton.heuristics({
    'Q_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, 128], 16, 2),
    'R_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [128, 32], 16, 2),
    'M_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, 32], 16, 2),
    'V_LAYOUT': lambda args: PPUAIUSharedLayout.get_default_for(args['num_warps'], [32, args['BV']], 16, 2),
})
@gluon.jit(do_not_specialize=['T', 'B'])
def _state_kernel(q, k, v, gp, r, m, h0, output, ht, scale, T, B, cu_seqlens, offsets, state_indices,
                  H: gl.constexpr, STATE_V_FIRST: gl.constexpr, IS_VARLEN: gl.constexpr,
                  HV: gl.constexpr, BV: gl.constexpr, USE_H0: gl.constexpr, STORE_HT: gl.constexpr,
                  Q_LAYOUT: gl.constexpr, R_LAYOUT: gl.constexpr, M_LAYOUT: gl.constexpr, V_LAYOUT: gl.constexpr):
    # Flatten the grid so packed batches can exceed the 65,535 program limit on grid Y.
    pid = gl.program_id(0).to(gl.int64)
    slabs: gl.constexpr = gl.cdiv(128, BV)
    slab, bh = pid % slabs, pid // slabs
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    if IS_VARLEN:
        bos = gl.load(cu_seqlens + batch).to(gl.int64)
        T = (gl.load(cu_seqlens + batch + 1).to(gl.int64) - bos).to(gl.int32)
        first = gl.load(offsets + batch).to(gl.int64) * HV + hv * gl.cdiv(T, 32)
    else:
        bos = batch * T
        first = bh * gl.cdiv(T, 32)
    if state_indices is not None:
        if T == 0:
            return
        bh = gl.load(state_indices + batch).to(gl.int64) * HV + hv
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[nw, 1], instr_shape=[16, 16])
    a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    store_layout: gl.constexpr = gl.BlockedLayout([2, 1], [8, 4], [nw, 1], [0, 1])
    sq_all = gl.allocate_shared_memory(q.dtype.element_ty, [2, 32, 128], Q_LAYOUT)
    sk_all = gl.allocate_shared_memory(k.dtype.element_ty, [2, 32, 128], Q_LAYOUT)
    sr_all = gl.allocate_shared_memory(r.dtype.element_ty, [2, 128, 32], R_LAYOUT)
    sm_all = gl.allocate_shared_memory(m.dtype.element_ty, [2, 32, 32], M_LAYOUT)
    sv_all = gl.allocate_shared_memory(v.dtype.element_ty, [2, 32, BV], V_LAYOUT)
    vv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, mma))
    kk = gl.arange(0, 128, layout=gl.SliceLayout(0, mma))
    ii = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    svv = slab * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, store_layout))
    sii = gl.arange(0, 32, layout=gl.SliceLayout(0, store_layout))
    nt = gl.cdiv(T, 32)
    if STATE_V_FIRST:
        state_offset = bh * 128 * 128 + vv[:, None] * 128 + kk[None, :]
    else:
        state_offset = bh * 128 * 128 + kk[None, :] * 128 + vv[:, None]
    state = gl.full((BV, 128), 0., gl.float32, layout=mma)
    if USE_H0:
        state = gl.load(h0 + state_offset,
                        mask=vv[:, None] < 128, other=0).to(gl.float32)
    if IS_VARLEN:
        if T == 0:
            if STORE_HT:
                gl.store(ht + state_offset, state, mask=vv[:, None] < 128)
            return
    q += bos * H * 128
    k += bos * H * 128
    v += bos * HV * 128
    r += first * 128 * 32
    m += first * 32 * 32
    _prefetch(sq_all, sk_all, sv_all, sr_all, sm_all, q, k, v, r, m, 0, hk, hv, slab, nt, T, H, HV, BV)
    for ci in range(nt):
        if ci + 1 < nt:
            _prefetch(sq_all, sk_all, sv_all, sr_all, sm_all, q, k, v, r, m, ci + 1, hk, hv, slab, nt, T, H, HV, BV)
            async_copy.wait_group(1)
        else:
            async_copy.wait_group(0)
        gl.barrier()
        sq = sq_all.index(ci % 2)
        sk = sk_all.index(ci % 2)
        sv = sv_all.index(ci % 2)
        sr = sr_all.index(ci % 2)
        sm = sm_all.index(ci % 2)
        ha = gl.convert_layout(state.to(q.dtype.element_ty), a_layout, assert_trivial=True)
        kb = sk.permute((1, 0)).load(b_layout)
        val = gl.convert_layout(sv.permute((1, 0)).load(a_layout), mma, assert_trivial=True)
        tt = ci.to(gl.int64) * 32 + ii
        gate = gl.load(gp + (bos + tt) * HV + hv, mask=tt < T, other=0)
        prediction = mma_v2(ha, kb, gl.zeros((BV, 32), gl.float32, layout=mma))
        decay = gl.exp2(gl.load(gp + (bos + gl.minimum(ci * 32 + 32, T) - 1) * HV + hv))
        residual = (val - prediction * gl.exp2(gate)[None, :]).to(val.dtype)
        residual = gl.where(tt[None, :] < T, residual, 0.)
        ea = gl.convert_layout(residual, a_layout, assert_trivial=True)
        qb = sq.permute((1, 0)).load(b_layout)
        projection = mma_v2(ha, qb, gl.zeros((BV, 32), gl.float32, layout=mma))
        mb = sm.permute((1, 0)).load(b_layout)
        result = mma_v2(ea, mb, projection * (gl.exp2(gate) * scale)[None, :])
        rb = sr.permute((1, 0)).load(b_layout)
        state = mma_v2(ea, rb, state * decay)
        stored = gl.convert_layout(result.to(output.dtype.element_ty), store_layout)
        stt = ci.to(gl.int64) * 32 + sii
        gl.store(output + ((bos + stt[None, :]) * HV + hv) * 128 + svv[:, None], stored,
                 mask=(stt[None, :] < T) & (svv[:, None] < 128))
        gl.barrier()
    if STORE_HT:
        if USE_H0 and not STATE_V_FIRST:
            # Store in the output layout to avoid keeping the initial state addresses live across the scan.
            skk = gl.arange(0, 128, layout=gl.SliceLayout(0, store_layout)).to(gl.int64)
            final = gl.convert_layout(state, store_layout)
            final_offset = bh * 128 * 128 + skk[None, :] * 128 + svv[:, None]
            gl.store(ht + final_offset, final, mask=svv[:, None] < 128)
        else:
            gl.store(ht + state_offset, state, mask=vv[:, None] < 128)
