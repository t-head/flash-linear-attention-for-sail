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


@triton.heuristics({
    'X_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [32, 128], 16, 2),
    'A_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [32, 32], 16, 2),
})
@gluon.jit(do_not_specialize=['T'])
def _wy_bwd_kernel(k, v, beta, g, A, dw, du, dk, dv, db, dg, T,
                   H: gl.constexpr, HV: gl.constexpr, X_LAYOUT: gl.constexpr, A_LAYOUT: gl.constexpr):
    ci = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[2, nw // 2], instr_shape=[16, 16])
    a16: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b16: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    stored: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [2, nw // 2], [1, 0])
    sk = gl.allocate_shared_memory(k.dtype.element_ty, [32, 128], X_LAYOUT)
    sv = gl.allocate_shared_memory(v.dtype.element_ty, [32, 128], X_LAYOUT)
    sw = gl.allocate_shared_memory(dw.dtype.element_ty, [32, 128], X_LAYOUT)
    su = gl.allocate_shared_memory(du.dtype.element_ty, [32, 128], X_LAYOUT)
    sa = gl.allocate_shared_memory(A.dtype.element_ty, [32, 32], A_LAYOUT)
    aiu.aiu_load(sk, k + batch * T * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sv, v + batch * T * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(sw, dw + batch * T * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(su, du + batch * T * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(sa, A + batch * T * HV * 32, [ci * 32, hv * 32], [T, HV * 32])
    async_copy.commit_group()
    rr = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    tt = ci * 32 + rr
    valid = tt < T
    beta_b = gl.load(beta + (batch * T + tt) * HV + hv, mask=valid, other=0)
    gate_b = gl.load(g + (batch * T + tt) * HV + hv, mask=valid, other=0)
    decay_b = gl.exp2(gate_b)
    ic = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    tc = ci * 32 + ic
    lower = (rr[:, None] > ic[None, :]) & valid[:, None] & (tc[None, :] < T)
    gc = gl.load(g + (batch * T + tc) * HV + hv, mask=tc < T, other=0)
    pair_decay = gl.exp2(gl.where(lower, gate_b[:, None] - gc[None, :], 0.))
    async_copy.wait_group(0)
    gl.barrier()
    at_a = sa.permute((1, 0)).load(a16)
    k_b = sk.load(mma)
    kbg = k_b * (beta_b * decay_b)[:, None]
    kbg_t = gl.convert_layout(kbg.to(k.dtype.element_ty).permute((1, 0)), b16)
    dA0 = mma_v2(sw.load(a16), kbg_t, gl.zeros((32, 32), gl.float32, layout=mma))
    dkbg = mma_v2(at_a, sw.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    db_b = gl.sum(dkbg * k_b * decay_b[:, None], 1)
    dg_b = gl.sum(dkbg * kbg, 1)
    # preserve BF16 rounding before combining the two key-gradient contributions.
    dk_saved = (dkbg * (decay_b * beta_b)[:, None]).to(dk.dtype.element_ty)
    v_b = sv.load(mma)
    vb_t = gl.convert_layout((v_b * beta_b[:, None]).to(v.dtype.element_ty).permute((1, 0)), b16)
    dA0 = mma_v2(su.load(a16), vb_t, dA0)
    dvb = mma_v2(at_a, su.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    db_b += gl.sum(dvb * v_b, 1)
    sr = gl.arange(0, 32, layout=gl.SliceLayout(1, stored)) + ci * 32
    sc = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    out_offsets = ((batch * T + sr[:, None]) * HV + hv) * 128 + sc[None, :]
    stored_dv = gl.convert_layout((dvb * beta_b[:, None]).to(dv.dtype.element_ty), stored)
    gl.store(dv + out_offsets, stored_dv, mask=sr[:, None] < T)
    dA0 = gl.where(lower, dA0, 0.)
    ka = sk.load(a16)
    gram = mma_v2(ka, sk.permute((1, 0)).load(b16), gl.zeros((32, 32), gl.float32, layout=mma))
    dA1 = mma_v2(gl.convert_layout(dA0.to(A.dtype.element_ty), a16),
                 sa.permute((1, 0)).load(b16), gl.zeros((32, 32), gl.float32, layout=mma))
    dA2 = mma_v2(at_a, gl.convert_layout(dA1.to(A.dtype.element_ty), b16),
                 gl.zeros((32, 32), gl.float32, layout=mma))
    dA = gl.where(lower, -dA2 * pair_decay, 0.).to(k.dtype.element_ty)
    dkb = mma_v2(gl.convert_layout(dA, a16), sk.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    kb = gl.convert_layout((k_b * beta_b[:, None]).to(k.dtype.element_ty), b16)
    adjoint = mma_v2(gl.convert_layout(dA.permute((1, 0)), a16), kb,
                     gl.zeros((32, 128), gl.float32, layout=mma))
    db_b += gl.sum(dkb * k_b, 1)
    dk_b = dkb * beta_b[:, None] + adjoint + dk_saved.to(gl.float32)
    gl.store(dk + out_offsets, gl.convert_layout(dk_b.to(dk.dtype.element_ty), stored), mask=sr[:, None] < T)
    # use the same products for row and column sums so constant gate shifts cancel.
    adA = dA.to(gl.float32) * (gram * beta_b[:, None])
    dg_row = gl.sum(adA, 1)
    dg_col = gl.sum(adA, 0)
    dg_b += dg_row - gl.convert_layout(dg_col, gl.SliceLayout(1, mma))
    gate_offsets = (batch * T + tt) * HV + hv
    gl.store(db + gate_offsets, db_b, mask=valid)
    gl.store(dg + gate_offsets, dg_b, mask=valid)


@triton.heuristics({
    'X_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [32, 128], 16, 2),
    'A_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [32, 32], 16, 2),
})
@gluon.jit(do_not_specialize=['T'])
def _prepare_wy_kernel(q, k, v, g, beta, A, do, w, u, dv, scale, T,
                       H: gl.constexpr, HV: gl.constexpr, X_LAYOUT: gl.constexpr, A_LAYOUT: gl.constexpr):
    # rebuild the BF16 forward products before computing local dV
    pid = gl.program_id(0).to(gl.int64)
    ci, hv = pid // HV, pid % HV
    batch = gl.program_id(1).to(gl.int64)
    hk = hv // (HV // H)
    bos = batch * T
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[2, nw // 2], instr_shape=[16, 16])
    a16: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b16: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    stored: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, nw], [1, 0])
    sq = gl.allocate_shared_memory(q.dtype.element_ty, [32, 128], X_LAYOUT)
    sk = gl.allocate_shared_memory(k.dtype.element_ty, [32, 128], X_LAYOUT)
    sv = gl.allocate_shared_memory(v.dtype.element_ty, [32, 128], X_LAYOUT)
    so = gl.allocate_shared_memory(do.dtype.element_ty, [32, 128], X_LAYOUT)
    sa = gl.allocate_shared_memory(A.dtype.element_ty, [32, 32], A_LAYOUT)
    aiu.aiu_load(sq, q + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk, k + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sv, v + bos * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(so, do + bos * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(sa, A + bos * HV * 32, [ci * 32, hv * 32], [T, HV * 32])
    async_copy.commit_group()
    rr = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    tt = ci * 32 + rr
    b = gl.load(beta + (bos + tt) * HV + hv, mask=tt < T, other=0)
    gr = gl.load(g + (bos + tt) * HV + hv, mask=tt < T, other=0)
    tc = ci * 32 + gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    gc = gl.load(g + (bos + tc) * HV + hv, mask=tc < T, other=0)
    causal = (tt[:, None] <= tc[None, :]) & (tc[None, :] < T)
    decay = gl.exp2(gl.where(causal, gc[None, :] - gr[:, None], 0.))
    async_copy.wait_group(0)
    gl.barrier()
    a = sa.load(a16)
    score = mma_v2(sk.load(a16), sq.permute((1, 0)).load(b16), gl.zeros((32, 32), gl.float32, layout=mma))
    weighted_v = (sv.load(mma) * b[:, None]).to(v.dtype.element_ty)
    weighted_k = (sk.load(mma) * b[:, None] * gl.exp2(gr)[:, None]).to(k.dtype.element_ty)
    sr = gl.arange(0, 32, layout=gl.SliceLayout(1, stored)) + ci * 32
    sc = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    off = ((bos + sr[:, None]) * HV + hv) * 128 + sc[None, :]
    ub = mma_v2(a, gl.convert_layout(weighted_v, b16), gl.zeros((32, 128), gl.float32, layout=mma))
    wb = mma_v2(a, gl.convert_layout(weighted_k, b16), gl.zeros((32, 128), gl.float32, layout=mma))
    local = gl.where(causal, (score * scale) * decay, 0.).to(do.dtype.element_ty)
    dvb = mma_v2(gl.convert_layout(local, a16), so.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    gl.store(u + off, gl.convert_layout(ub.to(u.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(w + off, gl.convert_layout(wb.to(w.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(dv + off, gl.convert_layout(dvb.to(dv.dtype.element_ty), stored), mask=sr[:, None] < T)
