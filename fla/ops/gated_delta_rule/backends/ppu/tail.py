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
    'S_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [128, 128], 16, 2),
})
@gluon.jit(do_not_specialize=['T'])
def _tail_bwd_kernel(q, k, v, g, h, do, dh, dq, dk, dw, dv, dg, scale, T,
                     H: gl.constexpr, HV: gl.constexpr, X_LAYOUT: gl.constexpr, S_LAYOUT: gl.constexpr):
    ci = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    nt = gl.cdiv(T, 32)
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[2, nw // 2], instr_shape=[16, 16])
    aa: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    bb: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    stored: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, nw], [1, 0])
    sh = gl.allocate_shared_memory(h.dtype.element_ty, [128, 128], S_LAYOUT)
    sdh = gl.allocate_shared_memory(dh.dtype.element_ty, [128, 128], S_LAYOUT)
    sv = gl.allocate_shared_memory(v.dtype.element_ty, [32, 128], X_LAYOUT)
    so = gl.allocate_shared_memory(do.dtype.element_ty, [32, 128], X_LAYOUT)
    sdv = gl.allocate_shared_memory(dv.dtype.element_ty, [32, 128], X_LAYOUT)
    state_base = ((batch * nt + ci) * HV + hv) * 128 * 128
    value_base = batch * T * HV * 128
    aiu.aiu_load(sh, h + state_base, [0, 0], [128, 128])
    aiu.aiu_load(sdh, dh + state_base, [0, 0], [128, 128])
    aiu.aiu_load(sv, v + value_base, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(so, do + value_base, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(sdv, dv + value_base, [ci * 32, hv * 128], [T, HV * 128])
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()
    state_dot = gl.sum(gl.sum(sh.load(mma) * sdh.load(mma), 1), 0)
    ds = mma_v2(so.load(aa), sv.permute((1, 0)).load(bb), gl.zeros((32, 32), gl.float32, layout=mma))
    dkb = mma_v2(sv.load(aa), sdh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    dqb = mma_v2(so.load(aa), sh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    dwb = mma_v2(sdv.load(aa), sh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    sr = gl.arange(0, 32, layout=gl.SliceLayout(1, stored)) + ci * 32
    sc = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    output_offsets = ((batch * T + sr[:, None]) * HV + hv) * 128 + sc[None, :]
    gl.store(dw + output_offsets, gl.convert_layout(-dwb.to(dw.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.barrier()
    sq = gl.allocate_shared_memory(q.dtype.element_ty, [32, 128], X_LAYOUT)
    sk = gl.allocate_shared_memory(k.dtype.element_ty, [32, 128], X_LAYOUT)
    aiu.aiu_load(sq, q + batch * T * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk, k + batch * T * H * 128, [ci * 32, hk * 128], [T, H * 128])
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()
    ir = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    ic = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    tr, tc = ci * 32 + ir, ci * 32 + ic
    gr = gl.load(g + (batch * T + tr) * HV + hv, mask=tr < T, other=0)
    gc = gl.load(g + (batch * T + tc) * HV + hv, mask=tc < T, other=0)
    last = gl.load(g + (batch * T + gl.minimum(ci * 32 + 32, T) - 1) * HV + hv)
    dqb = dqb * gl.exp2(gr)[:, None] * scale
    dkb *= gl.where(tr < T, gl.exp2(last - gr), 0.)[:, None]
    q_c = sq.load(mma)
    k_c = sk.load(mma)
    single = T - ci * 32 == 1
    if single:
        dg_single = gl.sum(dqb * q_c, 1) + state_dot * gl.exp2(last)
    else:
        dg_single = gl.zeros((32,), gl.float32, layout=gl.SliceLayout(1, mma))
    dg_last = state_dot * gl.exp2(last) + gl.sum(gl.sum(dkb * k_c, 1), 0)
    causal = (ir[:, None] >= ic[None, :]) & (tr[:, None] < T) & (tc[None, :] < T)
    ds = (gl.where(causal, ds * gl.exp2(gl.where(causal, gr[:, None] - gc[None, :], 0.)), 0.) * scale).to(k.dtype.element_ty)
    dqb = mma_v2(gl.convert_layout(ds, aa), sk.load(bb), dqb)
    dkb = mma_v2(gl.convert_layout(ds.permute((1, 0)), aa), sq.load(bb), dkb)
    dg_b = gl.sum(dqb * q_c, 1) - gl.sum(dkb * k_c, 1)
    dg_b = gl.where(tr < gl.minimum(ci * 32 + 32, T) - 1, dg_b, dg_b + dg_last)
    if single:
        dg_b = dg_single
    gl.store(dq + output_offsets, gl.convert_layout(dqb.to(dq.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(dk + output_offsets, gl.convert_layout(dkb.to(dk.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(dg + (batch * T + tr) * HV + hv, dg_b, mask=tr < T)
