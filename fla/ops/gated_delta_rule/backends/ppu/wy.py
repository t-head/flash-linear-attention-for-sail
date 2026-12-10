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


@gdn_autotune(
    configs=[triton.Config({}, num_warps=nw, num_stages=2) for nw in (4, 8)],
    key=['H', 'HV'],
)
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
    stored: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, nw], [1, 0])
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
    async_copy.wait_group(0)
    gl.barrier()
    rr = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    tt = ci * 32 + rr
    valid = tt < T
    beta_b = gl.load(beta + (batch * T + tt) * HV + hv, mask=valid, other=0)
    gate_b = gl.load(g + (batch * T + tt) * HV + hv, mask=valid, other=0)
    decay_b = gl.exp2(gate_b)
    at_a = sa.permute((1, 0)).load(a16)
    k_b = sk.load(mma)
    kbg = k_b * (beta_b * decay_b)[:, None]
    kbg_t = gl.convert_layout(kbg.to(k.dtype.element_ty).permute((1, 0)), b16)
    dA0 = mma_v2(sw.load(a16), kbg_t, gl.zeros((32, 32), gl.float32, layout=mma))
    dkbg = mma_v2(at_a, sw.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    db_b = gl.sum(dkbg * k_b * decay_b[:, None], 1)
    dg_b = gl.sum(dkbg * kbg, 1)
    # preserve the BF16 rounding before combining key-gradient contributions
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
    ir = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    ic = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    tr, tc = ci * 32 + ir, ci * 32 + ic
    lower = (ir[:, None] > ic[None, :]) & (tr[:, None] < T) & (tc[None, :] < T)
    dA0 = gl.where(lower, dA0, 0.)
    dA1 = mma_v2(gl.convert_layout(dA0.to(A.dtype.element_ty), a16),
                 sa.permute((1, 0)).load(b16), gl.zeros((32, 32), gl.float32, layout=mma))
    dA2 = mma_v2(at_a, gl.convert_layout(dA1.to(A.dtype.element_ty), b16),
                 gl.zeros((32, 32), gl.float32, layout=mma))
    gr = gl.load(g + (batch * T + tr) * HV + hv, mask=tr < T, other=0)
    gc = gl.load(g + (batch * T + tc) * HV + hv, mask=tc < T, other=0)
    dA = gl.where(lower, -dA2 * gl.exp2(gl.where(lower, gr[:, None] - gc[None, :], 0.)), 0.).to(k.dtype.element_ty)
    ka = sk.load(a16)
    gram = mma_v2(ka, sk.permute((1, 0)).load(b16), gl.zeros((32, 32), gl.float32, layout=mma))
    dkb = mma_v2(gl.convert_layout(dA, a16), sk.load(b16), gl.zeros((32, 128), gl.float32, layout=mma))
    db_b += gl.sum(dkb * k_b, 1)
    kb = gl.convert_layout((k_b * beta_b[:, None]).to(k.dtype.element_ty), b16)
    adjoint = mma_v2(gl.convert_layout(dA.permute((1, 0)), a16), kb,
                     gl.zeros((32, 128), gl.float32, layout=mma))
    dk_b = dkb * beta_b[:, None] + adjoint + dk_saved.to(gl.float32)
    gl.store(dk + out_offsets, gl.convert_layout(dk_b.to(dk.dtype.element_ty), stored), mask=sr[:, None] < T)
    br = gl.load(beta + (batch * T + tr) * HV + hv, mask=tr < T, other=0)
    adA = dA.to(gl.float32) * (gram * br[:, None])
    dg_row = gl.sum(adA, 1)
    dg_col = gl.sum(adA, 0)
    dg_b += dg_row - gl.convert_layout(dg_col, gl.SliceLayout(1, mma))
    gate_offsets = (batch * T + tt) * HV + hv
    gl.store(db + gate_offsets, db_b, mask=valid)
    gl.store(dg + gate_offsets, dg_b, mask=valid)
