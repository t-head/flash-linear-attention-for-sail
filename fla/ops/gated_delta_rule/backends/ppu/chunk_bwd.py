# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.ppu import PPUAIUSharedLayout, PPUMMADistributedLayout
from triton.experimental.gluon.language.ppu.ppu0015 import aiu, async_copy, mma_v2


@triton.heuristics({
    'X_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [32, 128], 16, 2),
    'S_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [128, 128], 16, 2),
})
@gluon.jit(do_not_specialize=['T'])
def _chunk_bwd_kernel(q, k, v, g, h, do, dh, dq, dk, dw, dv, dg, scale, T,
                      H: gl.constexpr, HV: gl.constexpr, X_LAYOUT: gl.constexpr, S_LAYOUT: gl.constexpr,
                      SINGLE_TAIL: gl.constexpr):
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
    sq = gl.allocate_shared_memory(q.dtype.element_ty, [32, 128], X_LAYOUT)
    sk = gl.allocate_shared_memory(k.dtype.element_ty, [32, 128], X_LAYOUT)
    aiu.aiu_load(sq, q + batch * T * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk, k + batch * T * H * 128, [ci * 32, hk * 128], [T, H * 128])
    async_copy.commit_group()
    ir = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
    ic = gl.arange(0, 32, layout=gl.SliceLayout(0, mma))
    tr, tc = ci * 32 + ir, ci * 32 + ic
    gr = gl.load(g + (batch * T + tr) * HV + hv, mask=tr < T, other=0)
    gc = gl.load(g + (batch * T + tc) * HV + hv, mask=tc < T, other=0)
    last = gl.load(g + (batch * T + gl.minimum(ci * 32 + 32, T) - 1) * HV + hv)
    q_decay = gl.exp2(gr)
    k_decay = gl.where(tr < T, gl.exp2(last - gr), 0.)
    # defer the Q/K wait until the state and value products are issued
    async_copy.wait_group(1)
    gl.barrier()
    # the reduction tree must be consistent across all chunks of a one-token-tail sequence
    if SINGLE_TAIL:
        state_dot = gl.sum(gl.sum(sh.load(mma) * sdh.load(mma), 1), 0)
    else:
        lh: gl.constexpr = gl.BlockedLayout([8, 1], [16, 2], [1, nw], [0, 1])
        state_dot = gl.sum(sh.permute((1, 0)).load(lh) * sdh.permute((1, 0)).load(lh))
    dwb = mma_v2(sdv.load(aa), sh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    sr = gl.arange(0, 32, layout=gl.SliceLayout(1, stored)) + ci * 32
    sc = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    output_offsets = ((batch * T + sr[:, None]) * HV + hv) * 128 + sc[None, :]
    gl.store(dw + output_offsets, gl.convert_layout(-dwb.to(dw.dtype.element_ty), stored), mask=sr[:, None] < T)
    ds = mma_v2(so.load(aa), sv.permute((1, 0)).load(bb), gl.zeros((32, 32), gl.float32, layout=mma))
    causal = (ir[:, None] >= ic[None, :]) & (tr[:, None] < T) & (tc[None, :] < T)
    ds = (gl.where(causal, ds * gl.exp2(gl.where(causal, gr[:, None] - gc[None, :], 0.)), 0.) * scale).to(k.dtype.element_ty)
    dkb = mma_v2(sv.load(aa), sdh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    dqb = mma_v2(so.load(aa), sh.permute((1, 0)).load(bb), gl.zeros((32, 128), gl.float32, layout=mma))
    dqb = dqb * q_decay[:, None] * scale
    dkb *= k_decay[:, None]
    async_copy.wait_group(0)
    gl.barrier()
    q_c = sq.load(mma)
    k_c = sk.load(mma)
    # the final token has no pairwise gate term when it is alone in a chunk
    single = SINGLE_TAIL and T - ci * 32 == 1
    if single:
        dg_single = gl.sum(dqb * q_c, 1) + state_dot * gl.exp2(last)
    else:
        dg_single = gl.zeros((32,), gl.float32, layout=gl.SliceLayout(1, mma))
    if SINGLE_TAIL:
        key_dot = gl.sum(gl.sum(dkb * k_c, 1), 0)
    else:
        key_dot = gl.sum(dkb * k_c)
    dg_last = state_dot * gl.exp2(last) + key_dot
    dqb = mma_v2(gl.convert_layout(ds, aa), sk.load(bb), dqb)
    dkb = mma_v2(gl.convert_layout(ds.permute((1, 0)), aa), sq.load(bb), dkb)
    dg_b = gl.sum(dqb * q_c, 1) - gl.sum(dkb * k_c, 1)
    dg_b = gl.where(tr < gl.minimum(ci * 32 + 32, T) - 1, dg_b, dg_b + dg_last)
    if single:
        dg_b = dg_single
    gl.store(dq + output_offsets, gl.convert_layout(dqb.to(dq.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(dk + output_offsets, gl.convert_layout(dkb.to(dk.dtype.element_ty), stored), mask=sr[:, None] < T)
    gl.store(dg + (batch * T + tr) * HV + hv, dg_b, mask=tr < T)


@triton.jit
def _sum_group(d, p, mask, G: tl.constexpr):
    grad = tl.load(d + p, mask, 0).to(tl.float32)
    for i in tl.static_range(1, G):
        grad += tl.load(d + p + i * 128, mask, 0).to(tl.float32)
    return grad.to(d.dtype.element_ty).to(tl.float32)


@triton.jit
def _grouped_norm_bwd_kernel(y, rstd, d0, d1, dx, rows, G: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.arange(0, 128)
    p = row[:, None] * (G * 128) + col[None, :]
    # round each group sum and the key-gradient addition before normalization.
    grad = _sum_group(d0, p, row[:, None] < rows, G)
    if d1 is not None:
        other = _sum_group(d1, p, row[:, None] < rows, G)
        grad = (grad + other).to(d0.dtype.element_ty).to(tl.float32)
    off = row[:, None] * 128 + col[None, :]
    normalized = tl.load(y + off, row[:, None] < rows, 0).to(tl.float32)
    inv = tl.load(rstd + row, row < rows, 0)
    result = grad * inv[:, None] - tl.sum(grad * normalized, 1)[:, None] * normalized * inv[:, None]
    tl.store(dx + off, result.to(dx.dtype.element_ty), row[:, None] < rows)
