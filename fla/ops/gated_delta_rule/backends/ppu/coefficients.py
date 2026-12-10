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
def _inverse16(lower, layout: gl.constexpr):
    ir = gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    ic = gl.arange(0, 16, layout=gl.SliceLayout(0, layout))
    inverse = -lower
    for row in gl.static_range(2, 16):
        values = gl.sum(gl.where((ir == row)[:, None], -lower, 0.), 0)
        values = gl.where(ic < row, values, 0.)
        rows = gl.convert_layout(values, gl.SliceLayout(1, layout))
        values += gl.sum(rows[:, None] * inverse, 0)
        inverse = gl.where((ir == row)[:, None], values[None, :], inverse)
    return inverse + (ir[:, None] == ic[None, :]).to(gl.float32)


@gluon.jit
def _fp32_mm(a, b, acc, aa: gl.constexpr, bb: gl.constexpr):
    return mma_v2(gl.convert_layout(a, aa), gl.convert_layout(b, bb), acc, input_precision='ieee')


@gdn_autotune(
    configs=[triton.Config({}, num_warps=nw, num_stages=2) for nw in (1, 2)],
    key=['H', 'HV', 'SAVE_A'],
)
@triton.heuristics({'X_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [16, 128], 16, 2)})
@gluon.jit(do_not_specialize=['T'])
def _coefficients_kernel(q, k, beta, gp, r, m, a, scale, T, cu_seqlens, indices, H: gl.constexpr, HV: gl.constexpr,
                         SAVE_A: gl.constexpr, X_LAYOUT: gl.constexpr):
    ci = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    if indices is not None:
        batch = gl.load(indices + ci * 2).to(gl.int64)
        if batch < 0:
            return
        local = gl.load(indices + ci * 2 + 1).to(gl.int64)
        bos = gl.load(cu_seqlens + batch).to(gl.int64)
        T = gl.load(cu_seqlens + batch + 1).to(gl.int64) - bos
        # Each sequence owns a contiguous [HV, chunks, ...] coefficient region.
        chunk = (ci - local) * HV + hv * gl.cdiv(T, 32) + local
        ci = local
    else:
        bos = batch * T
        chunk = bh * gl.cdiv(T, 32) + ci
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[nw, 1], instr_shape=[16, 16])
    a16: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b16: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    a32: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=1)
    b32: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=1)
    iv: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [nw, 1], [1, 0])
    sk0 = gl.allocate_shared_memory(k.dtype.element_ty, [16, 128], X_LAYOUT)
    sk1 = gl.allocate_shared_memory(k.dtype.element_ty, [16, 128], X_LAYOUT)
    sq0 = gl.allocate_shared_memory(q.dtype.element_ty, [16, 128], X_LAYOUT)
    sq1 = sq0
    aiu.aiu_load(sk0, k + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk1, k + bos * H * 128, [ci * 32 + 16, hk * 128], [T, H * 128])
    aiu.aiu_load(sq0, q + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()
    ir = gl.arange(0, 16, layout=gl.SliceLayout(1, iv))
    ic = gl.arange(0, 16, layout=gl.SliceLayout(0, iv))
    b0i = gl.load(beta + (bos + ci * 32 + ir) * HV + hv, mask=ci * 32 + ir < T, other=0)
    b1i = gl.load(beta + (bos + ci * 32 + 16 + ir) * HV + hv, mask=ci * 32 + 16 + ir < T, other=0)
    c0 = gl.zeros((16, 16), gl.float32, layout=mma)
    gram00 = mma_v2(sk0.load(a16), sk0.permute((1, 0)).load(b16), c0)
    gram11 = mma_v2(sk1.load(a16), sk1.permute((1, 0)).load(b16), c0)
    gram10 = mma_v2(sk1.load(a16), sk0.permute((1, 0)).load(b16), c0)
    lower00 = gl.where(ir[:, None] > ic[None, :], gl.convert_layout(gram00, iv) * b0i[:, None], 0.)
    lower11 = gl.where(ir[:, None] > ic[None, :], gl.convert_layout(gram11, iv) * b1i[:, None], 0.)
    lower10 = gl.convert_layout(gram10, iv) * b1i[:, None]
    a00 = _inverse16(lower00, iv)
    a11 = _inverse16(lower11, iv)
    intermediate = _fp32_mm(a11, lower10, c0, a32, b32)
    a10 = -_fp32_mm(intermediate, a00, c0, a32, b32)
    gl.barrier()
    kt0 = sk0.permute((1, 0)).load(a16).to(gl.float32)
    kt1 = sk1.permute((1, 0)).load(a16).to(gl.float32)
    r0 = _fp32_mm(kt0, a00, gl.zeros((128, 16), gl.float32, layout=mma), a32, b32)
    r0 = _fp32_mm(kt1, a10, r0, a32, b32)
    kk = gl.arange(0, 128, layout=gl.SliceLayout(1, mma))
    jj = gl.arange(0, 16, layout=gl.SliceLayout(0, mma))
    t0c, t1c = ci * 32 + jj, ci * 32 + 16 + jj
    b0c = gl.load(beta + (bos + t0c) * HV + hv, mask=t0c < T, other=0)
    b1c = gl.load(beta + (bos + t1c) * HV + hv, mask=t1c < T, other=0)
    g0c = gl.load(gp + (bos + t0c) * HV + hv, mask=t0c < T, other=0)
    g1c = gl.load(gp + (bos + t1c) * HV + hv, mask=t1c < T, other=0)
    last = gl.load(gp + (bos + gl.minimum(ci * 32 + 32, T) - 1) * HV + hv)
    r0 *= (b0c * gl.where(t0c < T, gl.exp2(last - g0c), 0.))[None, :]
    rp = r + chunk * 128 * 32 + kk[:, None] * 32 + jj[None, :]
    gl.store(rp, r0)
    r1 = _fp32_mm(kt1, a11, gl.zeros((128, 16), gl.float32, layout=mma), a32, b32)
    r1 *= (b1c * gl.where(t1c < T, gl.exp2(last - g1c), 0.))[None, :]
    gl.store(rp + 16, r1)
    ii = gl.arange(0, 16, layout=gl.SliceLayout(1, mma))
    t0r, t1r = ci * 32 + ii, ci * 32 + 16 + ii
    valid00 = (ii[:, None] >= jj[None, :]) & (t0r[:, None] < T) & (t0c[None, :] < T)
    valid10 = (t1r[:, None] < T) & (t0c[None, :] < T)
    valid11 = (ii[:, None] >= jj[None, :]) & (t1r[:, None] < T) & (t1c[None, :] < T)
    p00 = gl.where(valid00, mma_v2(sq0.load(a16), sk0.permute((1, 0)).load(b16), c0), 0.)
    gl.barrier()
    aiu.aiu_load(sq1, q + bos * H * 128, [ci * 32 + 16, hk * 128], [T, H * 128])
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()
    p10 = gl.where(valid10, mma_v2(sq1.load(a16), sk0.permute((1, 0)).load(b16), c0), 0.)
    p11 = gl.where(valid11, mma_v2(sq1.load(a16), sk1.permute((1, 0)).load(b16), c0), 0.)
    m00 = _fp32_mm(p00, a00, c0, a32, b32)
    m10 = _fp32_mm(p10, a00, c0, a32, b32)
    m10 = _fp32_mm(p11, a10, m10, a32, b32)
    m11 = _fp32_mm(p11, a11, c0, a32, b32)
    g0r = gl.load(gp + (bos + t0r) * HV + hv, mask=t0r < T, other=0)
    g1r = gl.load(gp + (bos + t1r) * HV + hv, mask=t1r < T, other=0)
    d00 = gl.where(valid00, gl.exp2(gl.where(valid00, g0r[:, None] - g0c[None, :], 0.)), 0.)
    d10 = gl.where(valid10, gl.exp2(gl.where(valid10, g1r[:, None] - g0c[None, :], 0.)), 0.)
    d11 = gl.where(valid11, gl.exp2(gl.where(valid11, g1r[:, None] - g1c[None, :], 0.)), 0.)
    mp = m + chunk * 32 * 32 + ii[:, None] * 32 + jj[None, :]
    gl.store(mp, m00 * d00 * (b0c * scale)[None, :])
    gl.store(mp + 16, 0.)
    gl.store(mp + 16 * 32, m10 * d10 * (b0c * scale)[None, :])
    gl.store(mp + 16 * 32 + 16, m11 * d11 * (b1c * scale)[None, :])
    if SAVE_A:
        ap0 = a + ((bos + t0r[:, None]) * HV + hv) * 32 + jj[None, :]
        ap1 = a + ((bos + t1r[:, None]) * HV + hv) * 32 + jj[None, :]
        gl.store(ap0, gl.convert_layout(a00, mma) * d00, mask=t0r[:, None] < T)
        gl.store(ap0 + 16, 0., mask=t0r[:, None] < T)
        gl.store(ap1, a10 * d10, mask=t1r[:, None] < T)
        gl.store(ap1 + 16, gl.convert_layout(a11, mma) * d11, mask=t1r[:, None] < T)
