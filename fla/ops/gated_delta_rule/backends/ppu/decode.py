# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Value-major indexed decode for local TP head shards."""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.ppu.ppu0015 import async_copy

from fla.ops.gated_delta_rule.backends.ppu.tuning import gdn_autotune


@gluon.jit
def _row_sum(x, BV: gl.constexpr, layout: gl.constexpr):
    # Each lane owns four groups of four keys spaced 32 keys apart.
    # Match the reference reduction order with XOR 16 and 8 locally, then XOR 4, 2 and 1 across lanes.
    partial = gl.sum(gl.reshape(x, (BV, 4, 8, 4)), 3)
    partial = gl.sum(gl.sum(gl.reshape(partial, (BV, 2, 2, 8)), 1), 1)
    return gl.convert_layout(gl.sum(partial, 1), gl.SliceLayout(1, layout), assert_trivial=True)


@gluon.jit
def _read_normalized(ptr, layout: gl.constexpr):
    cols = gl.arange(0, 128, layout=gl.BlockedLayout([4], [32], [1], [0]))
    x = gl.load(ptr + cols).to(gl.float32)
    return gl.convert_layout(x / gl.sqrt(gl.sum(x * x, 0) + 1e-6), gl.SliceLayout(0, layout))


@gluon.jit
def _interleave(token, head, capacity, groups: gl.constexpr, HV: gl.constexpr):
    # Transpose the group and head indices so idle tokens are spread across the grid.
    return token // groups + (head % groups) * (capacity // groups), head // groups + (token % groups) * (HV // groups)


@gluon.jit
def _update(h, k, v, decay, weight, BV: gl.constexpr, layout: gl.constexpr):
    h = h * decay
    delta = weight * (v - _row_sum(h * k[None, :], BV, layout))
    return h + delta[:, None] * k[None, :]


@gluon.jit
def _read_step(v, decay, weight, token, hv, rows, SV: gl.constexpr, HV: gl.constexpr):
    b_v = gl.load(v + token * SV + hv * 128 + rows).to(gl.float32)
    b_g = gl.load(decay + token * HV + hv)
    b_beta = gl.load(weight + token * HV + hv)
    return b_v, b_g, b_beta


@gluon.jit
def decode_kernel(
    q, k, v, decay, weight, state, slots, cu, output, scale, N, H: gl.constexpr, HV: gl.constexpr,
    SQ: gl.constexpr, SK: gl.constexpr, SV: gl.constexpr, BV: gl.constexpr,
    SINGLE_TOKEN: gl.constexpr, STAGE: gl.constexpr, INLINE_PADDING: gl.constexpr,
):
    pid = gl.program_id(0).to(gl.int64)
    NV: gl.constexpr = 128 // BV
    seq, hv = pid // (HV * NV), pid // NV % HV
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    row = pid % NV * BV
    rows = row + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))
    if SINGLE_TOKEN:
        if not INLINE_PADDING:
            # Slots are already in packed token order. Choose the schedule on each graph replay.
            capacity = gl.num_programs(0) // (HV * NV)
            active = gl.load(cu + N).to(gl.int64)
            if HV % 4 == 0 and capacity % 4 == 0 and active * 3 <= capacity:
                seq, hv = _interleave(seq, hv, capacity, 4, HV)
            elif capacity % 2 == 0 and active * 2 <= capacity:
                seq, hv = _interleave(seq, hv, capacity, 2, HV)
        slot = gl.load(slots + seq).to(gl.int64)
        if slot < 0:
            if INLINE_PADDING:
                zeros = gl.full((BV,), 0, gl.float32, layout=gl.SliceLayout(1, layout))
                gl.store(output + (seq * HV + hv) * 128 + rows, zeros)
            return
        bos = seq
    else:
        bos = gl.load(cu + seq).to(gl.int64)
        eos = gl.load(cu + seq + 1).to(gl.int64)
        if bos == eos:
            return
        slot = gl.load(slots + seq).to(gl.int64)
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    ptr = state + ((slot * HV + hv) * 128 + rows[:, None]) * 128 + cols[None, :]
    if STAGE:
        # Stage half the state tile during normalization to limit shared memory per program on sparse grids.
        smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=4, per_phase=1, max_phase=8, order=[1, 0])
        buf = gl.allocate_shared_memory(gl.float32, [BV // 2, 128], smem_layout)
        half = row + gl.arange(0, BV // 2, layout=gl.SliceLayout(1, layout))
        first = state + ((slot * HV + hv) * 128 + half[:, None]) * 128 + cols[None, :]
        async_copy.async_load(buf, first)
        async_copy.commit_group()
        hi = gl.load(first + BV // 2 * 128)
    else:
        h = gl.load(ptr)
    offset = hv // (HV // H) * 128
    if SINGLE_TOKEN:
        b_q = _read_normalized(q + bos * SQ + offset, layout)
        b_k = _read_normalized(k + bos * SK + offset, layout)
        b_v, b_g, b_beta = _read_step(v, decay, weight, bos, hv, rows, SV, HV)
        if STAGE:
            async_copy.wait_group(0)
            gl.barrier()
            lo = buf.load(layout)
            tile = gl.reshape(gl.permute(gl.join(lo, hi), (2, 0, 1)), (BV, 128))
            h = gl.convert_layout(tile, layout, assert_trivial=True)
        h = _update(h, b_k, b_v, b_g, b_beta, BV, layout)
        if INLINE_PADDING:
            gl.store(ptr, h, cache_modifier='.cg')
        else:
            gl.store(ptr, h)
        result = _row_sum(h * (b_q * scale)[None, :], BV, layout)
        gl.store(output + (bos * HV + hv) * 128 + rows, result)
    else:
        for token in range(bos, eos):
            b_q = gl.load(q + token * SQ + offset + cols)
            b_k = gl.load(k + token * SK + offset + cols)
            b_v, b_g, b_beta = _read_step(v, decay, weight, token, hv, rows, SV, HV)
            h = _update(h, b_k, b_v, b_g, b_beta, BV, layout)
            result = _row_sum(h * (b_q * scale)[None, :], BV, layout)
            gl.store(output + (token * HV + hv) * 128 + rows, result)
        gl.store(ptr, h)


@gluon.jit
def _sum_keys(x, BV: gl.constexpr, layout: gl.constexpr):
    if layout.threads_per_warp[1] == 8:
        return _row_sum(x, BV, layout)
    # With 16 lanes per row, fold four-key subtotals 64 keys apart before the cross-lane reduction.
    partial = gl.sum(gl.reshape(x, (BV, 32, 4)), 2)
    partial = gl.sum(gl.reshape(partial, (BV, 2, 16)), 1)
    return gl.convert_layout(gl.sum(partial, 1), gl.SliceLayout(1, layout), assert_trivial=True)


@gdn_autotune(
    configs=[
        triton.Config({'BV': bv, 'LANES': lanes}, num_warps=nw, num_stages=1)
        for bv, lanes, nw in [(8, 16, 1), (16, 8, 1), (16, 16, 1), (8, 8, 1), (16, 16, 2)]
    ],
    key=['N', 'H', 'HV', 'WIDTH'],
)
@gluon.jit(do_not_specialize=['N'])
def verify_kernel(
    q, k, v, decay, weight, state, slots, output, scale, checkpoints, scratch_ids,
    N, WIDTH: gl.constexpr, H: gl.constexpr, HV: gl.constexpr, SV: gl.constexpr, BV: gl.constexpr, LANES: gl.constexpr,
):
    pid = gl.program_id(0).to(gl.int64)
    NV: gl.constexpr = 128 // BV
    seq = pid // (HV * NV)
    hv = pid // NV % HV
    row = pid % NV * BV
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [32 // LANES, LANES], [gl.num_warps(), 1], [1, 0])
    slot = gl.load(slots + seq).to(gl.int64)
    sid = gl.load(scratch_ids + seq).to(gl.int64)
    rows = row + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    ix = (hv * 128 + rows[:, None]) * 128 + cols[None, :]
    h = gl.load(state + slot * HV * 16384 + ix)
    for i in gl.static_range(WIDTH):
        token = seq * WIDTH + i
        pos = (token * H + hv // (HV // H)) * 128
        b_q = gl.load(q + pos + cols)
        b_k = gl.load(k + pos + cols)
        b_v, b_g, b_beta = _read_step(v, decay, weight, token, hv, rows, SV, HV)
        h = h * b_g
        delta = b_beta * (b_v - _sum_keys(h * b_k[None, :], BV, layout))
        h = h + delta[:, None] * b_k[None, :]
        # Issue each checkpoint write before the output reduction. The next step reuses h in registers.
        gl.store(checkpoints + (sid * WIDTH + i) * HV * 16384 + ix, h, cache_modifier='.cg')
        result = _sum_keys(h * (b_q * scale)[None, :], BV, layout)
        gl.store(output + (token * HV + hv) * 128 + rows, result)
