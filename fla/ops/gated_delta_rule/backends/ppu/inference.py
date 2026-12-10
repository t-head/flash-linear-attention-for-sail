# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""M890P inference with an explicitly mutable GDN state pool."""

import os

import torch
import triton
import triton.language as tl

from fla.ops.gated_delta_rule.backends.ppu import PPUGDNBackend
from fla.ops.gated_delta_rule.backends.ppu.preprocess import validate_metadata
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus


def _overlaps_pool(state, x):
    if not state.numel() or not x.numel():
        return False
    size = x.nbytes
    if not x.is_contiguous():
        # Only token-strided projections can reach this point. Include the gaps between tokens.
        size = ((x.shape[1] - 1) * x.stride(1) + x.shape[2] * x.shape[3]) * x.element_size()
    return x.data_ptr() < state.data_ptr() + state.nbytes and state.data_ptr() < x.data_ptr() + size


def _check_inputs(q, k, v, g, beta, state, indices, cu, *, gate_params=None):
    backend = PPUGDNBackend()
    if (not backend.is_enabled() or not backend.is_available() or os.environ.get('PPU_ENABLE_FP32_MMA') != '1'
            or q.device.type != 'cuda' or 'M890P' not in torch.cuda.get_device_name(q.device)):
        raise RuntimeError('indexed GDN requires the enabled M890P backend')
    decode = gate_params is not None
    inputs = (q, k, v, g, beta, indices, cu) + (gate_params if decode else ())
    if state.device != q.device or any(x.device != q.device for x in inputs):
        raise ValueError('all inputs must be on the same device')
    if state.requires_grad or (torch.is_grad_enabled() and any(x.requires_grad for x in inputs)):
        raise ValueError('indexed state updates are inference-only')
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128 or k.shape != q.shape:
        raise ValueError('expected matching packed Q/K [1,T,H,128]')
    H = q.shape[2]
    HV = v.shape[2] if v.ndim == 4 else 0
    supported_heads = (2, 4, 8, 16) if decode else (16,)
    if (H not in supported_heads or HV not in (2 * H, 3 * H) or v.shape != (1, q.shape[1], HV, 128)
            or g.shape != v.shape[:3] or beta.shape != g.shape):
        raise ValueError(f'expected H in {supported_heads}, V [1,T,HV,128] and gates [1,T,HV] with HV=2*H or 3*H')
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError('Q/K/V must be BF16')
    if any(x.stride()[2:] != (128, 1) or x.stride(1) < x.shape[2] * 128 for x in (q, k, v)):
        raise ValueError('Q/K/V heads must be contiguous')
    if not decode and any(not x.is_contiguous() for x in (q, k, v)):
        raise ValueError('prefill requires contiguous Q/K/V')
    if any(not x.is_contiguous() for x in (g, beta, state, indices, cu)):
        raise ValueError('gates, state and metadata must be contiguous')
    if state.ndim != 4 or state.shape[1:] != (HV, 128, 128) or state.dtype != torch.float32:
        raise ValueError('expected an FP32 state pool [slots,HV,128,128]')
    if cu.ndim != 1 or cu.numel() < 2 or indices.shape != (cu.numel() - 1,):
        raise ValueError('expected cu_seqlens [N+1] and state_indices [N]')
    if any(x.dtype not in (torch.int32, torch.int64) for x in (indices, cu)):
        raise ValueError('offsets and state indices must be int32 or int64')
    gate_dtypes = (torch.float32, torch.bfloat16) if decode else (torch.float32,)
    if g.dtype != beta.dtype or g.dtype not in gate_dtypes:
        raise ValueError('expected FP32 prefill gates or matching FP32/BF16 decode gates')
    if decode:
        A_log, dt_bias = gate_params
        if any(x.shape != (HV,) or not x.is_contiguous() for x in gate_params):
            raise ValueError('A_log and dt_bias must be contiguous [HV] tensors')
        if A_log.dtype != torch.float32 or dt_bias.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError('expected FP32 A_log and BF16 or FP32 dt_bias')
    if any(_overlaps_pool(state, x) for x in inputs):
        raise ValueError('the writable state pool must not overlap input tensors')


def prefill_inplace(q, k, v, g, beta, state, state_indices, cu_seqlens, *, scale=None, state_v_first=True):
    """Consume packed, preactivated gates and update unique cache slots. Return the BF16 output."""
    from fla.ops.gated_delta_rule.backends.ppu.chunk import _forward

    with torch.cuda.device(q.device):
        _check_inputs(q, k, v, g, beta, state, state_indices, cu_seqlens)
        validate_metadata(cu_seqlens, q.shape[1], state_indices, len(state))
        if not q.shape[1]:
            return torch.empty_like(v)
        output = _forward(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            h0=state,
            scale=128 ** -0.5 if scale is None else scale,
            final=True,
            save_a=False,
            cu_seqlens=cu_seqlens,
            state_indices=state_indices,
            state_v_first=state_v_first,
        )[0]
        torch.autograd.graph.increment_version(state)
        return output


@triton.jit
def _prepare_decode_kernel(
    q, k, g, beta, A_log, dt_bias, qn, kn, decay, weight,
    SQ: tl.constexpr, SK: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
    cu=None, slots=None, scratch_ids=None, status=None, pool_size=None, scratch_size=None,
    N=None, W: tl.constexpr = 0, BLOCK: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    if W > 0:
        # Other programs touch only token-major inputs, so they never dereference unchecked slots.
        if pid == 0:
            i = tl.arange(0, BLOCK)
            active = i < N
            src = tl.load(slots + i, active, -1)
            dst = tl.load(scratch_ids + i, active, -1)
            off = tl.load(cu + i, active, 0)
            end = tl.load(cu + N)
            valid = (src >= 0) & (src < pool_size) & (dst >= 0) & (dst < scratch_size) & (off == i * W)
            same = (src[:, None] == src[None, :]) | (dst[:, None] == dst[None, :])
            dup = tl.max((same & (i[:, None] < i[None, :])).to(tl.int32), 1)
            ok = tl.min((~active | (valid & (dup == 0))).to(tl.int32), 0)
            tl.store(status, ok & (end == N * W))
            return
        pid = pid - 1
    token, head = pid // H, pid % H
    cols = tl.arange(0, 128)
    b_q = tl.load(q + token * SQ + head * 128 + cols).to(tl.float32)
    b_k = tl.load(k + token * SK + head * 128 + cols).to(tl.float32)
    tl.store(qn + pid * 128 + cols, b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
    tl.store(kn + pid * 128 + cols, b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
    G: tl.constexpr = HV // H
    for i in tl.static_range(G):
        hv = head * G + i
        pos = pid * G + i
        raw = tl.load(g + pos).to(tl.float32) + tl.load(dt_bias + hv).to(tl.float32)
        tl.store(decay + pos, exp(-exp(tl.load(A_log + hv)) * softplus(raw)))
        tl.store(weight + pos, tl.sigmoid(tl.load(beta + pos).to(tl.float32)))


def _prepare_verify(q, k, g, beta, A_log, dt_bias, cu, slots, scratch_ids, pool_size, scratch_size, width):
    n = len(slots)
    h = q.shape[2]
    qn = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    kn = torch.empty_like(qn)
    decay = torch.empty_like(g, dtype=torch.float32)
    weight = torch.empty_like(decay)
    status = torch.empty((), device=q.device, dtype=torch.int32)
    _prepare_decode_kernel[(1 + q.shape[1] * h,)](
        q, k, g, beta, A_log, dt_bias, qn, kn, decay, weight, q.stride(1), k.stride(1), h, g.shape[2],
        cu, slots, scratch_ids, status, pool_size, scratch_size, n, width, max(16, triton.next_power_of_2(n)),
        num_warps=1,
    )
    message = 'expected uniform verification offsets and unique, in-range state and checkpoint indices'
    if torch.cuda.is_current_stream_capturing():
        torch._assert_async(status, message)
    elif not status.item():
        raise ValueError(message)
    return qn, kn, decay, weight


def _verify_linear(q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens, checkpoints, scratch_ids, scale):
    from fla.ops.gated_delta_rule.backends.ppu.decode import verify_kernel

    n, hv = len(state_indices), v.shape[2]
    if (checkpoints.ndim != 5 or checkpoints.shape[2:] != (hv, 128, 128)
            or checkpoints.device != q.device or checkpoints.dtype != torch.float32
            or not checkpoints.is_contiguous() or checkpoints.requires_grad):
        raise ValueError('expected contiguous FP32 checkpoints [capacity, width, HV, 128, 128]')
    width = checkpoints.shape[1]
    if not 1 <= n <= 64 or width not in (2, 4, 8) or q.shape[1] != n * width or len(checkpoints) < n:
        raise ValueError('expected 1–64 uniform request chains with width 2, 4 or 8 and enough scratch slots')
    if (scratch_ids.shape != state_indices.shape or scratch_ids.device != q.device
            or scratch_ids.dtype not in (torch.int32, torch.int64) or not scratch_ids.is_contiguous()):
        raise ValueError('expected a contiguous int32 or int64 scratch index per request')
    inputs = (state, q, k, v, g, beta, A_log, dt_bias, state_indices, cu_seqlens, scratch_ids)
    if any(_overlaps_pool(checkpoints, x) for x in inputs):
        raise ValueError('checkpoint storage must be disjoint from state and inputs')
    qn, kn, decay, weight = _prepare_verify(
        q, k, g, beta, A_log, dt_bias, cu_seqlens, state_indices, scratch_ids, len(state), len(checkpoints), width,
    )
    output = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    verify_kernel[lambda meta: (n * hv * (128 // meta['BV']),)](
        qn, kn, v, decay, weight, state, state_indices, output, scale,
        checkpoints, scratch_ids, n, width, q.shape[2], hv, v.stride(1),
    )
    torch.autograd.graph.increment_version(checkpoints)
    return output


def decode_inplace(
    q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens, *, scale=None, state_v_first=True, single_token=False,
    checkpoints=None, scratch_ids=None,
):
    """Update the indexed pool, or write uniform candidate chains to checkpoints without mutating state."""
    with torch.cuda.device(q.device):
        _check_inputs(q, k, v, g, beta, state, state_indices, cu_seqlens, gate_params=(A_log, dt_bias))
        H, HV = q.shape[2], v.shape[2]
        scale = 128 ** -0.5 if scale is None else scale
        if checkpoints is not None or scratch_ids is not None:
            if checkpoints is None or scratch_ids is None or single_token or not state_v_first:
                raise ValueError('verification requires both scratch tensors and value-major state')
            return _verify_linear(
                q, k, v, g, beta, A_log, dt_bias, state, state_indices, cu_seqlens, checkpoints, scratch_ids, scale,
            )
        output = torch.empty(v.shape, device=v.device, dtype=v.dtype)
        gates = None
        if state_v_first or not single_token:
            decay = torch.empty_like(g, dtype=torch.float32)
            weight = torch.empty_like(decay)
            if single_token:
                gates = (g, beta, A_log, dt_bias, decay, weight)
        # A single validation block can mark all idle rows for the decode kernel.
        inline_padding = gates is not None and 16 < len(state_indices) == q.shape[1] <= 64
        token_slots = validate_metadata(
            cu_seqlens, q.shape[1], state_indices, len(state), single_token, output, gates=gates,
            inline_padding=inline_padding,
        )
        if not q.shape[1]:
            return output
        if not single_token:
            qn = torch.empty(q.shape, device=q.device, dtype=torch.float32)
            kn = torch.empty_like(qn)
            _prepare_decode_kernel[(q.shape[1] * H,)](
                q, k, g, beta, A_log, dt_bias, qn, kn, decay, weight, q.stride(1), k.stride(1), H, HV, num_warps=1,
            )
            q, k, g, beta = qn, kn, decay, weight
        if state_v_first:
            from fla.ops.gated_delta_rule.backends.ppu.decode import decode_kernel

            slots = token_slots if single_token else state_indices
            # Smaller tiles increase parallelism. Wide direct loads avoid reserving shared memory on large sparse grids.
            bv = 16 if single_token and len(slots) > 512 else 8
            if inline_padding and len(slots) * HV <= 384:
                bv = 4
            stage = single_token and bv == 8 and len(slots) > 16 and state.data_ptr() % 16 == 0
            decode_kernel[(len(slots) * HV * (128 // bv),)](
                q, k, v, decay, weight, state, slots, cu_seqlens, output, scale, len(state_indices), H, HV,
                q.stride(1), k.stride(1), v.stride(1), bv, single_token, stage, inline_padding,
                num_warps=1, num_stages=1,
            )
        else:
            fused_recurrent_gated_delta_rule_fwd(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=A_log if single_token else None,
                dt_bias=dt_bias if single_token else None,
                scale=scale,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=single_token,
                use_beta_sigmoid_in_kernel=single_token,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens if token_slots is None else None,
                state_indices=state_indices if token_slots is None else token_slots,
                single_token=single_token,
                precomputed_decay=not single_token,
                output=output,
            )
        torch.autograd.graph.increment_version(state)
        return output
