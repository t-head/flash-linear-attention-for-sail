# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from contextlib import nullcontext

import torch
import triton

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dv_local, chunk_bwd_kernel_dqkwg
from fla.ops.gated_delta_rule.backends.ppu.coefficients import _coefficients_kernel
from fla.ops.gated_delta_rule.backends.ppu.epilogue import _grouped_norm_bwd_kernel
from fla.ops.gated_delta_rule.backends.ppu.preprocess import prepare_packed, preprocess, validate_metadata
from fla.ops.gated_delta_rule.backends.ppu.reverse import _reverse_kernel
from fla.ops.gated_delta_rule.backends.ppu.state import _state_kernel
from fla.ops.gated_delta_rule.backends.ppu.tail import _tail_bwd_kernel
from fla.ops.gated_delta_rule.backends.ppu.wy import _wy_bwd_kernel
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


def _forward(q, k, v, g, beta, h0, scale, final, save_a, cu_seqlens=None, state_indices=None, state_v_first=False):
    batch, length, heads, _ = q.shape
    hv = v.shape[2]
    nt = triton.cdiv(length, 32)
    output = torch.empty_like(v)
    sequences = batch
    indices = offsets = None
    if cu_seqlens is not None:
        sequences = len(cu_seqlens) - 1
        # Every additional sequence can split one chunk. Rebuild the map on every graph replay.
        nt = min(length, nt + sequences - 1)
        indices, offsets = prepare_packed(cu_seqlens, output, nt)
    q, qr, k, kr, g = preprocess(q, k, g, cu_seqlens=cu_seqlens, indices=indices)
    r = torch.empty((batch, hv, nt, 128, 32), device=q.device, dtype=q.dtype)
    m = torch.empty((batch, hv, nt, 32, 32), device=q.device, dtype=q.dtype)
    a = torch.empty((batch, length, hv, 32), device=q.device, dtype=q.dtype) if save_a else None
    ht = h0 if state_indices is not None else None
    if final and ht is None:
        ht = torch.empty((sequences, hv, 128, 128), device=q.device, dtype=torch.float32)
    _coefficients_kernel[(nt, batch * hv)](
        q=q,
        k=k,
        beta=beta,
        gp=g,
        r=r,
        m=m,
        a=a,
        scale=scale,
        T=length,
        cu_seqlens=cu_seqlens,
        indices=indices,
        H=heads,
        HV=hv,
        SAVE_A=save_a,
    )
    _state_kernel[lambda meta: (triton.cdiv(128, meta['BV']) * sequences * hv,)](
        q=q,
        k=k,
        v=v,
        gp=g,
        r=r,
        m=m,
        h0=h0,
        output=output,
        ht=ht,
        cu_seqlens=cu_seqlens,
        offsets=offsets,
        state_indices=state_indices,
        STATE_V_FIRST=state_v_first,
        scale=scale,
        T=length,
        B=sequences,
        H=heads,
        HV=hv,
    )
    return output, ht, q, qr, k, kr, g, a


def _backward(q, qr, k, kr, v, g, beta, a, h0, do, dht, scale):
    batch, length, heads, _ = q.shape
    hv = v.shape[2]
    nt = triton.cdiv(length, 32)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=a, g=g)
    dv = chunk_bwd_dv_local(q=q, k=k, g=g, do=do, scale=scale, chunk_size=32)
    dh = q.new_empty(batch, nt, hv, 128, 128)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)
    # Short eager calls spend more time setting up the stream than they save by overlapping the scans.
    side = None
    if batch * length >= 1024 or torch.cuda.is_current_stream_capturing():
        # Both scans read W and write disjoint results. Keep allocations on the caller's stream.
        main = torch.cuda.current_stream(q.device)
        side = torch.cuda.Stream(device=q.device)
        side.wait_stream(main)
    try:
        with torch.cuda.stream(side) if side is not None else nullcontext():
            _reverse_kernel[lambda meta: (triton.cdiv(128, meta['BV']), batch * hv)](
                q=q,
                k=k,
                w=w,
                g=g,
                dht=dht,
                dh0=dh0,
                do=do,
                dh=dh,
                dv=dv,
                dv2=dv2,
                scale=scale,
                T=length,
                B=batch,
                H=heads,
                HV=hv,
                BT=32,
            )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=h0,
            output_final_state=False,
            chunk_size=32,
        )
    finally:
        if side is not None:
            main.wait_stream(side)
    del u, dv, w
    dq0, dk0, dw = torch.empty_like(v), torch.empty_like(v), torch.empty_like(v)
    dg = torch.empty_like(g)
    if length % 32 == 1:
        _tail_bwd_kernel[(nt, batch * hv)](
            q=q,
            k=k,
            v=v_new,
            g=g,
            h=h,
            do=do,
            dh=dh,
            dq=dq0,
            dk=dk0,
            dw=dw,
            dv=dv2,
            dg=dg,
            scale=scale,
            T=length,
            H=heads,
            HV=hv,
            num_warps=8,
            num_stages=2,
        )
    else:
        chunk_bwd_kernel_dqkwg[(nt, batch * hv)](
            q=q,
            k=k,
            v=v_new,
            g=g,
            g_gamma=None,
            h=h,
            do=do,
            dh=dh,
            dq=dq0,
            dk=dk0,
            dw=dw,
            dv=dv2,
            dg=dg,
            cu_seqlens=None,
            chunk_indices=None,
            scale=scale,
            B=batch,
            T=length,
            H=heads,
            HV=hv,
            K=128,
            V=128,
            BT=32,
            BK=128,
            BV=128,
            STATE_V_FIRST=False,
        )
    del h, dh, v_new
    dk1, dv_out = torch.empty_like(v), torch.empty_like(v)
    db, dg1 = torch.empty_like(beta), torch.empty_like(g)
    _wy_bwd_kernel[(nt, batch * hv)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=a,
        dw=dw,
        du=dv2,
        dk=dk1,
        dv=dv_out,
        db=db,
        dg=dg1,
        T=length,
        H=heads,
        HV=hv,
    )
    del dw, dv2
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    rows = batch * length * heads
    _grouped_norm_bwd_kernel[(triton.cdiv(rows, 16),)](
        y=q,
        rstd=qr,
        d0=dq0,
        d1=None,
        dx=dq,
        rows=rows,
        G=hv // heads,
        ADD=False,
        BT=16,
        num_warps=4,
    )
    _grouped_norm_bwd_kernel[(triton.cdiv(rows, 16),)](
        y=k,
        rstd=kr,
        d0=dk0,
        d1=dk1,
        dx=dk,
        rows=rows,
        G=hv // heads,
        ADD=True,
        BT=16,
        num_warps=4,
    )
    dg.add_(dg1)
    dg = chunk_local_cumsum(dg, chunk_size=32, reverse=True)
    return dq, dk, dv_out, dg, db, dh0


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, h0, scale, final):
        output, ht, q, qr, k, kr, g, a = _forward(q, k, v, g, beta, h0, scale, final, save_a=True)
        ctx.save_for_backward(q, qr, k, kr, v, g, beta, a, h0)
        ctx.scale = scale
        return output, ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        gradients = _backward(*ctx.saved_tensors, do=do, dht=dht, scale=ctx.scale)
        return (*gradients, None, None)


def chunk_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None, state_v_first=False,
):
    scale = 128 ** -0.5 if scale is None else scale
    tensors = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        return ChunkGatedDeltaRuleFunction.apply(q, k, v, g, beta, initial_state, scale, output_final_state)
    with torch.cuda.device(q.device):
        if cu_seqlens is not None:
            validate_metadata(cu_seqlens, q.shape[1])
        return _forward(
            q, k, v, g, beta, initial_state, scale, output_final_state,
            save_a=False, cu_seqlens=cu_seqlens, state_v_first=state_v_first,
        )[:2]
