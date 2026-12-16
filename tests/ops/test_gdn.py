# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F
from einops import repeat

from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.gate import fused_gdn_gate, naive_gdn_gate
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.utils import (
    IS_INTEL_ALCHEMIST,
    IS_NPU,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    IS_NVIDIA_SM120,
    assert_close,
    device,
)


def _unwrap_autotuner(fn):
    while not hasattr(fn, 'configs'):
        fn = fn.fn
    return fn


def test_chunk_gated_delta_rule_fwd_h_blackwell_triton_guard():
    if not IS_NVIDIA_BLACKWELL:
        pytest.skip(reason='Blackwell guard is only active on Blackwell GPUs')

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64

    tuner = _unwrap_autotuner(chunk_gated_delta_rule_fwd_kernel_h_blockdim64)
    assert {config.num_warps for config in tuner.configs} == {2}


def test_chunk_fwd_o_blackwell_triton_guard():
    if not IS_NVIDIA_BLACKWELL:
        pytest.skip(reason='Blackwell guard is only active on Blackwell GPUs')

    from fla.ops.common.chunk_o import chunk_fwd_kernel_o

    tuner = _unwrap_autotuner(chunk_fwd_kernel_o)
    # The 8-warp (BK=BV=128) config yields distinct outputs for identical
    # inputs on Blackwell / Triton<3.8 (tl.dot recurrence race). The guard
    # drops it, so no offered config may run more than 4 warps.
    assert all(config.num_warps <= 4 for config in tuner.configs)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1, 1, torch.float),
            (2, 500, 4, 4, 60, 1, 1, torch.float),
            (2, 1000, 2, 8, 128, 1, 0.1, torch.float),
            (3, 1024, 2, 2, 128, 0.1, 1, torch.float),
            (4, 1024, 3, 3, 128, 1, 10, torch.float),
            (4, 2048, 4, 4, 64, 0.1, 1, torch.float),
            (2, 1024, 4, 4, 128, 1, 0.1, torch.float16),
            (2, 1024, 4, 8, 128, 1, 10, torch.float16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1).to(dtype),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1).to(dtype),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)

    if D & (D - 1):
        numel = B * T * HV * D
        for name in ('gk', 'gv'):
            storage = torch.full((numel + 64,), float("nan"), device=device)
            gg = storage[:numel].view(B, T, HV, D)
            gg.copy_(g.detach()[..., None].expand(B, T, HV, D))
            tri2, tri2_ht = fused_recurrent_gated_delta_rule(
                q=q.clone(),
                k=k.clone(),
                v=v.clone(),
                beta=beta.clone(),
                **{name: gg},
                scale=scale,
                initial_state=h0.clone(),
                use_qk_l2norm_in_kernel=True,
                output_final_state=True,
            )
            assert_close(name, ref, tri2, 0.002)
            assert_close(f'{name}_ht', ref_ht, tri2_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'mask_p', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-mask_p{}-use_qk_l2norm_in_kernel{}-{}".format(*test),
        )
        for test in [
            (4, 1024, 4, 4, 128, 0.1, 1, 1.0, False, torch.float16),
            (2, 75, 4, 4, 64, 1, 0.01, 0, False, torch.float16),
            (2, 500, 3, 3, 60, 1, 1, 0, False, torch.float16),
            (2, 1000, 3, 3, 64, 0.1, 1, 0.5, False, torch.float16),
            (3, 1024, 4, 4, 100, 1, 0.1, 0, False, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, 1, 0, True, torch.float16),
            (2, 1500, 4, 4, 128, 0.1, 10, 0, False, torch.float16),
            (4, 2048, 8, 8, 64, 0.1, 1, 0, False, torch.float16),
            (2, 256, 2, 4, 64, 1, 1, 0, False, torch.float16),
            (2, 512, 2, 8, 64, 1, 0.1, 0, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, 1, 0, False, torch.float16),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and HV != H and not IS_NPU:
        pytest.skip(
            reason="GQA (HV != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert HV % H == 0
    G = HV // H

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=torch.float).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))

    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
    )

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate{}-{}-chunk{}".format(*test))
        for chunk_size in [16, 32, 64]
        for test in [
            (1, 64, 2, 4, 32, 0.1, 1.0, torch.float32, chunk_size),
        ]
    ],
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    assert HV % H == 0
    G = HV // H

    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device)) / gate_logit_normalizer
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run_ref():
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = naive_recurrent_gated_delta_rule(
            q=F.normalize(repeat(q_, 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
            k=F.normalize(repeat(k_, 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
            v=v_,
            beta=beta_,
            g=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    def run_tri(chunk_size: int):
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = chunk_gated_delta_rule(
            q=F.normalize(q_, p=2, dim=-1),
            k=F.normalize(k_, p=2, dim=-1),
            v=v_,
            beta=beta_,
            g=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
            chunk_size=chunk_size,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = run_ref()
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = run_tri(chunk_size)

    assert_close(f'o@{chunk_size}', ref_o, tri_o, 0.005)
    assert_close(f'ht@{chunk_size}', ref_ht, tri_ht, 0.005)
    assert_close(f'dq@{chunk_size}', ref_dq, tri_dq, 0.005)
    assert_close(f'dk@{chunk_size}', ref_dk, tri_dk, 0.005)
    assert_close(f'dv@{chunk_size}', ref_dv, tri_dv, 0.005)
    assert_close(f'db@{chunk_size}', ref_dbeta, tri_dbeta, 0.01)
    assert_close(f'dg@{chunk_size}', ref_dg, tri_dg, 0.01)
    assert_close(f'dh0@{chunk_size}', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'use_qk_l2norm_in_kernel', 'allow_neg_eigval', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-use_qk_l2norm_in_kernel{}-allow_neg_eigval{}-{}".format(*test),
        )
        for test in [
            (2, 500, 4, 4, 64, 1, False, False, torch.float16),
            (3, 1024, 4, 4, 128, 0.1, True, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, False, True, torch.float16),
            (4, 2048, 8, 8, 64, 0.1, True, False, torch.float16),
        ]
    ],
)
def test_chunk_beta_sigmoid_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    """`use_beta_sigmoid_in_kernel=True` (raw beta logits) matches manual sigmoid + autograd."""
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and HV != H and not IS_NPU:
        pytest.skip(
            reason="GQA (HV != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert HV % H == 0

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    beta = torch.randn(B, T, HV, dtype=torch.float)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    # in-kernel sigmoid: `beta` is passed as raw logits
    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    # reference: apply sigmoid (and the allow_neg_eigval x2) in PyTorch, then default path
    ref, ref_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone().sigmoid() * (2 if allow_neg_eigval else 1),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=False,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, 1, torch.float16),
            (2, 500, 3, 60, 1, 1, torch.float16),
            (3, 1024, 4, 128, 0.1, 1, torch.float16),
            (4, 2048, 8, 64, 0.1, 1, torch.float16),
        ]
    ],
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    g = g / gate_logit_normalizer
    # Non-zero initial state so transpose load path is actually exercised
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, beta, g, h0_kv, h0_vk = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0_kv, h0_vk))

    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        state_v_first=True,
    )
    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_vk.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0_vk.grad = None

    ref, ref_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        state_v_first=False,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_kv.grad

    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close('dq', ref_dq, tri_dq, 1e-4)
    assert_close('dk', ref_dk, tri_dk, 1e-4)
    assert_close('dv', ref_dv, tri_dv, 1e-4)
    assert_close('db', ref_dbeta, tri_dbeta, 1e-4)
    assert_close('dg', ref_dg, tri_dg, 1e-4)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1, 1, torch.float),
            (2, 500, 4, 4, 60, 1, 1, torch.float),
            (2, 1000, 2, 8, 128, 1, 0.1, torch.float),
            (3, 1024, 2, 2, 128, 0.1, 1, torch.float),
            (4, 2048, 4, 4, 64, 0.1, 1, torch.float),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    h0_kv = torch.randn(B, HV, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, beta, g, h0_kv, h0_vk = map(lambda x: x.to(device), (q, k, v, beta, g, h0_kv, h0_vk))

    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        state_v_first=True,
    )
    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)

    # the legacy `transpose_state_layout` kwarg maps to `state_v_first` with a warning,
    # and passing both names at once is rejected
    with pytest.warns(DeprecationWarning):
        fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'has_dt_bias', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-has_dt_bias{}-{}".format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 1, False, torch.float),
            (2, 256, 2, 2, 64, 1, True, torch.float),
            (2, 512, 2, 4, 64, 0.1, True, torch.float16),
            (3, 1000, 2, 8, 128, 1, False, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, True, torch.float16),
        ]
    ],
)
def test_fused_recurrent_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    """fused_recurrent_gated_delta_rule with use_gate_in_kernel=True matches manual gate."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_raw = torch.randn(B, T, HV, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'allow_neg_eigval', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-allow_neg_eigval{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, False, torch.float),
            (2, 512, 2, 4, 64, 0.1, True, torch.float16),
            (3, 1000, 2, 8, 128, 1, True, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, False, torch.float16),
        ]
    ],
)
def test_fused_recurrent_beta_sigmoid_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    """fused_recurrent_gated_delta_rule with use_beta_sigmoid_in_kernel=True matches manual sigmoid."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, HV, dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # reference: apply sigmoid (and the allow_neg_eigval x2) in PyTorch, then default path
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone().sigmoid() * (2 if allow_neg_eigval else 1),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    # in-kernel sigmoid: `beta` is passed as raw logits
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'has_dt_bias', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HV{}-D{}-has_dt_bias{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 2, 64, True, [0, 15, 100, 300], torch.float16),
            (2, 4, 64, False, [0, 256, 500, 1000], torch.float16),
            (4, 4, 128, True, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
def test_fused_recurrent_gate_in_kernel_varlen(
    H: int,
    HV: int,
    D: int,
    has_dt_bias: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    """Varlen fused_recurrent_gated_delta_rule with use_gate_in_kernel=True."""
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device).sigmoid()
    g_raw = torch.randn(1, T, HV, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(N, HV, D, D, dtype=torch.float32, device=device)

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HV{}-D{}-mask_p{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 4, 60, 0, [0, 15], torch.float16),
            (4, 4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (4, 4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
            (4, 4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
            (2, 4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (2, 8, 64, 0, [0, 256, 500, 1000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    HV: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    assert HV % H == 0
    G = HV // H
    # randomly split the sequence into N segments
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, HV, D), dtype=dtype)
    g = F.logsigmoid(torch.rand(1, T, HV, dtype=dtype))
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T, HV, dtype=torch.float).sigmoid()
    h0 = torch.randn((N, HV, D, D), dtype=dtype)

    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=repeat(q[:, cu_seqlens[i]:cu_seqlens[i+1]], 'b t h d -> b t (h g) d', g=G),
            k=repeat(k[:, cu_seqlens[i]:cu_seqlens[i+1]], 'b t h d -> b t (h g) d', g=G),
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta=beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            g=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.007)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.007)
    assert_close('db', ref_dbeta, tri_dbeta, 0.015)
    assert_close('dg', ref_dg, tri_dg, 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 60, 0, [0, 8192], torch.float16),
            (4, 60, 0, [0, 15], torch.float16),
            (4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@torch.inference_mode()
def test_chunk_varlen_prefill(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    # randomly split the sequence into N segments
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype).to(device)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device)
    v = torch.randn((1, T, H, D), dtype=dtype).to(device)
    g = F.logsigmoid(torch.rand(1, T, H, dtype=dtype)).to(device)
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    h0 = torch.randn((N, H, D, D), dtype=dtype).to(device)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta=beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            g=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'has_dt_bias', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-scale{}-has_dt_bias{}-use_qk_l2norm{}-{}".format(*test),
        )
        for test in [
            (2, 75, 4, 64, 1, True, True, torch.float16),
            (2, 500, 3, 60, 1, False, False, torch.float16),
            (2, 1000, 3, 64, 0.1, True, False, torch.float16),
            (3, 1024, 4, 100, 1, True, True, torch.float16),
            (4, 1024, 4, 128, 0.1, False, True, torch.float16),
            (4, 2048, 8, 64, 0.1, True, False, torch.float16),
        ]
    ],
)
def test_chunk_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True path: fused gate activation + chunk cumsum inside kernel."""
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    # Raw gate input (before activation)
    g_raw = torch.randn(B, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    # === Triton path: use_gate_in_kernel=True ===
    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    # === Reference path: manually compute gate, then use_gate_in_kernel=False ===
    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'Hq', 'H', 'D', 'scale', 'has_dt_bias', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-Hq{}-H{}-D{}-scale{}-has_dt_bias{}-{}".format(*test),
        )
        for test in [
            (2, 256, 2, 4, 64, 1, True, torch.float16),
            (2, 512, 1, 4, 64, 0.1, False, torch.float16),
            (2, 512, 2, 8, 64, 1, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, True, torch.float16),
        ]
    ],
)
def test_chunk_gate_in_kernel_gqa(
    B: int,
    T: int,
    Hq: int,
    H: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True with grouped value attention (HV > H)."""
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and Hq != H and not IS_NPU:
        pytest.skip(
            reason="GQA (Hq != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert H % Hq == 0

    q = torch.rand(B, T, Hq, D, dtype=dtype)
    k = torch.rand(B, T, Hq, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    g_raw = torch.randn(B, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('H', 'D', 'has_dt_bias', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-has_dt_bias{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 60, True, [0, 15], torch.float16),
            (4, 64, False, [0, 256, 500, 1000], torch.float16),
            (4, 64, True, [0, 256, 500, 1000], torch.float16),
            (4, 100, True, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_chunk_gate_in_kernel_varlen(
    H: int,
    D: int,
    has_dt_bias: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True with variable-length sequences."""
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn((1, T, H, D), dtype=dtype)
    k = torch.randn((1, T, H, D), dtype=dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    beta = torch.rand(1, T, H, dtype=torch.float).sigmoid()
    g_raw = torch.randn(1, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'HV', 'HAS_BIAS'),
    [
        pytest.param(*test, id="B{}-T{}-HV{}-bias{}".format(*test))
        for test in [
            (1, 32, 2, False),
            (2, 64, 4, True),
            (4, 128, 8, True),
            (4, 128, 16, False),
        ]
    ],
)
def test_gate(
    B: int,
    T: int,
    HV: int,
    HAS_BIAS: bool,
):
    torch.manual_seed(42)
    g = torch.randn(B, T, HV, dtype=torch.float32)
    A_log = torch.log(torch.randn(HV, dtype=torch.float32).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32) if HAS_BIAS else None
    g, A_log = map(lambda x: x.to(device).requires_grad_(True), (g, A_log))
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    do = torch.randn_like(g)

    ref = naive_gdn_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    tri = fused_gdn_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    (ref * do).sum().backward(retain_graph=True)

    ref_dg, ref_dA = g.grad, A_log.grad
    ref_dbias = dt_bias.grad if dt_bias is not None else None
    g.grad = A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    (tri * do).sum().backward(retain_graph=True)
    tri_dg, tri_dA = g.grad, A_log.grad
    tri_dbias = dt_bias.grad if dt_bias is not None else None

    assert_close("o", ref, tri, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    assert_close("dA", ref_dA, tri_dA, 1e-4)
    if HAS_BIAS:
        assert_close("dbias", ref_dbias, tri_dbias, 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}".format(*test))
        for test in [
            (1, 128, 1, 1, 64),
            (2, 256, 2, 4, 64),
        ]
    ],
)
@pytest.mark.skipif(IS_INTEL_ALCHEMIST, reason='Skipped on Intel Alchemist')
def test_prepare_wy_repr_bwd_no_g(B: int, T: int, H: int, HV: int, D: int):
    """
    Regression for #862: prepare_wy_repr_bwd previously left b_dk uninitialized
    and missed the dk-side contribution to db when g is None. With g=zeros, the
    USE_G=True path is exp(0)=1 throughout, so the no-g path must produce the
    same dk/dv/db. The public chunk_gated_delta_rule does not currently accept
    g=None (its bwd assumes g is a tensor), so the bug is only reachable
    through the helper and is exercised here directly.
    """
    torch.manual_seed(0)
    BT = 64
    dtype = torch.float32

    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_zero = torch.zeros(B, T, HV, dtype=dtype, device=device)

    # Per-chunk unit-lower-triangular A — the bwd kernel just does linear algebra
    # against whatever A is supplied and does not require it to be the WY inverse.
    NT = T // BT
    A = torch.randn(B, NT, HV, BT, BT, dtype=dtype, device=device)
    A = torch.tril(A, diagonal=-1) + torch.eye(BT, dtype=dtype, device=device)
    A = A.permute(0, 1, 3, 2, 4).reshape(B, T, HV, BT).contiguous()
    # Forward smoke check that the no-g path also runs.
    _, _ = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=None)

    dw = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(B, T, HV, D, dtype=dtype, device=device)

    dk_no_g, dv_no_g, db_no_g, dg_no_g = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=None,
    )
    dk_zero_g, dv_zero_g, db_zero_g, dg_zero_g = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g_zero,
    )

    assert dg_no_g is None
    assert_close('dk', dk_zero_g, dk_no_g, 1e-4)
    assert_close('dv', dv_zero_g, dv_no_g, 1e-4)
    assert_close('db', db_zero_g, db_no_g, 1e-4)


# ---------------------------------------------------------------------------
# FlashQLA backend tests
# ---------------------------------------------------------------------------

_FLASH_QLA_AVAILABLE = importlib.util.find_spec("flash_qla") is not None
# Backward is implemented on SM90/SM100/SM103 only, so the fwd+bwd parity tests stay gated on those.
_SKIP_FLASH_QLA = pytest.mark.skipif(
    device == "cpu" or not _FLASH_QLA_AVAILABLE or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100),
    reason="FlashQLA backward requires an SM90/SM100 GPU and the flash_qla package",
)
# SM120 ships a forward kernel only; forward-parity tests additionally run there.
_SKIP_FLASH_QLA_FWD = pytest.mark.skipif(
    device == "cpu" or not _FLASH_QLA_AVAILABLE or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100 or IS_NVIDIA_SM120),
    reason="FlashQLA backend requires an SM90/SM100/SM120 GPU and the flash_qla package",
)

_FLASH_QLA_RTOL = 0.008


def _flash_qla_run(monkeypatch, **kwargs):
    from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
    monkeypatch.setenv("FLA_FLASH_QLA", "1")
    dispatched = []
    impl = FlashQLABackend.chunk_gated_delta_rule

    def spy(self, *args, **kw):
        dispatched.append(True)
        return impl(self, *args, **kw)

    monkeypatch.setattr(FlashQLABackend, "chunk_gated_delta_rule", spy)
    out = chunk_gated_delta_rule(**kwargs)
    assert dispatched, "FlashQLA backend was not dispatched; the test would only compare the Triton fallback"
    return out


def _flash_qla_gold(q, k, v, g, beta, scale, h0):
    HV = v.shape[2]
    H = q.shape[2]
    G = HV // H
    return naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-{}".format(*test))
        for test in [
            (1, 1024, 4, 4, 128, torch.bfloat16),
            (2, 2048, 8, 8, 128, torch.bfloat16),
            (1, 4096, 16, 16, 128, torch.bfloat16),
            (1, 1024, 4, 4, 128, torch.float16),
            (2, 2048, 8, 8, 128, torch.float16),
            # GVA: HV > H
            (1, 1024, 2, 8, 128, torch.bfloat16),
            (2, 2048, 4, 16, 128, torch.bfloat16),
        ]
    ],
)
def test_flash_qla_chunk(B, T, H, HV, D, dtype, monkeypatch):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5
    q, k, v, g, beta, h0 = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0))

    ref_o, ref_ht = _flash_qla_gold(q, k, v, g, beta, scale, h0.clone())
    do = torch.randn_like(ref_o)
    dht = torch.randn_like(ref_ht)
    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    tri_o, tri_ht = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ((tri_o * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad

    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)
    assert_close(" dq", ref_dq, tri_dq, _FLASH_QLA_RTOL)
    assert_close(" dk", ref_dk, tri_dk, _FLASH_QLA_RTOL)
    assert_close(" dv", ref_dv, tri_dv, _FLASH_QLA_RTOL)
    assert_close(" dg", ref_dg, tri_dg, 0.035)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.008)
    assert_close("dh0", ref_dh0, tri_dh0, _FLASH_QLA_RTOL)


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens"),
    [
        pytest.param(H, D, cu, id=f"H{H}-D{D}-cu{cu}")
        for (H, D, cu) in [
            (4, 128, [0, 256, 500, 1000]),
            (8, 128, [0, 100, 300, 1200, 2000]),
            (16, 128, [0, 101, 303, 1205, 3007, 4096]),
        ]
    ],
)
def test_flash_qla_chunk_varlen(H, D, cu_seqlens, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float32, device=device))
    beta = torch.randn(1, T, H, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5
    q, k, v, g, beta, h0 = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0))
    do = torch.randn(1, T, H, D, dtype=dtype, device=device)
    dht = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    tri_o, tri_ht = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((tri_o * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    ref_parts = []
    ref_ht_parts = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=F.normalize(q[:, s:e].clone(), p=2, dim=-1),
            k=F.normalize(k[:, s:e].clone(), p=2, dim=-1),
            v=v[:, s:e].clone(),
            g=g[:, s:e].clone(),
            beta=beta[:, s:e].clone(),
            scale=scale,
            initial_state=h0[i].clone(),
            output_final_state=True,
        )
        ref_parts.append(ref_i)
        ref_ht_parts.append(ref_ht_i)
    ref_o = torch.cat(ref_parts, 1)
    ref_ht = torch.cat(ref_ht_parts, 0)

    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad

    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)
    assert_close(" dq", ref_dq, tri_dq, _FLASH_QLA_RTOL)
    assert_close(" dk", ref_dk, tri_dk, _FLASH_QLA_RTOL)
    assert_close(" dv", ref_dv, tri_dv, _FLASH_QLA_RTOL)
    assert_close(" dg", ref_dg, tri_dg, 0.035)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.008)
    assert_close("dh0", ref_dh0, tri_dh0, _FLASH_QLA_RTOL)


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("B", "T", "H", "D"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}".format(*test))
        for test in [
            (1, 1024, 4, 128),
            (2, 2048, 8, 128),
        ]
    ],
)
def test_flash_qla_chunk_state_v_first(B, T, H, D, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, H, dtype=torch.float32, device=device).sigmoid()
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    scale = D ** -0.5
    q, k, v, g, beta, h0_kv, h0_vk = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0_kv, h0_vk))

    tri_vk, tri_ht_vk = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )
    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()
    ((tri_vk * do).sum() + (tri_ht_vk * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_vk.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0_vk.grad = None

    ref_kv, ref_ht_kv = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
    )
    ((ref_kv * do).sum() + (ref_ht_kv * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_kv.grad

    assert_close("  o", ref_kv, tri_vk, 0.0)
    assert_close(" ht", ref_ht_kv, tri_ht_vk.transpose(-1, -2), 0.0)
    assert_close(" dq", ref_dq, tri_dq, 0.0)
    assert_close(" dk", ref_dk, tri_dk, 0.0)
    assert_close(" dv", ref_dv, tri_dv, 0.0)
    assert_close(" dg", ref_dg, tri_dg, 0.0)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.0)
    assert_close("dh0", ref_dh0, tri_dh0.transpose(-1, -2), 0.0)


# ---------------------------------------------------------------------------
# FlashQLA verifier rejection tests
# ---------------------------------------------------------------------------

def test_flash_qla_verifier_rejects(monkeypatch):
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    passed, reason = be.chunk_gated_delta_rule_verifier(
        q=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        k=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        v=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        g=torch.empty(1, 64, 4),
        beta=torch.empty(1, 64, 4),
    )
    assert not passed and "SM90, SM100/SM103 or SM120" in reason

    # exercise the remaining branches independently of the actual hardware
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)

    dtype = torch.bfloat16
    q128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    k128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    v128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    g = torch.empty(1, 64, 4)
    beta = torch.empty(1, 64, 4)

    q64 = torch.empty(1, 64, 4, 64, dtype=dtype)
    v64 = torch.empty(1, 64, 4, 64, dtype=dtype)

    ok_kwargs = dict(q=q128, k=k128, v=v128, g=g, beta=beta)

    passed, reason = be.chunk_gated_delta_rule_verifier(q=q64, k=q64, v=v128, g=g, beta=beta)
    assert not passed and "K=128" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(q=q128, k=k128, v=v64, g=g, beta=beta)
    assert not passed and "V=128" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, use_gate_in_kernel=True)
    assert not passed and "use_gate_in_kernel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, use_beta_sigmoid_in_kernel=True)
    assert not passed and "use_beta_sigmoid_in_kernel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, allow_neg_eigval=True)
    assert not passed and "allow_neg_eigval" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, transpose_state_layout=True)
    assert not passed and "transpose_state_layout" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, cp_context=object())
    assert not passed and "context parallel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs)
    assert passed and reason is None


def _sm120_verifier_kwargs(requires_grad: bool):
    dtype = torch.bfloat16
    q, k, v = (torch.empty(1, 64, 4, 128, dtype=dtype).requires_grad_(requires_grad) for _ in range(3))
    g = torch.empty(1, 64, 4).requires_grad_(requires_grad)
    beta = torch.empty(1, 64, 4).requires_grad_(requires_grad)
    return dict(q=q, k=k, v=v, g=g, beta=beta)


def test_flash_qla_verifier_sm120_accepts_forward(monkeypatch):
    """SM120 has a forward kernel: grad-free calls must dispatch to FlashQLA."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)

    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=False))
    assert passed and reason is None

    # frozen model under no_grad: inputs may still carry requires_grad
    grad_kwargs = _sm120_verifier_kwargs(requires_grad=True)
    with torch.no_grad():
        passed, reason = be.chunk_gated_delta_rule_verifier(**grad_kwargs)
    assert passed and reason is None

    # an initial state that requires grad is enough to force the Triton path
    passed, reason = be.chunk_gated_delta_rule_verifier(
        **_sm120_verifier_kwargs(requires_grad=False),
        initial_state=torch.empty(1, 4, 128, 128).requires_grad_(True),
    )
    assert not passed and "forward pass only" in reason


def test_flash_qla_verifier_sm120_rejects_backward(monkeypatch):
    """SM120 has no backward kernel: trainable calls must fall back to Triton."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)

    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=True))
    assert not passed and "forward pass only" in reason

    # SM90/SM100 keep dispatching trainable calls
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=True))
    assert passed and reason is None


def test_flash_qla_verifier_sm120_rejects_float16(monkeypatch):
    """FlashQLA's blackwell_sm120 forward kernel fails to compile for float16."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    fp16 = {
        k: (v.half() if v.dtype == torch.bfloat16 else v)
        for k, v in _sm120_verifier_kwargs(requires_grad=False).items()
    }

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**fp16)
    assert not passed and "float16" in reason

    # float16 still dispatches on SM90/SM100
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**fp16)
    assert passed and reason is None


@pytest.mark.skipif(not IS_NVIDIA_SM120, reason="only meaningful where the SM120 flag is set")
def test_flash_qla_sm120_flag_is_exact_capability():
    """FlashQLA matches the '12.0' target string exactly and raises ValueError at import on 12.1
    (GB10), so widening this flag to major == 12 would turn a Triton fallback into a hard error."""
    assert torch.cuda.get_device_capability() == (12, 0)


@_SKIP_FLASH_QLA_FWD
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-{}".format(*test))
        for test in [
            (1, 1024, 4, 4, 128, torch.bfloat16),
            (2, 2048, 8, 8, 128, torch.bfloat16),
            (1, 1024, 4, 4, 128, torch.float16),
            # GVA: HV > H
            (1, 1024, 2, 8, 128, torch.bfloat16),
        ]
    ],
)
def test_flash_qla_chunk_forward_only(B, T, H, HV, D, dtype, monkeypatch):
    """Inference-shaped forward parity — the only path FlashQLA supports on SM120."""
    if IS_NVIDIA_SM120 and dtype == torch.float16:
        pytest.skip(reason="FlashQLA's SM120 forward kernel does not compile for float16")
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    with torch.no_grad():
        ref_o, ref_ht = _flash_qla_gold(q, k, v, g, beta, scale, h0)
        tri_o, tri_ht = _flash_qla_run(
            monkeypatch,
            q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
            scale=scale,
            initial_state=h0.clone(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    assert tri_o.shape == (B, T, HV, D)
    assert tri_ht.shape == h0.shape
    assert torch.isfinite(tri_o).all() and torch.isfinite(tri_ht).all()
    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)


@pytest.fixture
def ppu_gdn(monkeypatch):
    from fla import backends
    from fla.ops.gated_delta_rule.backends.ppu import PPUGDNBackend

    if backends._DISPATCH_DISABLED:
        pytest.skip('dispatch was disabled before the entry points were imported')
    if not PPUGDNBackend.is_available() or not torch.cuda.is_available():
        pytest.skip('requires PPU Gluon support')
    if 'M890P' not in torch.cuda.get_device_name():
        pytest.skip('requires M890P')
    monkeypatch.setenv('FLA_PPU_GDN', '1')
    monkeypatch.setenv('PPU_ENABLE_FP32_MMA', '1')
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _ppu_inputs(B, T, distribution, HV=48):
    if distribution == 'strong':
        q = torch.rand(B, T, 16, 128, device=device, dtype=torch.bfloat16)
        k = torch.rand_like(q)
        v = torch.rand(B, T, HV, 128, device=device, dtype=torch.bfloat16)
        g = F.logsigmoid(torch.rand(B, T, HV, device=device))
        beta = torch.rand_like(g).sigmoid()
    else:
        q = torch.randn(B, T, 16, 128, device=device, dtype=torch.bfloat16) * 0.1
        k = torch.randn_like(q) * 0.1
        v = torch.randn(B, T, HV, 128, device=device, dtype=torch.bfloat16) * 0.1
        g = F.logsigmoid(torch.randn(B, T, HV, device=device)) / 16
        g[:, :, torch.randperm(HV, device=device)[:HV // 4]] = 0
        beta = torch.randn_like(g).sigmoid()
    return tuple(x.requires_grad_() for x in (q, k, v, g, beta))


def _ppu_reference(inputs, h0, final=True, scale=None):
    q, k, v, g, beta = inputs
    group_size = v.shape[2] // q.shape[2]
    return naive_recurrent_gated_delta_rule(
        q=F.normalize(q.float(), p=2, dim=-1).bfloat16().repeat_interleave(group_size, dim=2),
        k=F.normalize(k.float(), p=2, dim=-1).bfloat16().repeat_interleave(group_size, dim=2),
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=final,
        scale=scale,
    )


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize(
    ('B', 'T', 'distribution', 'seed', 'zero_state'),
    [
        pytest.param(B, T, distribution, seed, zero, id=f'B{B}-T{T}-{distribution}-seed{seed}-zero{zero}')
        for B, T, zero in [(1, T, False) for T in (1, 17, 31, 33, 65, 128)] + [(2, 17, False), (2, 33, False)]
        for distribution in ('strong', 'weak')
        for seed in (0, 42)
    ] + [
        pytest.param(1, T, 'strong', 42, True, id=f'B1-T{T}-zero-state')
        for T in (1, 33)
    ],
)
def test_chunk_ppu(ppu_gdn, HV, B, T, distribution, seed, zero_state):
    torch.manual_seed(seed)
    inputs = _ppu_inputs(B, T, distribution, HV)
    h0 = (torch.randn(B, HV, 128, 128, device=device) * (0.0 if zero_state else 0.02)).requires_grad_()
    actual = chunk_gated_delta_rule(*inputs, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    do, dht = torch.randn_like(actual[0]), torch.randn_like(h0)
    grads = torch.autograd.grad(actual, (*inputs, h0), (do, dht))
    cpu = tuple(x.detach().cpu().requires_grad_() for x in inputs)
    cpu_h0 = h0.detach().cpu().requires_grad_()
    expected = _ppu_reference(cpu, cpu_h0)
    references = torch.autograd.grad(expected, (*cpu, cpu_h0), (do.cpu(), dht.cpu()))
    for name, ref, actual_tensor in zip(('o', 'ht'), expected, actual):
        assert torch.isfinite(actual_tensor).all()
        assert_close(name, ref, actual_tensor.float().cpu(), 0.005)
    for name, ref, actual_tensor, tolerance in zip(
        ('dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0'), references, grads, (0.008, 0.008, 0.008, 0.02, 0.02, 0.008),
    ):
        assert torch.isfinite(actual_tensor).all()
        assert_close(name, ref, actual_tensor.float().cpu(), tolerance)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize(
    ('has_state', 'final', 'h0_grad_only'),
    [
        pytest.param(False, False, False, id='no-state-no-final'),
        pytest.param(False, True, False, id='no-state-final'),
        pytest.param(True, False, False, id='state-no-final'),
        pytest.param(True, True, True, id='only-initial-state-grad'),
    ],
)
def test_chunk_ppu_optional_state(ppu_gdn, HV, has_state, final, h0_grad_only):
    torch.manual_seed(42)
    inputs = _ppu_inputs(1, 33, 'strong', HV)
    if h0_grad_only:
        inputs = tuple(x.detach() for x in inputs)
    h0 = (torch.randn(1, HV, 128, 128, device=device) * 0.02).requires_grad_() if has_state else None
    actual = chunk_gated_delta_rule(
        *inputs, scale=0.125, initial_state=h0, output_final_state=final, use_qk_l2norm_in_kernel=True,
    )
    do = torch.randn_like(actual[0])
    dht = torch.randn(1, HV, 128, 128, device=device) if final else None
    variables = (h0,) if h0_grad_only else inputs + (() if h0 is None else (h0,))
    grads = torch.autograd.grad(actual if final else actual[:1], variables, (do, dht) if final else (do,))
    cpu = tuple(x.detach().cpu().requires_grad_(not h0_grad_only) for x in inputs)
    cpu_h0 = h0.detach().cpu().requires_grad_() if has_state else None
    expected = _ppu_reference(cpu, cpu_h0, final=final, scale=0.125)
    cpu_variables = (cpu_h0,) if h0_grad_only else cpu + (() if cpu_h0 is None else (cpu_h0,))
    references = torch.autograd.grad(
        expected if final else expected[:1], cpu_variables, (do.cpu(), dht.cpu()) if final else (do.cpu(),),
    )
    assert_close('o', expected[0], actual[0].float().cpu(), 0.005)
    if final:
        assert_close('ht', expected[1], actual[1].cpu(), 0.005)
    else:
        assert actual[1] is None
    names = ('dh0',) if h0_grad_only else ('dq', 'dk', 'dv', 'dg', 'dbeta') + (() if h0 is None else ('dh0',))
    for name, ref, actual_grad in zip(names, references, grads):
        assert torch.isfinite(actual_grad).all()
        assert_close(name, ref, actual_grad.float().cpu(), 0.02 if name in ('dg', 'dbeta') else 0.008)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('T', [1, 33, 64])
def test_chunk_ppu_final_state_loss(ppu_gdn, HV, T):
    torch.manual_seed(42)
    inputs = _ppu_inputs(1, T, 'weak', HV)
    h0 = (torch.randn(1, HV, 128, 128, device=device) * 0.02).requires_grad_()
    _, ht = chunk_gated_delta_rule(*inputs, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    dht = torch.randn_like(ht)
    dq, *grads = torch.autograd.grad(ht, (*inputs, h0), dht)

    cpu = tuple(x.detach().cpu().requires_grad_() for x in inputs)
    cpu_h0 = h0.detach().cpu().requires_grad_()
    _, ref_ht = _ppu_reference(cpu, cpu_h0)
    # The recurrence uses Q only to read out token outputs, so a state-only loss has zero dQ.
    assert torch.count_nonzero(dq) == 0
    references = torch.autograd.grad(ref_ht, (*cpu[1:], cpu_h0), dht.cpu())
    assert_close('ht', ref_ht, ht.cpu(), 0.005)
    for name, ref, grad in zip(('dk', 'dv', 'dg', 'dbeta', 'dh0'), references, grads, strict=True):
        assert torch.isfinite(grad).all()
        assert_close(name, ref, grad.float().cpu(), 0.02 if name in ('dg', 'dbeta') else 0.008)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('T', [67, 1024, 1025])
def test_chunk_ppu_backward_graph(ppu_gdn, HV, T):
    torch.manual_seed(42)
    inputs = _ppu_inputs(1, T, 'weak', HV)
    h0 = (torch.randn(1, HV, 128, 128, device=device) * 0.02).requires_grad_()
    do, dht = torch.randn_like(inputs[2]), torch.randn_like(h0)

    def run():
        out, ht = chunk_gated_delta_rule(
            *inputs, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        grads = torch.autograd.grad((out, ht), (*inputs, h0), (do, dht))
        return out.detach(), ht.detach(), *grads

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()

    # Change both scans' inputs in place so stale state or gradients cannot pass on replay.
    for _ in range(2):
        with torch.no_grad():
            inputs[2].normal_(std=0.1)
            h0.normal_(std=0.02)
            do.normal_()
            dht.normal_()
        expected = run()
        graph.replay()
        for actual, ref in zip(captured, expected, strict=True):
            assert torch.isfinite(actual).all()
            assert torch.equal(actual, ref)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('T', [1024, 8192, 32768], ids=lambda T: f'T{T}')
@pytest.mark.parametrize('distribution', ['strong', 'weak'])
def test_chunk_ppu_inference(ppu_gdn, HV, T, distribution):
    torch.manual_seed(42)
    with torch.no_grad():
        inputs = _ppu_inputs(1, T, distribution, HV)
        h0 = torch.randn(1, HV, 128, 128, device=device) * 0.02
        actual = chunk_gated_delta_rule(*inputs, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
        expected = _ppu_reference(tuple(x.cpu() for x in inputs), h0.cpu())
        for name, ref, actual_tensor in zip(('o', 'ht'), expected, actual):
            assert torch.isfinite(actual_tensor).all()
            assert_close(name, ref, actual_tensor.float().cpu(), 0.005)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('num_warps', [4, 8], ids=lambda num_warps: f'warps{num_warps}')
def test_chunk_ppu_preprocess(ppu_gdn, HV, num_warps):
    from fla.ops.gated_delta_rule.backends.ppu.preprocess import _preprocess_kernel

    torch.manual_seed(42)
    q, k, _, g, _ = _ppu_inputs(2, 65, 'weak', HV)
    qn, kn = torch.empty_like(q), torch.empty_like(k)
    qr = torch.empty(q.shape[:-1], device=device, dtype=torch.float32)
    kr, gp = torch.empty_like(qr), torch.empty_like(g)
    _preprocess_kernel.fn[(3, 32)](
        q=q, k=k, g=g, qn=qn, kn=kn, qr=qr, kr=kr, gp=gp, T=65, H=16, HV=HV,
        num_warps=num_warps, num_stages=2,
    )
    for source, normalized, inverse in ((q, qn, qr), (k, kn, kr)):
        values = source.detach().float().cpu()
        expected_inverse = (values.square().sum(-1) + 1e-6).rsqrt()
        torch.testing.assert_close(inverse.cpu(), expected_inverse, rtol=1e-6, atol=1e-6)
        assert_close('normalized', (values * expected_inverse[..., None]).bfloat16(), normalized.cpu(), 0.005)
    expected_g = torch.cat([g.detach().cpu()[:, start:start + 32].cumsum(1) for start in range(0, 65, 32)], 1)
    torch.testing.assert_close(gp.cpu(), expected_g * 1.4426950408889634, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize(
    ('dtype', 'has_state', 'final', 'state_v_first'),
    [
        (torch.int32, True, True, False),
        (torch.int64, True, True, True),
        (torch.int64, False, True, False),
        (torch.int32, True, False, True),
        (torch.int32, False, False, False),
    ],
)
@torch.no_grad()
def test_chunk_ppu_packed(ppu_gdn, HV, monkeypatch, dtype, has_state, final, state_v_first):
    from fla.ops.gated_delta_rule.backends.ppu import chunk as ppu

    torch.manual_seed(42)
    offsets = [0, 0, 1, 32, 32, 64, 97, 162, 162]
    cpu = torch.tensor(offsets, dtype=dtype)
    x = _ppu_inputs(1, offsets[-1], 'weak', HV)
    h = torch.randn(len(offsets) - 1, HV, 128, 128, device=device) * 0.02 if has_state else None
    original = h.clone() if has_state else None
    calls = []
    forward = ppu._forward

    def track(*args, **kwargs):
        calls.append(kwargs.get('cu_seqlens'))
        return forward(*args, **kwargs)

    monkeypatch.setattr(ppu, '_forward', track)
    cu = cpu.to(device)
    o, ht = chunk_gated_delta_rule(
        *x,
        scale=0.125,
        initial_state=h,
        output_final_state=final,
        use_qk_l2norm_in_kernel=True,
        state_v_first=state_v_first,
        cu_seqlens=cu,
        cu_seqlens_cpu=cpu,
    )
    assert len(calls) == 1 and calls[0] is cu
    assert (ht is not None) == final
    if has_state:
        assert torch.equal(h, original)
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            if final:
                assert torch.equal(ht[i], h[i] if has_state else torch.zeros_like(ht[i]))
            continue
        h0 = h[i:i+1] if has_state else None
        if has_state and state_v_first:
            h0 = h0.transpose(-1, -2).contiguous()
        ref, ref_ht = chunk_gated_delta_rule(
            *(t[:, start:end] for t in x),
            scale=0.125,
            initial_state=h0,
            output_final_state=final,
            use_qk_l2norm_in_kernel=True,
        )
        assert torch.equal(o[:, start:end], ref)
        if final:
            assert torch.equal(ht[i:i+1], ref_ht.transpose(-1, -2) if state_v_first else ref_ht)


@pytest.mark.parametrize('HV', [32, 48])
def test_chunk_ppu_packed_backward_fallback(ppu_gdn, HV, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu import chunk as ppu

    torch.manual_seed(42)
    x = _ppu_inputs(1, 67, 'weak', HV)
    h = (torch.randn(2, HV, 128, 128, device=device) * 0.02).requires_grad_()
    cu = torch.tensor([0, 33, 67], device=device, dtype=torch.int32)
    monkeypatch.setattr(ppu, '_forward', lambda *a, **kw: pytest.fail('packed training requires the portable backward'))
    do, dh = torch.randn_like(x[2]), torch.randn_like(h)

    def run(enabled):
        monkeypatch.setenv('FLA_PPU_GDN', enabled)
        y = chunk_gated_delta_rule(
            *x, initial_state=h, output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
        )
        return (*y, *torch.autograd.grad(y, (*x, h), (do, dh)))

    for actual, expected in zip(run('1'), run('0')):
        assert torch.isfinite(actual).all()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize(('state_v_first', 'single_token'), [(True, True), (True, False), (False, False)])
@torch.no_grad()
def test_chunk_ppu_indexed_graph(ppu_gdn, HV, state_v_first, single_token):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace, prefill_inplace

    torch.manual_seed(42)
    x = _ppu_inputs(1, 70, 'strong', HV)
    n = 3 if single_token else 7
    mixed = torch.randn(1, n, 32 + HV, 128, device=device, dtype=torch.bfloat16)
    q, k, v = mixed.split([16, 16, HV], dim=2)
    g, beta = [torch.randn(1, n, HV, device=device, dtype=q.dtype) for _ in range(2)]
    A_log = torch.randn(HV, device=device)
    bias = torch.randn(HV, device=device, dtype=q.dtype)
    initial = torch.randn(7, HV, 128, 128, device=device) * 0.02
    pool = initial.clone()
    slots = torch.tensor([5, 3, 0, 6], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 33, 33, 34, 70], device=device, dtype=torch.int64)
    dec = torch.tensor([0, 1, 1, 2, n], device=device, dtype=torch.int32)

    def run():
        pre = prefill_inplace(*x, pool, slots, cu, state_v_first=state_v_first)
        out = decode_inplace(
            q, k, v, g, beta, A_log, bias, pool, slots, dec,
            state_v_first=state_v_first, single_token=single_token,
        )
        return pre, out

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    version = pool._version
    with torch.cuda.stream(stream):
        run()
    assert pool._version == version + 2
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        pre, out = run()
    for step in range(2):
        if step:
            slots.copy_(torch.tensor([6, 1, 2, 5], device=device))
            cu.copy_(torch.tensor([0, 0, 1, 66, 70], device=device))
            dec.copy_(torch.tensor([0, 0, 1, 2, n], device=device))
        pool.copy_(initial)
        graph.replay()
        ref_pre, state = chunk_gated_delta_rule(
            *x,
            initial_state=initial[slots.long()],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            state_v_first=state_v_first,
            cu_seqlens=cu,
        )
        ref_out, ht = fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=A_log,
            dt_bias=bias,
            state_v_first=state_v_first,
            cu_seqlens=dec,
        )
        expected = initial.clone()
        expected[slots.long()] = ht
        assert torch.equal(pre, ref_pre)
        assert torch.equal(out, ref_out)
        assert torch.equal(pool, expected)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('gate_dtype', [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_chunk_ppu_indexed_multistep(ppu_gdn, HV, gate_dtype):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace

    torch.manual_seed(42)
    mixed = torch.randn(1, 31, 32 + HV, 128, device=device, dtype=torch.bfloat16)
    q, k, v = mixed.split([16, 16, HV], dim=2)
    g, beta = [torch.randn(1, 31, HV, device=device, dtype=gate_dtype) for _ in range(2)]
    A_log = torch.randn(HV, device=device)
    bias = torch.randn(HV, device=device, dtype=gate_dtype)
    initial = torch.randn(9, HV, 128, 128, device=device) * 0.02
    pool = initial.clone()
    slots = torch.tensor([7, -1, 3, 0, 8], device=device, dtype=torch.int64)
    cu = torch.tensor([0, 1, 1, 3, 11, 28], device=device, dtype=torch.int64)
    version = pool._version
    output = decode_inplace(q, k, v, g, beta, A_log, bias, pool, slots, cu, scale=0.125)
    assert pool._version == version + 1
    # Drop the idle request and the three spare graph rows for the packed reference.
    selected = slots[slots >= 0]
    ref, ht = fused_recurrent_gated_delta_rule(
        q=q[:, :28],
        k=k[:, :28],
        v=v[:, :28],
        g=g[:, :28],
        beta=beta[:, :28],
        initial_state=initial[selected],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        A_log=A_log,
        dt_bias=bias,
        scale=0.125,
        state_v_first=True,
        cu_seqlens=torch.tensor([0, 1, 3, 11, 28], device=device, dtype=cu.dtype),
    )
    expected = initial.clone()
    expected[selected] = ht
    assert torch.equal(output[:, :28], ref)
    assert not torch.count_nonzero(output[:, 28:])
    assert torch.equal(pool, expected)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize(
    ('requests', 'capacity', 'dtype', 'state_v_first', 'pool_offset'),
    [
        (1, 1, torch.int32, True, 0),
        (1, 1, torch.int64, False, 0),
        (16, 7, torch.int64, False, 0),
        (16, 16, torch.int32, True, 0),
        (32, 32, torch.int32, True, 0),
        (33, 31, torch.int32, True, 1),
        (64, 64, torch.int32, True, 0),
        (65, 8, torch.int64, True, 0),
        (128, 128, torch.int64, True, 0),
        (129, 129, torch.int32, False, 0),
        (512, 17, torch.int64, True, 0),
    ],
)
@torch.no_grad()
def test_chunk_ppu_scattered_decode_graph(ppu_gdn, HV, requests, capacity, dtype, state_v_first, pool_offset):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace

    torch.manual_seed(42)
    q, k, v, g, beta = _ppu_inputs(1, capacity, 'strong', HV)
    A_log = torch.randn(HV, device=device)
    bias = torch.randn(HV, device=device)
    initial = torch.randn(37, HV, 128, 128, device=device) * 0.02
    # A contiguous FP32 pool can still start at a non-vector-aligned address.
    pool = initial.new_empty(initial.numel() + pool_offset)[pool_offset:].view_as(initial)
    pool.copy_(initial)
    slots = torch.full((requests,), -1, device=device, dtype=dtype)
    cu = torch.zeros(requests + 1, device=device, dtype=dtype)

    def run():
        return decode_inplace(
            q, k, v, g, beta, A_log, bias, pool, slots, cu, state_v_first=state_v_first, single_token=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = run()
    counts = (min(capacity, len(pool)), min(capacity // 2, len(pool)), 1, 0)
    for count in dict.fromkeys(counts):
        rows = torch.randperm(requests, device=device)[:count].sort().values
        selected = torch.randperm(len(pool), device=device)[:count]
        slots.fill_(-1)
        slots[rows] = selected.to(dtype)
        cu[1:] = (slots >= 0).cumsum(0)
        pool.copy_(initial)
        graph.replay()
        expected = initial.clone()
        if count:
            ref, ht = fused_recurrent_gated_delta_rule(
                q=q[:, :count],
                k=k[:, :count],
                v=v[:, :count],
                g=g[:, :count],
                beta=beta[:, :count],
                initial_state=initial[selected],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                A_log=A_log,
                dt_bias=bias,
                state_v_first=state_v_first,
                cu_seqlens=torch.arange(count + 1, device=device, dtype=dtype),
            )
            assert torch.equal(output[:, :count], ref)
            expected[selected] = ht
        assert not torch.count_nonzero(output[:, count:])
        assert torch.equal(pool, expected)


@pytest.mark.parametrize('HV', [16, 40, 64])
@torch.no_grad()
def test_chunk_ppu_indexed_unsupported_value_heads(ppu_gdn, HV):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace, prefill_inplace

    x = _ppu_inputs(1, 1, 'strong', HV)
    state = torch.zeros(1, HV, 128, 128, device=device)
    slots = torch.tensor([0], device=device)
    cu = torch.tensor([0, 1], device=device)
    with pytest.raises(ValueError, match='expected H'):
        prefill_inplace(*x, state, slots, cu)
    with pytest.raises(ValueError, match='expected H'):
        decode_inplace(*x, torch.zeros(HV, device=device), torch.zeros(HV, device=device), state, slots, cu)
    assert not torch.count_nonzero(state)


@torch.no_grad()
def test_chunk_ppu_cache_validation(ppu_gdn):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace, prefill_inplace

    torch.manual_seed(42)
    x = _ppu_inputs(1, 3, 'strong')
    state = torch.randn(2, 48, 128, 128, device=device)
    initial = state.clone()
    cu = torch.tensor([0, 1, 3], device=device, dtype=torch.int32)
    for indices in ([0, 0], [-1, 1], [0, 2]):
        with pytest.raises(ValueError, match='indices'):
            prefill_inplace(*x, state, torch.tensor(indices, device=device), cu)
    slots = torch.tensor([1, 0], device=device)
    with pytest.raises(ValueError, match='overlap'):
        prefill_inplace(*x[:3], state.flatten()[:x[3].numel()].view_as(x[3]), x[4], state, slots, cu)
    with pytest.raises(ValueError, match='overlap'):
        decode_inplace(*x, state.flatten()[:48], torch.zeros(48, device=device), state, slots, cu)
    for offsets in ([1, 2, 3], [0, 3, 2], [0, 1, 4]):
        bad_cu = torch.tensor(offsets, device=device)
        with pytest.raises(ValueError, match='offsets'):
            prefill_inplace(*x, state, slots, bad_cu)
        with pytest.raises(ValueError, match='offsets'):
            chunk_gated_delta_rule(*x, initial_state=state, cu_seqlens=bad_cu, use_qk_l2norm_in_kernel=True)
    # The first and last active rows use different validation programs but share one slot.
    sparse_cu = torch.tensor([0] + [1] * 128 + [3], device=device)
    sparse_slots = torch.tensor([0] + [-1] * 127 + [0], device=device)
    with pytest.raises(ValueError, match='indices'):
        prefill_inplace(*x, state, sparse_slots, sparse_cu)
    with pytest.raises(ValueError, match='step bound'):
        decode_inplace(*x, torch.zeros(48, device=device), torch.zeros(48, device=device), state, slots, cu, single_token=True)
    for n in (64, 65, 129):
        offsets = torch.tensor([0] + [1] * (n - 1) + [2], device=device)
        shared = torch.tensor([1] + [-1] * (n - 2) + [1], device=device)
        with pytest.raises(ValueError, match='indices'):
            decode_inplace(
                *x, torch.zeros(48, device=device), torch.zeros(48, device=device), state, shared, offsets, single_token=True,
            )
    empty = torch.zeros_like(cu)
    out = prefill_inplace(*x, state, torch.full_like(slots, -1), empty)
    assert not torch.count_nonzero(out)
    assert torch.equal(state, initial)


@pytest.mark.parametrize('HV', [32, 48])
@torch.inference_mode()
def test_chunk_ppu_large_dense_batch(ppu_gdn, HV):
    torch.manual_seed(42)
    limit = 65535 // HV
    x = _ppu_inputs(limit + 1, 1, 'weak', HV)
    rows = [0, limit - 1, limit]
    expected, _ = chunk_gated_delta_rule(*(t[rows] for t in x), use_qk_l2norm_in_kernel=True)
    output, ht = chunk_gated_delta_rule(*x, use_qk_l2norm_in_kernel=True)
    assert ht is None
    assert torch.equal(output[rows], expected)


@pytest.mark.parametrize(('sequences', 'dtype'), [(1365, torch.int32), (1366, torch.int64), (2048, torch.int32)])
@torch.inference_mode()
def test_chunk_ppu_large_packed_batch(ppu_gdn, sequences, dtype):
    from fla.ops.gated_delta_rule.backends.ppu.inference import prefill_inplace

    # 1,366 requests × 48 heads exceed the grid-Y limit of 65,535.
    torch.manual_seed(42)
    x = _ppu_inputs(3, 33, 'weak')
    state = torch.randn(3, 48, 128, 128, device=device) * 0.02
    expected, ht = chunk_gated_delta_rule(
        *x, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    active = [0, sequences // 2, sequences - 1]
    slots = torch.full((sequences,), -1, device=device, dtype=dtype)
    slots[active] = torch.arange(3, device=device, dtype=dtype)
    lengths = torch.zeros(sequences + 1, device=device, dtype=dtype)
    lengths[[i + 1 for i in active]] = 33
    cu = lengths.cumsum(0, dtype=dtype)
    packed = tuple(t.flatten(0, 1).unsqueeze(0) for t in x)
    output = prefill_inplace(*packed, state, slots, cu, state_v_first=False)
    assert torch.equal(output.view_as(expected), expected)
    assert torch.equal(state, ht)


@pytest.mark.parametrize('HV', [32, 48])
@torch.no_grad()
def test_chunk_ppu_packed_graph(ppu_gdn, HV):
    torch.manual_seed(42)
    x = _ppu_inputs(1, 67, 'weak', HV)
    state = torch.randn(2, HV, 128, 128, device=device) * 0.02
    h0_v_first = state.transpose(-1, -2).contiguous()
    cu = torch.tensor([0, 32, 67], device=device, dtype=torch.int32)

    def run():
        return chunk_gated_delta_rule(
            *x, initial_state=state, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, final = run()
    for offsets in ([0, 32, 67], [0, 0, 33], [0, 0, 0]):
        cu.copy_(torch.tensor(offsets, device=device))
        graph.replay()
        expected, ht = run()
        assert torch.equal(output, expected)
        assert torch.equal(final, ht)
        # Cross-check the key-first store against the independent value-first layout.
        _, ht_v_first = chunk_gated_delta_rule(
            *x, initial_state=h0_v_first, output_final_state=True, state_v_first=True,
            cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
        )
        assert torch.equal(final, ht_v_first.transpose(-1, -2))
        assert not torch.count_nonzero(output[:, offsets[-1]:])
        if not offsets[-1]:
            assert torch.equal(final, state)


@pytest.mark.parametrize('HV', [32, 48])
@pytest.mark.parametrize('sequences', [1, 31, 32, 33, 128, 255, 256, 257])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_chunk_ppu_packed_plan(ppu_gdn, HV, sequences, dtype):
    from fla.ops.gated_delta_rule.backends.ppu.preprocess import prepare_packed

    lengths = [0 if i % 3 == 0 else i % 35 + 1 for i in range(sequences)]
    lengths[0] = 4097 if sequences == 1 else 33
    total = sum(lengths)
    capacity = (total + 47 + 31) // 32 + sequences - 1
    cu = torch.tensor([0, *lengths], device=device).cumsum(0, dtype=dtype)
    output = torch.full((1, total + 47, HV, 128), 1, dtype=torch.bfloat16, device=device)
    indices, offsets = prepare_packed(cu, output, capacity)
    expected = [(i, j) for i, n in enumerate(lengths) for j in range((n + 31) // 32)]
    assert torch.equal(indices[:len(expected)].cpu(), torch.tensor(expected))
    assert (indices[len(expected):, 0] == -1).all()
    counts = [(n + 31) // 32 for n in lengths]
    assert torch.equal(offsets[:sequences].cpu(), torch.tensor([0, *counts[:-1]]).cumsum(0))
    assert not torch.count_nonzero(output[:, total:])
    if sequences <= 256:
        assert (output[:, :total] == 1).all()


@pytest.mark.parametrize('group_size', [2, 3])
@pytest.mark.parametrize(('H', 'N', 'width'), [(16, 32, 4), (8, 64, 4), (4, 32, 2), (4, 64, 4), (2, 17, 8)])
def test_chunk_ppu_indexed_verify(ppu_gdn, group_size, H, N, width):
    _check_ppu_indexed_verify(group_size, H, N, width, torch.int64)


@torch.no_grad()
def _check_ppu_indexed_verify(group_size, H, N, width, slot_dtype):
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace

    torch.manual_seed(42)
    HV = H * group_size
    packed = torch.randn(1, N * width, H * 2 + HV, 128, device=device, dtype=torch.bfloat16)
    q, k, v = packed.split((H, H, HV), 2)
    gate = torch.randn(1, N * width, HV, device=device, dtype=torch.bfloat16)
    beta = torch.randn_like(gate)
    A_log = torch.randn(HV, device=device)
    bias = torch.randn(HV, device=device, dtype=gate.dtype)
    state = torch.randn(N + 5, HV, 128, 128, device=device) * 0.02
    initial = state.clone()
    slots = torch.randperm(N + 5, dtype=slot_dtype, device=device)[:N]
    cu = torch.arange(N + 1, dtype=torch.int32, device=device) * width
    scratch_ids = torch.randperm(N, device=device, dtype=torch.int32)
    scratch = state.new_full((N + 1, width, HV, 128, 128), -17)

    def run():
        return decode_inplace(
            q, k, v, gate, beta, A_log, bias, state, slots, cu,
            checkpoints=scratch, scratch_ids=scratch_ids,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = run()
    for _ in range(2):
        scratch.fill_(-17)
        graph.replay()
        assert torch.equal(state, initial)
        h = initial[slots]
        for i in range(width):
            qt, kt, vt, gt, bt = [x[:, i::width].reshape(N, 1, *x.shape[2:]).contiguous() for x in (q, k, v, gate, beta)]
            y, h = fused_recurrent_gated_delta_rule(
                q=qt, k=kt, v=vt, g=gt, beta=bt, A_log=A_log, dt_bias=bias, initial_state=h,
                state_v_first=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                use_qk_l2norm_in_kernel=True, output_final_state=True,
            )
            assert torch.equal(out[:, i::width], y.transpose(0, 1))
            assert torch.equal(scratch[scratch_ids.long(), i], h)
        assert (scratch[-1] == -17).all()
        slots.copy_(slots.roll(1))
        scratch_ids.copy_(scratch_ids.roll(-1))

    scratch.fill_(-17)
    with pytest.raises(ValueError, match='disjoint'):
        decode_inplace(
            q, k, v, gate, beta, A_log, bias, scratch.flatten(0, 1)[:len(state)], slots, cu,
            checkpoints=scratch, scratch_ids=scratch_ids,
        )
    for invalid in (scratch_ids[1].item(), -1, len(scratch)):
        scratch_ids[0] = invalid
        with pytest.raises(ValueError, match='indices'):
            run()
    scratch_ids.copy_(torch.arange(N, device=device))
    cu[-1] -= 1
    with pytest.raises(ValueError, match='offsets'):
        run()
    assert torch.equal(state, initial)
    assert (scratch == -17).all()


def _require_ppu_configs(monkeypatch, kernels):
    from fla.ops.utils import cache

    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.STRICT)
    monkeypatch.delenv('FLA_CONFIG_DIR', raising=False)
    monkeypatch.setattr(cache, 'get_gpu_info', lambda: 'ZW_M890P')
    tuners = [_unwrap_autotuner(kernel) for kernel in kernels]
    for tuner in tuners:
        monkeypatch.setattr(tuner, 'cache', {})
        monkeypatch.setattr(tuner, 'prune_configs', lambda _: pytest.fail('expected an exact M890P config'))
    return tuners


def test_chunk_ppu_verify_tuning(ppu_gdn, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu.decode import verify_kernel

    tuner, = _require_ppu_configs(monkeypatch, [verify_kernel])
    for requests, lanes in ((32, 8), (64, 16)):
        _check_ppu_indexed_verify(group_size=2, H=2, N=requests, width=4, slot_dtype=torch.int32)
        assert tuner.best_config.kwargs['LANES'] == lanes
    assert len(tuner.cache) == 2


@pytest.mark.parametrize('HV', [32, 48])
def test_chunk_ppu_tuning_hits(ppu_gdn, monkeypatch, HV):
    from fla.ops.gated_delta_rule.backends.ppu import chunk, preprocess
    from fla.ops.gated_delta_rule.backends.ppu.decode import verify_kernel
    from fla.ops.gated_delta_rule.backends.ppu.inference import decode_inplace

    kernels = (
        preprocess._preprocess_kernel, chunk._coefficients_kernel, chunk._state_kernel,
        chunk._reverse_kernel, chunk._wy_bwd_kernel, verify_kernel,
    )
    tuners = _require_ppu_configs(monkeypatch, kernels)

    torch.manual_seed(42)
    inputs = _ppu_inputs(1, 128, 'weak', HV)
    out, _ = chunk_gated_delta_rule(*inputs, use_qk_l2norm_in_kernel=True)
    torch.autograd.grad(out, inputs, torch.randn_like(out))
    with torch.no_grad():
        state = torch.randn(32, HV, 128, 128, device=device)
        original = state.clone()
        slots = torch.randperm(32, dtype=torch.int32, device=device)
        cu = torch.arange(33, dtype=torch.int32, device=device) * 4
        scratch = state.new_empty(32, 4, HV, 128, 128)
        decode_inplace(
            *inputs, torch.randn(HV, device=device), torch.randn(HV, device=device), state, slots, cu,
            checkpoints=scratch, scratch_ids=slots.clone(),
        )
        assert torch.equal(state, original)
    for tuner in tuners:
        assert len(tuner.cache) == 1
        key, config = next(iter(tuner.cache.items()))
        assert key[tuner.keys.index('HV')] == HV
        assert config in tuner.configs
        if tuner.kernel_name == '_state_kernel':
            assert config.kwargs['BV'] == (32 if HV == 32 else 64)


def test_chunk_ppu_tuning_miss(ppu_gdn, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu import chunk
    from fla.ops.gated_delta_rule.backends.ppu.inference import prefill_inplace
    from fla.ops.utils import cache

    tuner = _unwrap_autotuner(chunk._state_kernel)
    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.STRICT)
    monkeypatch.setattr(tuner, 'cache', {})
    monkeypatch.setattr(tuner, '_bench', lambda *a, **kw: pytest.fail('must not benchmark a live state pool'))
    torch.manual_seed(42)
    with torch.no_grad():
        inputs = _ppu_inputs(1, 33, 'weak', 32)
        slots = torch.tensor([2], device=device, dtype=torch.int32)
        cu = torch.tensor([0, 33], device=device, dtype=torch.int32)
        pool = torch.randn(3, 32, 128, 128, device=device) * 0.02
        initial = pool.clone()
        expected, final = _ppu_reference(tuple(x.cpu() for x in inputs), initial[2:].cpu())
        out = prefill_inplace(*inputs, pool, slots, cu, state_v_first=False)
        assert torch.equal(pool[:2], initial[:2])
        assert_close('o', expected, out.float().cpu(), 0.005)
        assert_close('ht', final, pool[2:].cpu(), 0.005)
        assert tuner.best_config == tuner.configs[0]


def test_chunk_ppu_invalid_cached_tile(ppu_gdn, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu.chunk import _state_kernel
    from fla.ops.utils import cache

    tuner = _unwrap_autotuner(_state_kernel)
    key = cache.AutotuneKey((1, 16, 32, False, False, False, False))
    monkeypatch.setattr(tuner, 'cache', {})
    monkeypatch.setattr(cache, 'load_cached_config', lambda *args: {
        'kwargs': {'BV': 96}, 'num_warps': 4, 'num_stages': 2, 'num_ctas': 1,
    })
    tuner.maybe_load_cached_config(key, {}, {})
    assert key.autotune_key not in tuner.cache


def test_chunk_ppu_tuning_capture(ppu_gdn, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu.chunk import _state_kernel
    from fla.ops.utils import cache

    tuner = _unwrap_autotuner(_state_kernel)
    key = cache.AutotuneKey((1, 16, 32, False, False, False, False))
    alternate = tuner.configs[1]
    monkeypatch.setattr(tuner, 'cache', {})
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    monkeypatch.setattr(cache, 'load_cached_config', lambda *args: {
        'kwargs': alternate.kwargs, 'num_warps': alternate.num_warps, 'num_stages': alternate.num_stages, 'num_ctas': 1,
    })
    tuner.maybe_load_cached_config(key, {}, {})
    assert tuner.cache[key.autotune_key] == alternate
    assert tuner.early_config_prune(tuner.configs, {}) == tuner.configs[:1]
