# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors


import inspect
from unittest.mock import Mock

import pytest
import torch

from fla import backends
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_wy_dqkg
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.utils.index import prepare_chunk_indices_static

pytestmark = pytest.mark.skipif(
    not backends.PPUBackend.is_available() or backends._DISPATCH_DISABLED,
    reason='requires PPU backend dispatch',
)


def _backend(entry):
    return backends._function_registries[inspect.unwrap(entry)]._backends['ppu']


def test_ppu_registration(monkeypatch):
    from fla.ops.common import chunk_delta_h, chunk_o

    assert chunk_delta_h.chunk_gated_delta_rule_fwd_h is chunk_gated_delta_rule_fwd_h
    assert chunk_o.chunk_fwd_o is chunk_fwd_o
    for entry in (chunk_gated_delta_rule_fwd_h, chunk_gated_delta_rule_bwd_dhu,
                  chunk_fwd_o, chunk_bwd_dv_local, chunk_gated_delta_rule_fwd_wy, chunk_gated_delta_rule_bwd_wy_dqkg):
        backend = _backend(entry)
        assert inspect.signature(entry) == inspect.signature(backend.implementation)
        assert inspect.signature(entry).parameters == inspect.signature(backend.verifier).parameters
        monkeypatch.setenv('FLA_PPU', '0')
        assert not backend.is_enabled()
        monkeypatch.setenv('FLA_PPU', '1')
        assert backend.is_enabled()

    k = torch.empty(1, 65, 2, 128, device='cuda', dtype=torch.bfloat16)
    u = torch.empty(1, 65, 4, 128, device='cuda', dtype=torch.bfloat16)
    g = torch.empty(u.shape[:3], device='cuda')
    verify = _backend(chunk_gated_delta_rule_fwd_h).verifier
    assert verify(k, u, u, g)[0]
    assert not verify(k, u, u, g.bfloat16())[0]
    state = torch.empty(1, 4, 128, 128, device=k.device).transpose(-1, -2)
    assert not verify(k, u, u, g, initial_state=state)[0]
    assert not verify(k, u, u, g, initial_state=torch.empty(state.shape, device='cpu'))[0]
    beta = torch.empty(1, 4, 65, device=k.device).transpose(1, 2)
    A = torch.empty(1, 65, 4, 64, device=k.device, dtype=k.dtype)
    assert not _backend(chunk_gated_delta_rule_fwd_wy).verifier(k, u, beta, A, g)[0]
    assert not verify(k, u, u, g, gk=u)[0]
    assert not verify(k, u, u, g, chunk_size=32)[0]
    assert not verify(k, u, u.float(), g)[0]
    assert not verify(k[..., :64], u, u, g)[0]
    assert not _backend(chunk_bwd_dv_local).verifier(k, k, u, g, A=u, scale=0.1)[0]
    assert not _backend(chunk_bwd_dv_local).verifier(k, k, u, g, scale=None)[0]
    assert not _backend(chunk_fwd_o).verifier(k, k, u, u, g, g_gamma=g[0, 0])[0]


@pytest.mark.parametrize(('H', 'HV', 'packed', 'state_v_first'), [
    (8, 16, False, False),
    (16, 16, True, False),
    (2, 6, True, True),
])
def test_ppu_gdn_stages(H, HV, packed, state_v_first, monkeypatch):
    torch.manual_seed(42)
    B, T, D = (1 if packed else 2), 130, 128
    cu = torch.tensor([0, 0, 1, 65, 65, 130, 130], device='cuda', dtype=torch.long) if packed else None
    n = len(cu) - 1 if packed else B
    k = torch.randn(B, T, H, D, device='cuda', dtype=torch.bfloat16) * 0.05
    q = torch.randn_like(k)
    v = torch.randn(B, T, HV, D, device='cuda', dtype=k.dtype)
    do = torch.randn_like(v)
    h0 = torch.randn(n, HV, D, D, device='cuda')
    dht = torch.randn_like(h0)
    g = -torch.rand(B, T, HV, device='cuda')
    beta = torch.rand_like(g)
    A = torch.randn(B, T, HV, 64, device='cuda', dtype=k.dtype) * 0.05
    monkeypatch.setenv('FLA_PPU', '1')
    monkeypatch.setenv('FLA_INTRACARD_CP', '0')

    def check(entry, **kwargs):
        backend = _backend(entry)
        ok, reason = backend.verify(entry.__name__, **kwargs)
        assert ok, reason
        expected = inspect.unwrap(entry)(**kwargs)
        impl = Mock(wraps=backend.implementation)
        with monkeypatch.context() as patch:
            patch.setattr(backend, 'implementation', impl)
            actual = entry(**kwargs)
        impl.assert_called_once()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        return actual

    shared = dict(g=g, cu_seqlens=cu)
    wy = dict(k=k, v=v, beta=beta, A=A, **shared)
    w, u = check(chunk_gated_delta_rule_fwd_wy, **wy)
    h, v_new, ht = check(
        chunk_gated_delta_rule_fwd_h, k=k, w=w, u=u, initial_state=h0, output_final_state=True,
        state_v_first=state_v_first, **shared,
    )
    projection = dict(q=q, k=k, v=v_new, h=h, scale=0.1, state_v_first=state_v_first, **shared)
    o = check(chunk_fwd_o, **projection)
    dv = check(chunk_bwd_dv_local, q=q, k=k, do=do, scale=0.1, **shared)
    _, dh0, _ = check(
        chunk_gated_delta_rule_bwd_dhu, q=q, k=k, w=w, do=do, dv=dv, h0=h0, dht=dht, scale=0.1,
        state_v_first=state_v_first, **shared,
    )
    if packed:
        empty = cu[1:] == cu[:-1]
        assert torch.equal(ht[empty], h0[empty])
        assert torch.equal(dh0[empty], dht[empty])
        indices, _ = prepare_chunk_indices_static(cu, 64, nt_max=9)
        graph = dict(use_graph=True, chunk_indices=indices)
        assert torch.equal(chunk_fwd_o(**projection, **graph), o)
        wg, ug = chunk_gated_delta_rule_fwd_wy(**wy, **graph)
        assert torch.equal(wg, w) and torch.equal(ug, u)


@pytest.mark.parametrize('disable_recompute', [False, True])
def test_ppu_gdn_fused_gates(disable_recompute, monkeypatch):
    torch.manual_seed(42)
    B, T, H, HV, D = 1, 130, 2, 4, 128
    cu = torch.tensor([0, 1, 1, 65, T], device='cuda', dtype=torch.long)
    q = torch.randn(B, T, H, D, device='cuda', dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(B, T, HV, D, device='cuda', dtype=q.dtype)
    g = torch.randn(B, T, HV, device='cuda')
    beta = torch.randn_like(g)
    h0 = torch.randn(len(cu) - 1, HV, D, D, device='cuda')
    A_log = torch.linspace(-3, 1, HV, device='cuda')
    dt_bias = torch.randn_like(A_log)
    inputs = (q, k, v, g, beta, h0, A_log, dt_bias)
    for x in inputs:
        x.requires_grad_(True)
    grads = (torch.randn_like(v), torch.randn_like(h0))
    monkeypatch.setenv('FLA_INTRACARD_CP', '0')

    def run(enabled):
        monkeypatch.setenv('FLA_PPU', str(int(enabled)))
        o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=h0, output_final_state=True, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True,
            use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, state_v_first=True,
            disable_recompute=disable_recompute,
        )
        return o, ht, *torch.autograd.grad((o, ht), inputs, grads)

    torch.testing.assert_close(run(True), run(False), atol=0, rtol=0)


def test_ppu_gdn_head_pairs():
    from fla.ops.gated_delta_rule.backends.ppu import _sum_head_pairs, group_heads_sum_kernel_ppu
    from fla.utils.hardware import IS_PPU_M890

    if not IS_PPU_M890:
        pytest.skip('requires M890P')
    torch.manual_seed(42)
    x = torch.randn(1, 5463, 6, 128, device='cuda', dtype=torch.bfloat16)
    x[:, 0, :, :4] = x.new_tensor([0., -0., 2. ** 60, 2. ** -45])
    x[:, 1, 1::2] = -x[:, 1, ::2]
    expected = x.view(1, 5463, 3, 2, 128).sum(3)
    actual = _sum_head_pairs(x)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    rows = expected.numel() // 128
    wide = torch.empty_like(actual)
    group_heads_sum_kernel_ppu[((rows + 7) // 8,)](x, wide, rows, K=128, BLOCK_R=8, I64=True, num_warps=4)
    assert torch.equal(wide.view(torch.uint8), expected.view(torch.uint8))

    k = x[:, :, ::2].contiguous()
    g = torch.zeros(*x.shape[:3], device=x.device, dtype=torch.float32)
    A = x.new_empty(*x.shape[:3], 64)
    h = x.new_empty(1, 86, 6, 128, 128)
    args = dict(q=k, k=k, v=x, v_new=x, g=g, beta=g, A=A, h=h, do=x, dh=h, dv=x, scale=0.1)
    verify = _backend(chunk_gated_delta_rule_bwd_wy_dqkg).verifier
    assert verify(**args)[0]
    for invalid in (dict(beta=g.cpu()), dict(beta=g[:, :-1]), dict(A=A.float()), dict(A=A.transpose(1, 2))):
        assert not verify(**(args | invalid))[0]
