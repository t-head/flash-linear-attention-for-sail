# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Host-side routing checks for the PPU backend.

Registration, verifier decisions and selection order are asserted here without
launching a kernel; the numerical coverage lives in the operator tests.
"""

import inspect
import types

import pytest
import torch

from fla import backends
from fla.modules.causal_conv1d.backends.ppu import PPUConv1dBackend
from fla.modules.causal_conv1d.ops import (
    causal_conv1d_bwd,
    causal_conv1d_fwd,
    causal_conv1d_update,
    compute_dh0_triton,
)
from fla.ops.common.backends.intracard import IntraCardCPBackend
from fla.ops.common.backends.ppu import PPUCommonBackend
from fla.ops.cp.backends.ppu import PPUCPBackend
from fla.ops.gated_delta_rule.backends.ppu import PPUGDNBackend
from fla.ops.utils.backends.ppu import PPUUtilsBackend
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.solve_tril import solve_tril

OPERATION_BACKENDS = [
    ('gated_delta_rule', PPUGDNBackend),
    ('common', PPUCommonBackend),
    ('cp', PPUCPBackend),
]

FUNCTION_BACKENDS = [
    (causal_conv1d_fwd, PPUConv1dBackend),
    (causal_conv1d_bwd, PPUConv1dBackend),
    (compute_dh0_triton, PPUConv1dBackend),
    (causal_conv1d_update, PPUConv1dBackend),
    (chunk_local_cumsum, PPUUtilsBackend),
    (solve_tril, PPUUtilsBackend),
]


@pytest.mark.parametrize(('operation', 'backend'), OPERATION_BACKENDS, ids=[op for op, _ in OPERATION_BACKENDS])
def test_operation_registry_owns_a_ppu_backend(operation, backend):
    registry = backends._get_operation_registry(operation)
    assert isinstance(registry._backends.get('ppu'), backend)


@pytest.mark.parametrize(('entry', 'backend'), FUNCTION_BACKENDS, ids=[e.__name__ for e, _ in FUNCTION_BACKENDS])
def test_function_registry_owns_a_ppu_backend(entry, backend):
    # the registry is keyed by the unwrapped entry point, so compiler decorators
    # and input guards share it with the public name
    registry = backends._function_registries[inspect.unwrap(entry)]
    assert isinstance(registry._backends.get('ppu'), backend)


def test_off_ppu_verifiers_reject(monkeypatch):
    monkeypatch.setattr('fla.utils.IS_PPU', False)
    k = torch.zeros(1, 64, 1, 64, dtype=torch.bfloat16)
    accepted, reason = PPUCommonBackend().chunk_gated_delta_rule_fwd_h_verifier(k=k, w=k, u=k)
    assert not accepted
    assert 'not running on PPU' in reason
    assert not PPUCommonBackend.is_available()
    assert not PPUGDNBackend.is_available()
    assert not PPUCPBackend.is_available()
    assert not PPUConv1dBackend.is_available()
    assert not PPUUtilsBackend.is_available()


def test_unavailable_ppu_is_not_selected(monkeypatch):
    monkeypatch.setattr('fla.utils.IS_PPU', False)
    registry = backends._get_operation_registry('common')
    assert not isinstance(registry.get_active(), PPUCommonBackend)


def test_available_ppu_is_selected(monkeypatch):
    monkeypatch.setattr('fla.utils.IS_PPU', True)
    monkeypatch.delenv('FLA_INTRACARD_CP', raising=False)
    registry = backends._get_operation_registry('common')
    assert isinstance(registry.get_active(), PPUCommonBackend)


def test_intracard_cp_keeps_precedence_over_ppu():
    # intra-card CP is an opt-in prefill accelerator: when enabled it must win,
    # and its own launches then route back into the PPU backend
    assert IntraCardCPBackend.priority < PPUCommonBackend.priority


def test_gluon_conv_keeps_precedence_over_ppu():
    # the gluon conv path is opt-in, so enabling it must still select it
    assert backends.GluonBackend.priority < PPUConv1dBackend.priority


@pytest.mark.parametrize(('layout', 'use_graph', 'has_context'), [
    ('contiguous', False, False),
    ('zigzag', False, True),
    ('contiguous', True, True),
])
def test_cp_verifier_rejects_unsupported_calls(layout, use_graph, has_context):
    context = types.SimpleNamespace(group=object(), layout=layout) if has_context else None
    backend = PPUCPBackend()
    accepted, reason = backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=None, w=None, u=None, context=context, use_graph=use_graph,
    )
    assert not accepted
    assert reason
    accepted, reason = backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=None, k=None, w=None, do=None, dv=None, context=context, use_graph=use_graph,
    )
    assert not accepted
    assert reason


def test_cp_verifier_accepts_contiguous_non_graph_calls():
    context = types.SimpleNamespace(group=object(), layout='contiguous')
    backend = PPUCPBackend()
    assert backend.chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        k=None, w=None, u=None, context=context,
    ) == (True, None)
    assert backend.chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        q=None, k=None, w=None, do=None, dv=None, context=context,
    ) == (True, None)


@pytest.mark.parametrize('op', ['chunk_gated_delta_rule_fwd_h', 'chunk_gated_delta_rule_bwd_dhu'])
def test_common_verifier_rejects_oversized_k(monkeypatch, op):
    monkeypatch.setattr('fla.utils.IS_PPU', True)
    # the verifier only reads device/dtype/shape, so a stub keeps this host-side
    k = types.SimpleNamespace(device=types.SimpleNamespace(type='cuda'), dtype=torch.bfloat16, shape=(1, 64, 1, 512))
    verifier = getattr(PPUCommonBackend(), f'{op}_verifier')
    if op == 'chunk_gated_delta_rule_fwd_h':
        accepted, reason = verifier(k=k, w=k, u=k)
    else:
        accepted, reason = verifier(q=k, k=k, w=k, do=k, dv=k)
    assert not accepted
    assert 'K<=256' in reason


@pytest.mark.parametrize(('devices', 'expected'), [
    ([], None),
    ([('PPU-ZW810E', (8, 0))], '810E'),
    ([('ZW-M890P', (8, 9))] * 2, 'M890P'),
    ([('ZW-OTHER', (8, 9))], None),
    ([('ZW-M890P', (8, 0))], None),
    ([('NVIDIA L20X', (8, 9))], None),
    ([('ZW-M890P', (8, 9)), ('NVIDIA L20X', (8, 9))], None),
    ([('PPU-ZW810E', (8, 0)), ('ZW-M890P', (8, 9))], None),
])
def test_ppu_model_requires_uniform_devices(monkeypatch, devices, expected):
    from fla.utils.hardware import _ppu_model

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: len(devices))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: devices[i][0])
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda i: devices[i][1])
    assert _ppu_model() == expected


@pytest.mark.parametrize(('dtype', 'activation', 'accepted'), [
    (torch.float16, 'silu', False),
    (torch.bfloat16, 'swish', False),
    (torch.float32, 'silu', True),
    (torch.bfloat16, None, True),
])
def test_ppu_conv_backward_route(monkeypatch, dtype, activation, accepted):
    monkeypatch.setattr('fla.utils.IS_PPU', True)
    x = types.SimpleNamespace(device=torch.device('cuda'), dtype=dtype)
    allowed, _ = PPUConv1dBackend().causal_conv1d_bwd_verifier(x, x, None, weight=x, activation=activation)
    assert allowed is accepted
