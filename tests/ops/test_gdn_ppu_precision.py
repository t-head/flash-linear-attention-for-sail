# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors


import pytest
import torch
import torch.nn.functional as F

from fla import backends
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, naive_recurrent_gated_delta_rule
from fla.utils import assert_close, device

pytestmark = pytest.mark.skipif(
    not backends.PPUBackend.is_available() or backends._DISPATCH_DISABLED,
    reason='requires PPU backend dispatch',
)


@pytest.mark.parametrize('seed', [6, 42])
def test_wy_gate_strong_decay(seed):
    # The last key in each block and diagonal QK scores have no decay derivative.
    rng = torch.Generator(device='cpu').manual_seed(seed)
    shape = (2, 75, 4, 128)
    q, k = [F.normalize(torch.rand(shape, generator=rng, device='cpu'), dim=-1).bfloat16() for _ in range(2)]
    v = torch.rand(shape, dtype=torch.bfloat16, generator=rng, device='cpu')
    g = F.logsigmoid(torch.rand(shape[:-1], generator=rng, device='cpu')) / 0.01
    beta = torch.rand(g.shape, generator=rng, device='cpu').sigmoid()
    h0 = torch.randn(2, 4, 128, 128, generator=rng, device='cpu')
    do = torch.randn(v.shape, dtype=v.dtype, generator=rng, device='cpu')
    dht = torch.randn(h0.shape, generator=rng, device='cpu')

    def run(op, xs, grads):
        q, k, v, g, beta, h0 = [x.detach().requires_grad_() for x in xs]
        o, ht = op(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0, output_final_state=True, scale=1.)
        return torch.autograd.grad((o, ht), (g, q, k), grads)

    data = (q, k, v, g, beta, h0)
    expected = run(naive_recurrent_gated_delta_rule, [x.float() for x in data], (do.float(), dht))
    actual = run(chunk_gated_delta_rule, [x.to(device) for x in data], (do.to(device), dht.to(device)))
    for name, ref, tri, tol in zip(('dg', 'dq', 'dk'), expected, actual, (0.02, 0.008, 0.008), strict=True):
        assert_close(name, ref, tri.float().cpu(), tol)
