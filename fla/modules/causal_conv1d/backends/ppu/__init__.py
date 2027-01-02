# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU (T-Head ZW board) backend for causal 1D convolution.

Registers against the conv entry points the same way the triton_ascend conv
backend does; the fused-premultiply kernels live in ``ops.py``.
"""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register
from fla.modules.causal_conv1d.ops import (
    causal_conv1d_bwd,
    causal_conv1d_fwd,
    causal_conv1d_update,
    compute_dh0_triton,
)

_PPU_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _ppu_guard(op: str, *tensors: torch.Tensor) -> tuple[bool, str | None]:
    from fla.utils import IS_PPU
    if not IS_PPU:
        return False, 'not running on PPU'
    for t in tensors:
        if t is None:
            continue
        if t.device.type != 'cuda':
            return False, f'input device is not PPU for {op}'
        if t.dtype not in _PPU_DTYPES:
            return False, f'unsupported dtype {t.dtype} for PPU {op}'
    return True, None


@register(causal_conv1d_fwd)
@register(causal_conv1d_bwd)
@register(compute_dh0_triton)
@register(causal_conv1d_update)
class PPUConv1dBackend(BaseBackend):
    backend_type = 'ppu'
    package_name = None
    env_var = None
    # the gluon conv path (priority 5) is opt-in and must keep precedence
    priority = 6

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        return IS_PPU

    def causal_conv1d_fwd_verifier(
        self,
        x,
        weight,
        bias,
        residual,
        initial_state=None,
        output_final_state=False,
        activation=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        chunk_size=64,
        layout_fallback=False,
    ) -> tuple[bool, str | None]:
        if weight is None:
            return False, 'PPU causal_conv1d_fwd requires weight'
        return _ppu_guard('causal_conv1d_fwd', x, weight, bias, residual, initial_state)

    def causal_conv1d_fwd(self, *args, **kwargs):
        from fla.modules.causal_conv1d.backends.ppu.ops import causal_conv1d_fwd_ppu
        return causal_conv1d_fwd_ppu(*args, **kwargs)

    def causal_conv1d_bwd_verifier(
        self,
        x,
        dy,
        dht,
        weight=None,
        bias=None,
        residual=None,
        initial_state=None,
        activation=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        chunk_size=64,
        layout_fallback=False,
    ) -> tuple[bool, str | None]:
        # the PPU bwd host derives D from weight; weightless convs stay on the default path
        if weight is None:
            return False, 'PPU causal_conv1d_bwd requires weight'
        # The fused workspace stores dy * silu'(y) in dy.dtype before weighting.
        # The default kernel keeps the product in registers through the reduction.
        if activation in ('silu', 'swish') and dy.dtype in (torch.float16, torch.bfloat16):
            return False, 'low-precision SiLU gradients require the default backward'
        return _ppu_guard('causal_conv1d_bwd', x, dy, weight, bias, residual, initial_state, dht)

    def causal_conv1d_bwd(self, *args, **kwargs):
        from fla.modules.causal_conv1d.backends.ppu.ops import causal_conv1d_bwd_ppu
        return causal_conv1d_bwd_ppu(*args, **kwargs)

    def compute_dh0_triton_verifier(
        self,
        dy,
        y,
        weight,
        initial_state,
        activation,
        cu_seqlens,
        dht=None,
    ) -> tuple[bool, str | None]:
        return _ppu_guard('compute_dh0_triton', dy, y, weight, initial_state, dht)

    def compute_dh0_triton(self, *args, **kwargs):
        from fla.modules.causal_conv1d.backends.ppu.ops import compute_dh0_triton_ppu
        return compute_dh0_triton_ppu(*args, **kwargs)

    def causal_conv1d_update_verifier(
        self,
        x,
        cache,
        residual=None,
        weight=None,
        bias=None,
        activation=None,
    ) -> tuple[bool, str | None]:
        if weight is None:
            return False, 'PPU causal_conv1d_update requires weight'
        return _ppu_guard('causal_conv1d_update', x, cache, residual, weight, bias)

    def causal_conv1d_update(self, *args, **kwargs):
        from fla.modules.causal_conv1d.backends.ppu.ops import causal_conv1d_update_ppu
        return causal_conv1d_update_ppu(*args, **kwargs)
