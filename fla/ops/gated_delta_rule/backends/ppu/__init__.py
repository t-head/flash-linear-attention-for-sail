# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU (T-Head ZW-810E / ZW-M890P) backend for GDN gated_delta_rule ops."""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register


@register('gated_delta_rule')
class PPUGDNBackend(BaseBackend):
    """PPU backend for the GDN fused kkt+solve and WY-representation kernels."""

    backend_type = 'ppu'
    package_name = None
    env_var = None
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        return IS_PPU

    def chunk_gated_delta_rule_fwd_intra_verifier(
        self,
        k,
        v,
        g=None,
        beta=None,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False, "not running on PPU"
        if k.device.type != "cuda":
            return False, "input device is not PPU"
        tensors = (k, v) if beta is None else (k, v, beta)
        if all(t.dtype in (torch.float32, torch.float16, torch.bfloat16) for t in tensors):
            return True, None
        return False, "unsupported dtype for PPU chunk_gated_delta_rule_fwd_intra"

    def chunk_gated_delta_rule_fwd_intra(self, *args, **kwargs):
        from fla.ops.gated_delta_rule.backends.ppu.chunk_fwd import chunk_gated_delta_rule_fwd_intra_ppu
        return chunk_gated_delta_rule_fwd_intra_ppu(*args, **kwargs)

    def recompute_w_u_fwd_verifier(
        self,
        k,
        v,
        beta,
        A,
        g=None,
        cu_seqlens=None,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False, "not running on PPU"
        if k.device.type != "cuda":
            return False, "input device is not PPU"
        if all(t.dtype in (torch.float32, torch.float16, torch.bfloat16)
               for t in (k, v, beta, A)):
            return True, None
        return False, "unsupported dtype for PPU recompute_w_u_fwd"

    def recompute_w_u_fwd(self, *args, **kwargs):
        from fla.ops.gated_delta_rule.backends.ppu.wy_fast import recompute_w_u_fwd_ppu
        return recompute_w_u_fwd_ppu(*args, **kwargs)

    def prepare_wy_repr_bwd_verifier(
        self,
        k,
        v,
        beta,
        A,
        dw,
        du,
        g=None,
        cu_seqlens=None,
        chunk_indices=None,
        dk_in=None,
    ) -> tuple[bool, str | None]:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False, "not running on PPU"
        if k.device.type != "cuda":
            return False, "input device is not PPU"
        if all(t.dtype in (torch.float32, torch.float16, torch.bfloat16)
               for t in (k, v, beta, A, dw, du)):
            return True, None
        return False, "unsupported dtype for PPU prepare_wy_repr_bwd"

    def prepare_wy_repr_bwd(self, *args, **kwargs):
        from fla.ops.gated_delta_rule.backends.ppu.wy_fast import prepare_wy_repr_bwd_ppu
        return prepare_wy_repr_bwd_ppu(*args, **kwargs)
