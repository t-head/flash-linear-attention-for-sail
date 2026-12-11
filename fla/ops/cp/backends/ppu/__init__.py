# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU (T-Head ZW boards) backend for the CP pre-process ops."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla.backends import BaseBackend, register

if TYPE_CHECKING:
    from fla.ops.cp.context import FLACPContext


@register('cp')
class PPUCPBackend(BaseBackend):
    """PPU backend for the contiguous-layout CP pre-process wrappers."""

    backend_type = "ppu"
    package_name = None
    env_var = None
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        return IS_PPU

    def chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        self,
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        chunk_size: int = 64,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        use_graph: bool = False,
    ) -> tuple[bool, str | None]:
        if context is None or context.group is None:
            return False, "no CP context; the upstream host is a pass-through"
        if context.layout == 'zigzag':
            return False, "zigzag CP layout keeps the upstream kernels"
        # graph replay keeps the upstream kernel: the PPU autotune spaces are not
        # validated under capture, and the summaries are layout-compatible either way
        if use_graph:
            return False, "graph replay keeps the upstream kernels"
        return True, None

    def chunk_gated_delta_rule_fwd_h_pre_process(self, *args, **kwargs):
        from fla.ops.cp.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process_ppu
        return chunk_gated_delta_rule_fwd_h_pre_process_ppu(*args, **kwargs)

    def chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        do: torch.Tensor,
        dv: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        dht: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        chunk_size: int = 64,
        use_graph: bool = False,
    ) -> tuple[bool, str | None]:
        if context is None or context.group is None:
            return False, "no CP context; the upstream host is a pass-through"
        if context.layout == 'zigzag':
            return False, "zigzag CP layout keeps the upstream kernels"
        # graph replay keeps the upstream kernel, mirroring the forward guard
        if use_graph:
            return False, "graph replay keeps the upstream kernels"
        return True, None

    def chunk_gated_delta_rule_bwd_dhu_pre_process(self, *args, **kwargs):
        from fla.ops.cp.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process_ppu
        return chunk_gated_delta_rule_bwd_dhu_pre_process_ppu(*args, **kwargs)
