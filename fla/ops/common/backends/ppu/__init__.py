# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU (T-Head ZW board) backend for shared chunk operations."""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register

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


@register('common')
class PPUCommonBackend(BaseBackend):
    backend_type = 'ppu'
    package_name = None
    env_var = None
    # intra-card CP (priority 5) is an opt-in prefill accelerator and must keep precedence
    priority = 6

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        return IS_PPU

    def chunk_gated_delta_rule_fwd_h_verifier(
        self,
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=64,
        save_new_value=True,
        state_v_first=False,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        chunk_offsets=None,
    ) -> tuple[bool, str | None]:
        accepted, reason = _ppu_guard('chunk_gated_delta_rule_fwd_h', k, w, u, g, gk)
        if not accepted:
            return accepted, reason
        if k.shape[-1] > 256:
            return False, f'PPU chunk_gated_delta_rule_fwd_h supports K<=256, got K={k.shape[-1]}'
        return True, None

    def chunk_gated_delta_rule_fwd_h(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_h_ppu
        return chunk_gated_delta_rule_fwd_h_ppu(*args, **kwargs)

    def chunk_gated_delta_rule_bwd_dhu_verifier(
        self,
        q,
        k,
        w,
        do,
        dv,
        g=None,
        gk=None,
        h0=None,
        dht=None,
        scale=None,
        state_v_first=False,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
        chunk_offsets=None,
        use_graph=False,
    ) -> tuple[bool, str | None]:
        accepted, reason = _ppu_guard('chunk_gated_delta_rule_bwd_dhu', q, k, w, do, dv, g, gk)
        if not accepted:
            return accepted, reason
        if k.shape[-1] > 256:
            return False, f'PPU chunk_gated_delta_rule_bwd_dhu supports K<=256, got K={k.shape[-1]}'
        return True, None

    def chunk_gated_delta_rule_bwd_dhu(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_ppu
        return chunk_gated_delta_rule_bwd_dhu_ppu(*args, **kwargs)

    def chunk_fwd_o_verifier(
        self,
        q,
        k,
        v,
        h,
        g=None,
        g_gamma=None,
        scale=None,
        state_v_first=False,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        return _ppu_guard('chunk_fwd_o', q, k, v, h, g, g_gamma)

    def chunk_fwd_o(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_o import chunk_fwd_o_ppu
        return chunk_fwd_o_ppu(*args, **kwargs)

    def chunk_bwd_dv_local_verifier(
        self,
        q,
        k,
        do,
        g=None,
        g_gamma=None,
        A=None,
        scale=None,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        return _ppu_guard('chunk_bwd_dv_local', q, k, do, g, g_gamma, A)

    def chunk_bwd_dv_local(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_o import chunk_bwd_dv_local_ppu
        return chunk_bwd_dv_local_ppu(*args, **kwargs)

    def chunk_bwd_dqkwg_verifier(
        self,
        q,
        k,
        v,
        do,
        h,
        dh,
        w=None,
        g=None,
        g_gamma=None,
        dv=None,
        scale=None,
        state_v_first=False,
        cu_seqlens=None,
        chunk_size=64,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        accepted, reason = _ppu_guard('chunk_bwd_dqkwg', q, k, v, do, h, dh, w, g, g_gamma, dv)
        if not accepted:
            return accepted, reason
        # the dedicated dw kernel reads dv; the fused mainline path handles w without dv
        if w is not None and dv is None:
            return False, 'PPU chunk_bwd_dqkwg requires dv when w is given'
        return True, None

    def chunk_bwd_dqkwg(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_o import chunk_bwd_dqkwg_ppu
        return chunk_bwd_dqkwg_ppu(*args, **kwargs)

    def chunk_scaled_dot_kkt_fwd_verifier(
        self,
        k,
        g=None,
        beta=None,
        cu_seqlens=None,
        chunk_size=64,
        output_dtype=torch.float32,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        return _ppu_guard('chunk_scaled_dot_kkt_fwd', k, g, beta)

    def chunk_scaled_dot_kkt_fwd(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd_ppu
        return chunk_scaled_dot_kkt_fwd_ppu(*args, **kwargs)

    def _raw_chunk_gated_delta_rule_fwd_h_verifier(
        self,
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=64,
        save_new_value=True,
        state_v_first=False,
        cu_seqlens=None,
        chunk_indices=None,
    ) -> tuple[bool, str | None]:
        accepted, reason = _ppu_guard('intracard_fwd_h', k, w, u, g, gk)
        if not accepted:
            return accepted, reason
        if k.shape[-1] > 256:
            return False, f'PPU intracard_fwd_h supports K<=256, got K={k.shape[-1]}'
        return True, None

    def _raw_chunk_gated_delta_rule_fwd_h(self, *args, **kwargs):
        # the intra-card launch is the plain state recurrence, so the PPU host covers it
        from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_h_ppu
        return chunk_gated_delta_rule_fwd_h_ppu(*args, **kwargs)

    def intracard_pre_scan_verifier(
        self,
        k,
        w,
        u,
        g,
        gk,
        cu_seqlens,
        num_subseqs,
        chunk_size=64,
        **kwargs,
    ) -> tuple[bool, str | None]:
        return _ppu_guard('intracard_pre_scan', k, w, u, g, gk)

    def intracard_pre_scan(self, *args, **kwargs):
        from fla.ops.common.backends.ppu.intracard_cp import intracard_pre_scan_ppu
        return intracard_pre_scan_ppu(*args, **kwargs)
