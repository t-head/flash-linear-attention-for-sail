# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Device selection for KDA training on PPU."""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register


@register('kda')
class PPUKDABackend(BaseBackend):
    backend_type = 'ppu'
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False
        from fla.ops.utils.backends.ppu.hardware import IS_PPU_V900P
        from fla.utils import IS_PPU_M890
        return IS_PPU_M890 or IS_PPU_V900P

    @staticmethod
    def _supports(tensor):
        if tensor.device.type != 'cuda':
            return False, "expected a PPU tensor"
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False, "unsupported PPU dtype"
        return True, None

    def chunk_kda_fwd_intra_verifier(self, q, *args, **kwargs):
        return self._supports(q)

    def chunk_kda_fwd_intra(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.chunk_intra import chunk_kda_fwd_intra
        return chunk_kda_fwd_intra(*args, **kwargs)

    def chunk_kda_bwd_verifier(self, q, *args, **kwargs):
        return self._supports(q)

    def chunk_kda_bwd(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.chunk_bwd import chunk_kda_bwd
        return chunk_kda_bwd(*args, **kwargs)

    def chunk_kda_bwd_intra_verifier(self, q, *args, **kwargs):
        return self._supports(q)

    def chunk_kda_bwd_intra(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.chunk_intra import chunk_kda_bwd_intra
        return chunk_kda_bwd_intra(*args, **kwargs)

    def recompute_w_u_fwd_verifier(self, k, *args, **kwargs):
        return self._supports(k)

    def recompute_w_u_fwd(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.wy_fast import recompute_w_u_fwd
        return recompute_w_u_fwd(*args, **kwargs)

    def kda_gate_bwd_verifier(self, g, *args, **kwargs):
        return self._supports(g)

    def kda_gate_bwd(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.gate import kda_gate_bwd
        return kda_gate_bwd(*args, **kwargs)

    def kda_gate_chunk_cumsum_verifier(self, g, *args, **kwargs):
        return self._supports(g)

    def kda_gate_chunk_cumsum(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.gate import kda_gate_chunk_cumsum
        return kda_gate_chunk_cumsum(*args, **kwargs)

    def chunk_kda_bwd_wy_dqkg_fused_verifier(
        self, q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=None, state_v_first=False,
        cu_seqlens=None, chunk_size=64, chunk_indices=None, chunk_offsets=None, use_graph=False,
    ):
        from fla.ops.kda.backends.tilelang import KDATileLangBackend
        from fla.utils import IS_PPU_M890

        accepted, reason = self._supports(q)
        if not accepted:
            return False, reason
        # TileLang uses one dtype for all operands and cannot capture graph calls.
        if q.dtype != v.dtype or use_graph or v.shape[2] != k.shape[2]:
            return True, None
        batch, length, heads, key_dim = q.shape
        if (
            IS_PPU_M890 and cu_seqlens is None and batch == 1 and heads == v.shape[2]
            and (key_dim, v.shape[3]) == (128, 128) and length >= 1024 and length % 64 == 0
            and q.dtype == torch.bfloat16
        ):
            return True, None
        # Preserve the ordinary TileLang route for short inputs when it is enabled.
        if KDATileLangBackend.is_available() and KDATileLangBackend().is_enabled():
            return False, "use the standard TileLang route"
        return True, None

    def chunk_kda_bwd_wy_dqkg_fused(self, *args, **kwargs):
        from fla.ops.kda.backends.ppu.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused_ppu
        return chunk_kda_bwd_wy_dqkg_fused_ppu(*args, **kwargs)
