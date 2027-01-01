# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""TileLang backend for KDA operations."""

from __future__ import annotations

import torch

from fla.backends import TileLangBackend, register


def _ppu_prefers_triton_dqkg(
    q: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    use_graph: bool,
) -> bool:
    """Whether the Triton dqkg kernel is the faster path for this call on the M890P.

    Measured on ZW-M890P at T=8192, B=1, bf16, K=V=128: the TileLang kernel costs about five
    times the Triton one. Short sequences keep TileLang, whose dA stays closer to the
    reference there.
    """
    from fla.utils import IS_PPU_M890
    if not IS_PPU_M890 or use_graph or cu_seqlens is not None:
        return False
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    return (
        B == 1
        and H == HV
        and (K, V) == (128, 128)
        and T >= 1024
        and T % 64 == 0
        and q.dtype == torch.bfloat16
    )


@register('kda')
class KDATileLangBackend(TileLangBackend):

    def chunk_kda_bwd_wy_dqkg_fused_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_new: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        h: torch.Tensor,
        do: torch.Tensor,
        dh: torch.Tensor,
        dv: torch.Tensor,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 64,
        chunk_indices: torch.LongTensor | None = None,
        chunk_offsets: torch.LongTensor | None = None,
        use_graph: bool = False,
    ) -> tuple[bool, str | None]:
        if q.dtype != v.dtype:
            return False, "TileLang uses the query dtype for all WY operands"
        if _ppu_prefers_triton_dqkg(q, v, cu_seqlens, use_graph):
            return False, "TileLang backend is slower than Triton on PPU for this shape; fall back to Triton"
        if v.shape[2] != k.shape[2]:
            return False, (
                "TileLang backend does not support GQA (v has more heads than k); "
                "use repeat_interleave on k/q to match v's head count, or fall back to Triton"
            )
        if use_graph:
            return False, "TileLang backend does not support graph capture (use_graph=True); fall back to Triton"
        return True, None

    def chunk_kda_bwd_wy_dqkg_fused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_new: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        h: torch.Tensor,
        do: torch.Tensor,
        dh: torch.Tensor,
        dv: torch.Tensor,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 64,
        chunk_indices: torch.LongTensor | None = None,
        chunk_offsets: torch.LongTensor | None = None,
        use_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from fla.ops.kda.backends.tilelang.chunk_bwd_dqkg import (
            chunk_kda_bwd_wy_dqkg_fused_tilelang,
        )
        return chunk_kda_bwd_wy_dqkg_fused_tilelang(
            q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A,
            h=h, do=do, dh=dh, dv=dv,
            scale=scale, cu_seqlens=cu_seqlens,
            chunk_size=chunk_size, chunk_indices=chunk_indices,
            state_v_first=state_v_first,
        )
