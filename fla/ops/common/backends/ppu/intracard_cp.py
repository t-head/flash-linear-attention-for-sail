# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU intra-card CP pre-scan."""

from __future__ import annotations

import torch

from fla.ops.cp.context import _check_cp_device, _validate_cp_kwargs


def intracard_pre_scan_ppu(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    num_subseqs: int,
    chunk_size: int = 64,
    **kwargs,
) -> torch.Tensor:
    from fla.ops.cp.backends.ppu.chunk_delta_h import chunk_cp_fwd_h_ppu

    _validate_cp_kwargs(**kwargs)
    _check_cp_device(k.device)
    K = k.shape[-1]
    HV, V = u.shape[2:]
    hm = k.new_empty(num_subseqs, HV, K, V + K, dtype=torch.float32)
    # the merged kernel derives its grid from the autotuned BLOCK_SIZE instead of a fixed one
    chunk_cp_fwd_h_ppu(
        k=k,
        w=w,
        u=u,
        hm=hm,
        g=g,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        multi_seqs=True,
    )
    return hm
