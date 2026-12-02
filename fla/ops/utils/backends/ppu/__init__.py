# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU (T-Head ZW-810E / ZW-M890P) backend for shared utils ops."""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.solve_tril import solve_tril


class PPUUtilsBackend(BaseBackend):
    """PPU backend for chunk_local_cumsum and solve_tril."""

    backend_type = 'ppu'
    package_name = None
    env_var = None
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_PPU
        return IS_PPU

    def chunk_local_cumsum_verifier(
        self,
        g,
        chunk_size,
        reverse=False,
        scale=None,
        cu_seqlens=None,
        output_dtype=torch.float,
        chunk_indices=None,
        use_graph=False,
        **kwargs,
    ) -> tuple[bool, str | None]:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False, "not running on PPU"
        if g.device.type != "cuda":
            return False, "input device is not PPU"
        if g.dtype in (torch.float32, torch.float16, torch.bfloat16):
            return True, None
        return False, "unsupported dtype for PPU chunk_local_cumsum"

    def chunk_local_cumsum(self, *args, **kwargs):
        from fla.ops.utils.backends.ppu.cumsum import chunk_local_cumsum_ppu
        return chunk_local_cumsum_ppu(*args, **kwargs)

    def solve_tril_verifier(
        self,
        A,
        cu_seqlens=None,
        chunk_indices=None,
        output_dtype=torch.float,
    ) -> tuple[bool, str | None]:
        from fla.utils import IS_PPU
        if not IS_PPU:
            return False, "not running on PPU"
        if A.device.type != "cuda":
            return False, "input device is not PPU"
        if A.dtype in (torch.float32, torch.float16, torch.bfloat16):
            return True, None
        return False, "unsupported dtype for PPU solve_tril"

    def solve_tril(self, *args, **kwargs):
        from fla.ops.utils.backends.ppu.solve_tril import solve_tril_ppu
        return solve_tril_ppu(*args, **kwargs)


# Upstream cumsum/solve_tril use function-form @dispatch (no group string), so register
# into their function registries, mirroring fla/ops/utils/triton_ascend.
register(chunk_local_cumsum)(PPUUtilsBackend)
register(solve_tril)(PPUUtilsBackend)
