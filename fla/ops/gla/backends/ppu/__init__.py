# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU output projection shared by GLA and KDA."""

import torch

from fla.backends import BaseBackend, register


@register('gla')
class PPUGLABackend(BaseBackend):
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

    def chunk_gla_fwd_o_gk_verifier(self, q, *args, **kwargs):
        if q.device.type != 'cuda' or q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False, "expected a supported PPU tensor"
        return True, None

    def chunk_gla_fwd_o_gk(self, *args, **kwargs):
        from fla.ops.gla.backends.ppu.chunk import chunk_gla_fwd_o_gk
        return chunk_gla_fwd_o_gk(*args, **kwargs)
