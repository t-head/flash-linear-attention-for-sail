# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors


import os

import torch
import triton.language as tl

from fla.utils.hardware import IS_PPU_810E, IS_PPU_M890

USE_AIU = (IS_PPU_810E or IS_PPU_M890) and hasattr(tl, 'aiu_load') and os.environ.get('FLA_PPU_DISABLE_AIU') != '1'


def supports_gdn(k, v, g, chunk_size, *others) -> tuple[bool, str | None]:
    """Limit full-tile loads to contiguous BF16 token rows with scalar gates."""
    if chunk_size != 64 or g is None or g.shape != v.shape[:3] or g.dtype != torch.float32:
        return False, 'requires FP32 scalar gates and 64-token chunks'
    if not g.is_cuda or not g.is_contiguous():
        return False, 'requires contiguous gates on the device'
    if k.shape[1] > 2**31 - 1:
        return False, 'AIU row offsets must fit in int32'
    if k.shape[-1] != 128 or v.shape[-1] != 128 or v.shape[2] % k.shape[2]:
        return False, 'requires 128-wide grouped or equal heads'
    if not all(x.dtype == torch.bfloat16 and x.device == g.device and x.is_contiguous() for x in (k, v, *others)):
        return False, 'requires contiguous BF16 inputs'
    return True, None
