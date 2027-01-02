# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.utils import IS_PPU

# Capability alone cannot distinguish all ZW devices in this family.
IS_PPU_V900P = IS_PPU and any(model in torch.cuda.get_device_name(0) for model in ('ZW-V900P', 'ZW-M890P'))
