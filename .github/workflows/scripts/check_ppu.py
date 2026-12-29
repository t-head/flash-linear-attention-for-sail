# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Reject a missing or misrouted board before collecting PPU CI results."""

import sys

import torch

expected = sys.argv[1]
actual = torch.cuda.get_device_name(0)
print(f"Requested {expected}, torch device 0 is {actual}")
if expected.replace('-', '') not in actual.replace('-', ''):
    sys.exit(f"Expected {expected}, got {actual}")
