# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.ops.utils.cache import FLA_AUTOTUNE_FAST, FLA_CACHE_MODE, FlaCacheMode

# Avoid constructing a second cache key when no FLA configuration lookup is needed.
if FLA_CACHE_MODE is FlaCacheMode.DISABLED and not FLA_AUTOTUNE_FAST:
    from triton.runtime.autotuner import autotune as fla_cache_autotune
else:
    from fla.ops.utils.cache import fla_cache_autotune

__all__ = ['fla_cache_autotune']
