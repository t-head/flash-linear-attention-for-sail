# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from triton.runtime.autotuner import autotune

from fla.ops.utils import cache

# Avoid constructing a second cache key when no FLA configuration lookup is needed.
if cache.FLA_CACHE_MODE is cache.FlaCacheMode.DISABLED and not cache.FLA_AUTOTUNE_FAST:
    fla_cache_autotune = autotune
else:
    fla_cache_autotune = cache.fla_cache_autotune

__all__ = ['fla_cache_autotune']
