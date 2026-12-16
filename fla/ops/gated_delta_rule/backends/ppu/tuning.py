# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.utils.cache import fla_cache_autotune
from fla.utils import autotune_cache_kwargs


def gdn_autotune(configs, key):
    """Restrict cached launches to supported configurations and skip unsafe timing replays."""
    def prune(candidates, nargs, **kwargs):
        # FLA appends the cached config for membership validation before dispatch.
        if len(candidates) > len(configs):
            return configs
        # benchmarking an indexed scan would advance the live state more than once
        indexed = kwargs.get('state_indices', nargs.get('state_indices')) is not None
        if indexed or torch.cuda.is_current_stream_capturing():
            return configs[:1]
        return candidates

    return fla_cache_autotune(
        configs=configs,
        key=key,
        prune_configs_by={'early_config_prune': prune},
        **autotune_cache_kwargs,
    )
