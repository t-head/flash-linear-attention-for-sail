# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import triton
import triton.language as tl

from fla.modules.causal_conv1d.ops import causal_conv1d_bwd_kernel, causal_conv1d_fwd_kernel
from fla.modules.token_shift import token_shift_bwd_kernel_long, token_shift_fwd_kernel_long
from fla.ops.common.backends.ppu.chunk_delta_h import _prune_dhu_configs
from fla.ops.gla.chunk import chunk_gla_bwd_kernel_inter
from fla.ops.utils import cache as cache_module
from fla.ops.utils.cache import AutotuneKey, FlaCacheMode, fla_cache_autotune
from fla.utils import device


# Multiple configs are required to actually exercise the autotune benchmark path, which is where Triton's default pre_hook
# clones each `restore_value` argument and previously crashed when the argument was None.
@fla_cache_autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8),
    ],
    key=['N'],
    restore_value=['x'],
)
@triton.jit
def _optional_restore_kernel(x, y, N, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    if x is not None:
        tl.store(y + idx, tl.load(x + idx, mask=mask), mask=mask)
    else:
        tl.store(y + idx, tl.zeros_like(idx), mask=mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fla_cache_autotune_handles_none_restore_value():
    """A None argument listed in restore_value must not crash autotuning.

    Triton's default pre_hook clones every ``restore_value`` argument during benchmarking;
    if the argument is None this raises ``AttributeError: 'NoneType' object has no attribute 'clone'``.
    CachedAutotuner installs None-safe pre/post hooks to avoid this;
    the test exercises the multi-config (benchmark) path so the pre_hook is actually invoked.
    """
    N = 1024
    y = torch.zeros(N, dtype=torch.int32, device=device)

    # Baseline: restore-value arg is a real tensor — should produce ones.
    x = torch.ones(N, dtype=torch.int32, device=device)
    _optional_restore_kernel[(triton.cdiv(N, 128),)](x, y, N)
    assert torch.equal(y, torch.ones(N, dtype=torch.int32, device=device))

    # Use a different key so the benchmark path runs again, this time with the restore_value arg set to None.
    # Pre-fix this raised AttributeError: 'NoneType' object has no attribute 'clone'.
    M = 2048
    y2 = torch.full((M,), 7, dtype=torch.int32, device=device)
    _optional_restore_kernel[(triton.cdiv(M, 128),)](None, y2, M)
    assert torch.equal(y2, torch.zeros(M, dtype=torch.int32, device=device))


@pytest.mark.parametrize("kernel", [
    causal_conv1d_fwd_kernel,
    causal_conv1d_bwd_kernel,
    token_shift_fwd_kernel_long,
    token_shift_bwd_kernel_long,
], ids=["causal_conv1d_fwd", "causal_conv1d_bwd", "token_shift_fwd_long", "token_shift_bwd_long"])
def test_kernels_do_not_take_unused_nb(kernel):
    """NB (a 1024-token bucket of the input size) is never read inside these kernel bodies, so none of them may take it:
    in the autotune key it forces a re-tune on every new bucket, and as a constexpr it still compiles a new kernel for each one.
    """
    autotuner = kernel.fn
    assert 'NB' not in autotuner.keys
    assert 'NB' not in autotuner.arg_names


@pytest.mark.parametrize(
    ('BK', 'num_warps', 'accepted'),
    [
        pytest.param(32, 4, False, id='unsafe-wgmma'),
        pytest.param(64, 2, False, id='oversized-key-tile'),
        pytest.param(32, 2, True, id='builtin-config'),
        pytest.param(16, 4, True, id='external-config'),
    ],
)
def test_gla_cached_config_respects_pruning(monkeypatch, BK, num_warps, accepted):
    autotuner = chunk_gla_bwd_kernel_inter.fn
    configs = [triton.Config({'BK': bk, 'BV': 64}, num_warps=2, num_stages=2) for bk in (32, 64)]
    cfg = triton.Config({'BK': BK, 'BV': 64}, num_warps=num_warps, num_stages=2)
    key = AutotuneKey(autotune_key=(64, True, 32, 64))
    monkeypatch.setattr('fla.ops.gla.chunk.IS_NVIDIA_HOPPER', True)
    monkeypatch.setattr('fla.ops.gla.chunk.TRITON_ABOVE_3_6_0', True)
    monkeypatch.setattr('fla.ops.gla.chunk.TRITON_ABOVE_3_8_0', False)
    monkeypatch.setattr(autotuner, 'configs', configs)
    monkeypatch.setattr(autotuner, 'cache', {key.autotune_key: cfg})
    monkeypatch.setattr('fla.ops.utils.cache.load_cached_config', lambda kernel_name, key: {
        'kwargs': cfg.kwargs,
        'num_warps': cfg.num_warps,
        'num_stages': cfg.num_stages,
        'num_ctas': 1,
    })

    autotuner.maybe_load_cached_config(key=key, nargs={}, runtime_kwargs={'K': 32, 'V': 64, 'STATE_V_FIRST': True})

    if accepted:
        assert autotuner.cache[key.autotune_key].all_kwargs() == cfg.all_kwargs()
    else:
        assert key.autotune_key not in autotuner.cache


@fla_cache_autotune(
    configs=[triton.Config({'BK': BK}, num_warps=4, num_stages=1) for BK in [32, 64, 128]],
    key=['K'],
    prune_configs_by={'early_config_prune': _prune_dhu_configs},
)
@triton.jit
def _cached_coverage_kernel(y, K: tl.constexpr, BK: tl.constexpr):
    tl.store(y, BK)


@pytest.mark.parametrize('cache_source', ['strict', 'always'])
@pytest.mark.parametrize(('K', 'cached_bk'), [(128, 32), (160, 32), (192, 32), (192, 64), (256, 64)])
def test_fla_cache_autotune_validates_cached_config(K, cached_bk, cache_source, monkeypatch):
    """An unsafe disk-cached config must be pruned, a valid one kept."""
    tuner = _cached_coverage_kernel
    cached = triton.Config({'BK': cached_bk}, num_warps=4, num_stages=1)
    config_data = {
        'kwargs': cached.kwargs,
        'num_warps': cached.num_warps,
        'num_stages': cached.num_stages,
        'num_ctas': cached.num_ctas,
    }
    y = torch.zeros(1, dtype=torch.int32, device=device)
    key = AutotuneKey.build(tuner.arg_names, tuner.keys, (y,), {'K': K})
    monkeypatch.setattr(cache_module, 'FLA_CACHE_MODE', FlaCacheMode(cache_source))
    monkeypatch.setattr(cache_module, 'load_cached_config', lambda *args: config_data)
    monkeypatch.setattr(tuner, 'cache', {})

    tuner[(1,)](y, K=K)
    allowed = _prune_dhu_configs(tuner.configs, {}, K=K)
    assert tuner.best_config in allowed
    assert y.item() == tuner.best_config.kwargs['BK']
    assert tuner.cache[key.autotune_key] == tuner.best_config
    if cached in allowed:
        assert tuner.best_config == cached
    else:
        assert tuner.best_config != cached


@pytest.mark.parametrize(('K', 'cached_bk'), [(128, 32), (192, 64), (256, 128)])
def test_fla_cache_autotune_reuses_in_process_cache(K, cached_bk, monkeypatch):
    """The in-process cache is only ever written with prune-valid configs, so it is reused as is."""
    tuner = _cached_coverage_kernel
    cached = triton.Config({'BK': cached_bk}, num_warps=4, num_stages=1)
    y = torch.zeros(1, dtype=torch.int32, device=device)
    key = AutotuneKey.build(tuner.arg_names, tuner.keys, (y,), {'K': K})
    monkeypatch.setattr(cache_module, 'FLA_CACHE_MODE', FlaCacheMode.DISABLED)

    def no_disk_lookup(*args):
        raise AssertionError('an in-process cache hit must not read the disk cache')

    monkeypatch.setattr(cache_module, 'load_cached_config', no_disk_lookup)
    monkeypatch.setattr(tuner, 'cache', {key.autotune_key: cached})

    # positional launch: the key must still resolve K for the prune
    tuner[(1,)](y, K)
    assert tuner.best_config == cached
    assert y.item() == cached_bk


@pytest.mark.parametrize(('m890', 'stages', 'accepted'), [(True, 2, False), (True, 1, True), (False, 2, True)])
def test_ppu_dhu_cached_tile(monkeypatch, m890, stages, accepted):
    from fla.ops.common.backends.ppu import chunk_delta_h

    monkeypatch.setattr(chunk_delta_h, 'IS_PPU_M890', m890)
    monkeypatch.setattr(chunk_delta_h, 'IS_PPU_810E', not m890)
    tuner = chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64.fn
    tile = triton.Config({'BK': 32, 'BV': 128}, num_warps=4, num_stages=stages)
    key = AutotuneKey(autotune_key=(128,))
    monkeypatch.setattr(tuner, 'cache', {key.autotune_key: tile})
    monkeypatch.setattr(cache_module, 'load_cached_config', lambda *args: {
        'kwargs': tile.kwargs, 'num_warps': 4, 'num_stages': stages, 'num_ctas': 1,
    })
    tuner.maybe_load_cached_config(key, {}, {'K': 128, 'HV': 16})
    assert (key.autotune_key in tuner.cache) is accepted
    assert bool(_prune_dhu_configs([tile], {'K': 128})) is accepted


@pytest.mark.parametrize('K', [64, 128, 192, 193, 256])
@pytest.mark.parametrize('bk', [None, 32, 64, 128])
def test_ppu_dqkwg_cached_tile_fits_dg(monkeypatch, K, bk):
    from fla.ops.common.backends.ppu import chunk_o

    tuner = chunk_o.chunk_bwd_kernel_dqkwg.fn
    kw = {'BV': 128}
    if bk is not None:
        kw['BK'] = bk
    key = AutotuneKey(autotune_key=(K,))
    monkeypatch.setattr(tuner, 'cache', {})
    monkeypatch.setattr(cache_module, 'load_cached_config', lambda *args: {
        'kwargs': kw, 'num_warps': 8, 'num_stages': 5, 'num_ctas': 1,
    })
    tuner.maybe_load_cached_config(key, {'K': K}, {})
    assert (key.autotune_key in tuner.cache) == (bk == 128 or (bk == 64 and K <= 192))
    for tile in chunk_o._prune_dqkwg_configs(tuner.configs, {}, K=K):
        assert triton.cdiv(K, tile.kwargs['BK']) <= triton.cdiv(K, chunk_o._DQKWG_BK_MIN)


@pytest.mark.parametrize('positional', [False, True])
def test_external_tile_cannot_override_launch_args(monkeypatch, positional):
    tuner = _cached_coverage_kernel
    key = AutotuneKey(autotune_key=(128,))
    monkeypatch.setattr(tuner, 'cache', {key.autotune_key: tuner.configs[0]})
    monkeypatch.setattr(cache_module, 'load_cached_config', lambda *args: {
        'kwargs': {'BK': 64}, 'num_warps': 4, 'num_stages': 1, 'num_ctas': 1,
    })
    args, kwargs = ({'BK': 64}, {}) if positional else ({}, {'BK': 64})
    tuner.maybe_load_cached_config(key, args, dict(kwargs, K=128))
    assert key.autotune_key not in tuner.cache


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize(('devices', 'supported'), [
    ([('PPU-ZW810E', (8, 0))], True),
    ([('ZW-M890P', (8, 9))] * 2, True),
    ([('NVIDIA L20X', (8, 9))], False),
    ([('ZW-M890P', (8, 9)), ('NVIDIA L20X', (8, 9))], False),
    ([('ZW-OTHER', (8, 9))], False),
])
def test_ppu_fast_autotune_selection(monkeypatch, devices, supported, enabled):
    import runpy

    from fla.utils import hardware

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: len(devices))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: devices[i][0])
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda i: devices[i][1])
    monkeypatch.setattr(hardware, 'IS_PPU', hardware._ppu_model() is not None)
    monkeypatch.setenv('FLA_AUTOTUNE_FAST', '1' if enabled else '0')
    monkeypatch.setenv('FLA_CACHE_MODE', 'disabled')
    # Evaluate the import-time policy without replacing the live module or launching Triton.
    module = runpy.run_path(cache_module.__file__)
    cls = module['CachedAutotuner']
    tuner = object.__new__(cls)
    tuner.arg_names = []
    tuner.keys = []
    tuner.configs = [object(), object()]
    tuner.cache = {}
    tuner.early_config_prune = lambda configs, args: configs[1:]
    monkeypatch.setattr(module['Autotuner'], 'run', lambda self: self.cache.get(()))
    assert tuner.run() is (tuner.configs[1] if enabled and supported else None)
