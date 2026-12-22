# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Regression tests for the guarded int32 chunk-local indexing in fwd_h.

The original unconditional narrowing (681ff850) overflowed on three index
families once packed batches grew: i_nh*K*V state-buffer offsets,
bos/eos/boh-derived varlen offsets, and i_t*HV*K*V chunk offsets. The guarded
build enables int32 only when the host-side bound proof (_narrow_chunk_idx_ok)
keeps every chunk-local index product below 2^31; everything else keeps the
64-bit wide-address arithmetic.

Guard unit tests run on any host. Board tests (PPU only) verify:
- narrow vs forced-wide fwd_h are bit-identical under a pinned config;
- the launched NARROW_IDX constexpr matches the guard decision (launch probe);
- overflow shapes run the wide path and stay numerically correct.
"""

import pytest
import torch
import triton

from fla.ops.common.backends.ppu import chunk_delta_h as ppu_h
from fla.ops.common.backends.ppu.chunk_delta_h import _narrow_chunk_idx_ok
from fla.utils import IS_PPU, assert_close, device

LIM = 2**31


@pytest.mark.parametrize(
    ('N', 'T_total', 'H', 'HV', 'K', 'V', 'BT', 'NT', 'narrow'),
    [
        # production shapes: the guard must enable the narrowing
        pytest.param(8, 8 * 4096, 24, 24, 64, 128, 64, 64, True, id='shapeA-dense'),
        pytest.param(1, 8192, 12, 24, 64, 128, 64, 136, True, id='packed-8k'),
        # family 1: i_nh*K*V state-buffer offset, N*HV*K*V straddling 2^31
        pytest.param(4095, 4095 * 16, 32, 32, 128, 128, 64, 1, True, id='fam1-below'),
        pytest.param(4096, 4096 * 16, 32, 32, 128, 128, 64, 1, False, id='fam1-at-limit'),
        # family 3: i_t*HV*K*V chunk offset, NT*HV*K*V straddling 2^31
        pytest.param(1, 4095 * 64, 32, 32, 128, 128, 64, 4095, True, id='fam3-below'),
        pytest.param(1, 4096 * 64, 32, 32, 128, 128, 64, 4096, False, id='fam3-at-limit'),
        # family 2: bos/eos-derived offsets. The gate-index bound is dominated
        # by the stricter token-row bound (K, V >= 1), so a token count that
        # would overflow bos*HV also trips the row-offset term.
        pytest.param(1, LIM // 32, 8, 32, 128, 128, 64, LIM // 32 // 64, False, id='fam2-large-T'),
        # long-T gauntlet shape (T=65600 >= 65537, HV=128): family 3 trips
        pytest.param(1, 65600, 128, 128, 128, 128, 64, 1025, False, id='longT-HV128'),
    ],
)
def test_narrow_guard_families(N, T_total, H, HV, K, V, BT, NT, narrow):
    assert _narrow_chunk_idx_ok(N, T_total, H, HV, K, V, BT, NT) is narrow


def _pin_fwd_h(monkeypatch):
    """Pin one fwd_h config so narrow/wide runs share the exact same tile."""
    tuner = ppu_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    cfg = triton.Config({'BV': 32, 'BK': 64}, num_warps=4, num_stages=2)
    monkeypatch.setattr(tuner, 'configs', [cfg])
    monkeypatch.setattr(tuner, 'cache', {})
    return tuner


def _spy_narrow(monkeypatch):
    """Capture the NARROW_IDX constexpr actually reaching the kernel launch."""
    fn = ppu_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    seen = []
    orig = fn.run

    def spy(*a, **kw):
        seen.append(kw.get('NARROW_IDX'))
        return orig(*a, **kw)

    monkeypatch.setattr(fn, 'run', spy)
    return seen


@pytest.mark.skipif(not IS_PPU, reason='PPU fwd_h index-width guard')
@pytest.mark.parametrize('state_v_first', [False, True], ids=['kv', 'vf'])
@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize('scale', [1.0, 8.0], ids=['normal', 'illcond'])
def test_fwd_h_narrow_matches_wide_bit_exact(state_v_first, varlen, scale, monkeypatch):
    torch.manual_seed(42)
    BT, H, HV, K, V = 64, 2, 4, 64, 128
    if varlen:
        cu = torch.tensor([0, 64, 192, 256], dtype=torch.long, device=device)
        B, T, N = 1, 256, 3
    else:
        cu, B, T, N = None, 2, 256, 2
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device) * scale
    w = torch.randn(B, T, HV, K, dtype=torch.bfloat16, device=device) * scale
    u = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * scale
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device)
    args = dict(k=k, w=w, u=u, g=g, initial_state=h0, output_final_state=True,
                chunk_size=BT, cu_seqlens=cu, state_v_first=state_v_first)

    _pin_fwd_h(monkeypatch)
    seen = _spy_narrow(monkeypatch)
    out_narrow = ppu_h.chunk_gated_delta_rule_fwd_h_ppu(**args)
    assert seen and all(v is True for v in seen)
    with monkeypatch.context() as patch:
        patch.setattr(ppu_h, '_narrow_chunk_idx_ok', lambda *a, **kw: False)
        seen.clear()
        out_wide = ppu_h.chunk_gated_delta_rule_fwd_h_ppu(**args)
        assert seen and all(v is False for v in seen)
    for name, a, b in zip(('h', 'v_new', 'final_state'), out_narrow, out_wide):
        assert torch.equal(a, b), f'{name} differs between narrow and wide index paths'


@pytest.mark.skipif(not IS_PPU, reason='PPU fwd_h index-width guard')
def test_fwd_h_overflow_family1_wide_matches_narrow_halves(monkeypatch):
    """N*HV*K*V == 2^31: the full batch must run wide; two half-batches stay
    below the limit and run narrow. Per-document independence makes the narrow
    halves a bit-exact cross-check of the wide launch."""
    torch.manual_seed(42)
    BT, H, HV, K, V = 64, 32, 32, 128, 128
    n_docs, doc_len = 4096, 16
    T = n_docs * doc_len
    cu = torch.arange(n_docs + 1, dtype=torch.long, device=device) * doc_len
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(1, T, HV, K, dtype=torch.bfloat16, device=device)
    u = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1

    _pin_fwd_h(monkeypatch)
    seen = _spy_narrow(monkeypatch)
    h, vn, _ = ppu_h.chunk_gated_delta_rule_fwd_h_ppu(
        k=k, w=w, u=u, g=g, output_final_state=False, chunk_size=BT, cu_seqlens=cu)
    assert seen and all(v is False for v in seen)
    assert torch.isfinite(h.float()).all()

    half = n_docs // 2
    parts = []
    for lo, hi in [(0, half), (half, n_docs)]:
        seen.clear()
        ph, pvn, _ = ppu_h.chunk_gated_delta_rule_fwd_h_ppu(
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            u=u[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            output_final_state=False, chunk_size=BT,
            cu_seqlens=torch.arange(hi - lo + 1, dtype=torch.long, device=device) * doc_len)
        assert seen and all(v is True for v in seen)
        parts.append((ph, pvn))
    assert torch.equal(torch.cat([p[0] for p in parts], dim=1), h)
    assert torch.equal(torch.cat([p[1] for p in parts], dim=1), vn)


def _fwd_h_ref(k, w, u, g, chunk_size=64):
    """Torch baseline for fwd_h (state_v_first=False, USE_G, no initial state)."""
    B, T, H, K = k.shape
    HV, V, BT = u.shape[2], u.shape[3], chunk_size
    assert T % BT == 0
    NT = T // BT
    k_hv = k.repeat_interleave(HV // H, dim=2) if HV != H else k
    h_all = torch.zeros(B, NT, HV, K, V, dtype=k.dtype, device=k.device)
    v_new = torch.zeros(B, T, HV, V, dtype=u.dtype, device=u.device)
    h_state = torch.zeros(B, HV, K, V, device=k.device)
    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        h_all[:, it] = h_state.to(k.dtype)
        w_c, u_c, k_c = w[:, s:e].float(), u[:, s:e].float(), k_hv[:, s:e].float()
        b_v = u_c - torch.einsum('bthk,bhkv->bthv', w_c, h_state)
        v_new[:, s:e] = b_v.to(u.dtype)
        g_c = g[:, s:e].float()
        g_last = g_c[:, -1]
        b_v = b_v * torch.exp2(g_last[:, None, :, None] - g_c[:, :, :, None])
        h_state = h_state * torch.exp2(g_last)[:, :, None, None]
        h_state = h_state + torch.einsum('bthk,bthv->bhkv', k_c, b_v)
    return h_all, v_new, h_state


@pytest.mark.skipif(not IS_PPU, reason='PPU fwd_h index-width guard')
def test_fwd_h_overflow_family3_longT_wide_correct(monkeypatch):
    """T=65600 (>= 65537), HV=128: NT*HV*K*V > 2^31 forces the wide path.
    A single long document cannot be split into independent halves, so the
    wide launch is checked against the torch recurrence baseline instead."""
    torch.manual_seed(42)
    BT, H, HV, K, V = 64, 128, 128, 128, 128
    T = 65600
    # Contractive inputs for the 1025-chunk recurrence: with randn-scale k/w
    # the chunk update (decay*I - k^T w) has spectral radius >> 1 and both the
    # kernel and the baseline diverge to NaN. Scales 0.05 keep the state
    # bounded (verified max|h| ~ 4.2 over the full shape) while the w@h
    # correction stays well above bf16 resolution.
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device) * 0.05
    w = torch.randn(1, T, HV, K, dtype=torch.bfloat16, device=device) * 0.05
    u = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    # Realistic log-decay gate: monotonically decreasing within each chunk,
    # reset at chunk boundaries. A randn gate would compound exp2(g_last) > 1
    # over 1025 chunks and overflow both the kernel and the baseline to NaN.
    decay = torch.rand(1, T // BT, BT, HV, device=device) * 0.01
    g = -torch.cumsum(decay, dim=2).view(1, T, HV)

    _pin_fwd_h(monkeypatch)
    seen = _spy_narrow(monkeypatch)
    h, vn, fs = ppu_h.chunk_gated_delta_rule_fwd_h_ppu(
        k=k, w=w, u=u, g=g, output_final_state=True, chunk_size=BT)
    assert seen and all(v is False for v in seen)

    h_ref, vn_ref, fs_ref = _fwd_h_ref(k, w, u, g, BT)
    assert_close('h', h_ref, h, 0.005)
    assert_close('v_new', vn_ref, vn, 0.005)
    assert_close('final_state', fs_ref, fs, 0.005)