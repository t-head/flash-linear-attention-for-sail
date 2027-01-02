# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Per-kernel tests for the Gated Delta Net (GDN) Triton kernels.

Each test compares a single Triton kernel against a pure-PyTorch (torch) baseline
that implements the same math, so that every kernel can be validated in isolation.
"""

import pytest
import torch
import torch.nn.functional as F
import triton

from fla.ops.common.backends.ppu.chunk_delta_h import _prune_dhu_configs
from fla.ops.common.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_dhu,
    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64,
    chunk_gated_delta_rule_fwd_h,
)
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, wy_fast
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.gate import gdn_gate_bwd, gdn_gate_chunk_cumsum, gdn_gate_fwd
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.ppu import group_heads_sum_kernel, sum_group_heads
from fla.utils import IS_NVIDIA_BLACKWELL, IS_PPU, IS_PPU_810E, IS_PPU_M890, assert_close, device


@pytest.fixture(autouse=True)
def _strict_ppu_precision(monkeypatch):
    # Keep tolerance violations fatal in this suite even when the CI runner sets FLA_CI_ENV=1.
    if IS_PPU:
        monkeypatch.setattr('fla.utils.testing.FLA_CI_ENV', False)


def _make_wy_inverse(B: int, T: int, HV: int, BT: int, dtype: torch.dtype) -> torch.Tensor:
    """Build a realistic per-chunk (I + strictly-lower-triangular)^{-1} matrix A.

    Shape: [B, T, HV, BT]. Within each chunk of length BT, A is lower-triangular
    with 1s on the diagonal and small random values below the diagonal.
    """
    A = torch.randn(B, T, HV, BT, dtype=dtype, device=device) * 0.1
    mask = torch.tril(torch.ones(BT, BT, device=device, dtype=dtype)).view(1, BT, 1, BT)
    eye = torch.eye(BT, device=device, dtype=dtype).view(1, BT, 1, BT)
    for it in range(0, T, BT):
        A[:, it:it + BT] = A[:, it:it + BT] * mask + eye
    return A


def _make_gate(B: int, T: int, HV: int, chunk_size: int = 64) -> torch.Tensor:
    """Build a realistic GDN log-space chunk-cumsum gate (monotonically
    decreasing within each chunk, reset at chunk boundaries), matching what the
    real GDN op feeds into the chunk kernels. Generated via the already-tested
    `gdn_gate_chunk_cumsum` so the values are faithful to the kernel's contract.
    """
    raw = torch.randn(B, T, HV, device=device)
    A_log = torch.randn(HV, device=device)
    g = gdn_gate_chunk_cumsum(raw, A_log, chunk_size=chunk_size, scale=1.0 / 0.6931471805599453)
    return g.float()


def recompute_w_u_fwd_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch baseline for `recompute_w_u_fwd_kernel`.

    For each chunk [i_t*BT, (i_t+1)*BT):
        u[t] = sum_s A[t, s] * (v[s] * beta[s])
        w[t] = sum_s A[t, s] * (k[s] * beta[s] [* exp2(g[s])])

    where `s` indexes the position within the chunk. For GVA (HV > H), each key
    head is shared by `HV // H` value heads. A tail shorter than BT keeps the
    columns it owns.
    """
    B, T, H, K = k.shape
    HV = v.shape[2]
    V = v.shape[3]
    BT = A.shape[-1]

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    w = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device)
    u = torch.empty(B, T, HV, V, dtype=v.dtype, device=v.device)

    beta_f = beta.float()
    g_f = torch.exp2(g.float()) if g is not None else None

    for it in range(0, T, BT):
        s, e = it, min(it + BT, T)
        n = e - s
        # [B, n, HV, n] -> [B, HV, n, n]
        A_c = A[:, s:e, :, :n].permute(0, 2, 1, 3).float()

        v_c = v[:, s:e].float() * beta_f[:, s:e, :, None]
        v_c = v_c.permute(0, 2, 1, 3)  # [B, HV, n, V]
        u_c = torch.matmul(A_c, v_c)  # [B, HV, n, V]
        u[:, s:e] = u_c.permute(0, 2, 1, 3).to(v.dtype)

        k_c = k_hv[:, s:e].float() * beta_f[:, s:e, :, None]
        if g_f is not None:
            k_c = k_c * g_f[:, s:e, :, None]
        k_c = k_c.permute(0, 2, 1, 3)  # [B, HV, n, K]
        w_c = torch.matmul(A_c, k_c)  # [B, HV, n, K]
        w[:, s:e] = w_c.permute(0, 2, 1, 3).to(k.dtype)

    return w, u


def recompute_w_u_fwd_varlen_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence torch baseline for varlen `recompute_w_u_fwd`."""
    assert k.shape[0] == 1
    w = k.new_empty(k.shape[0], k.shape[1], v.shape[2], k.shape[-1])
    u = torch.empty_like(v)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        g_seq = g[:, s:e] if g is not None else None
        w_seq, u_seq = recompute_w_u_fwd_ref(k[:, s:e], v[:, s:e], beta[:, s:e], A[:, s:e], g_seq)
        w[:, s:e] = w_seq
        u[:, s:e] = u_seq
    return w, u


def prepare_wy_repr_bwd_varlen_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Per-sequence torch baseline for varlen `prepare_wy_repr_bwd`."""
    assert k.shape[0] == 1
    dk = k.new_zeros(k.shape)
    dv = torch.zeros_like(v)
    db = torch.zeros_like(beta)
    dg = None if g is None else torch.zeros_like(g)
    for i in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        g_seq = g[:, s:e] if g is not None else None
        dk_seq, dv_seq, db_seq, dg_seq = prepare_wy_repr_bwd_ref(
            k[:, s:e], v[:, s:e], beta[:, s:e], A[:, s:e],
            dw[:, s:e], du[:, s:e], g_seq, chunk_size,
        )
        dk[:, s:e] = dk_seq
        dv[:, s:e] = dv_seq
        db[:, s:e] = db_seq
        if dg is not None:
            dg[:, s:e] = dg_seq
    return dk, dv, db, dg


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, False, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
        ]
    ],
)
def test_recompute_w_u_fwd(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    A = _make_wy_inverse(B, T, HV, BT, dtype)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    w_ref, u_ref = recompute_w_u_fwd_ref(k, v, beta, A, g)
    w_tri, u_tri = recompute_w_u_fwd(k, v, beta, A, g)

    assert_close('u', u_ref, u_tri, 0.005)
    assert_close('w', w_ref, w_tri, 0.005)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'varlen', 'use_g'),
    [
        pytest.param(H, HV, D, varlen, use_g,
                     id=f"H{H}-HV{HV}-D{D}-{'varlen' if varlen else 'dense'}-use_g{use_g}")
        for (H, HV, D, varlen, use_g) in [
            (2, 2, 64, False, True),    # D=64: BV=128 (810E) / BK=BV=128 (M890P) are masked
            (2, 4, 64, False, False),   # D=64 GVA (HV > H), ungated
            (1, 1, 128, False, True),   # D=128: 128-column tiles are exact, K splits in two
            (2, 2, 64, True, True),     # varlen D=64: masked 128-column tiles
            (2, 4, 64, True, False),    # varlen D=64 GVA, ungated
        ]
    ] + [
        # Grouped BF16 D=128 shapes reach the head-group tiles on both PPU boards: M890P's
        # LOCAL_ROWS at HV <= 6 on the BK=BV=128 tile and PAIRED_COLUMNS at HV in (6, 32] on
        # the BK=BV=64 tile; 810E's AIU inverse load on the BK=BV=64 tile (when AIU staging
        # is on) and EARLY_GATE on the BV=128 tile.
        pytest.param(H, HV, 128, varlen, True,
                     id=f"H{H}-HV{HV}-D128-{'varlen' if varlen else 'dense'}-use_gTrue",
                     marks=pytest.mark.skipif(not (IS_PPU_M890 or IS_PPU_810E),
                                              reason='PPU head-group tiles'))
        for (H, HV, varlen) in [
            (2, 6, False), (2, 8, False), (4, 16, False),
            (2, 6, True), (2, 8, True), (4, 16, True),
        ]
    ],
)
def test_recompute_w_u_fwd_each_config(
    H: int,
    HV: int,
    D: int,
    varlen: bool,
    use_g: bool,
    monkeypatch,
):
    """Validate every tile the board may pick, not just the first one FLA_AUTOTUNE_FAST pins.

    The numerical tests above only exercise the pinned first config, leaving each
    board's second tile (e.g. the masked 128-column tiles at D=64) untested in CI.
    """
    torch.manual_seed(42)
    BT = 64
    dtype = torch.bfloat16
    if varlen:
        cu_seqlens = torch.LongTensor([0, 64, 128]).to(device)
        B, T = 1, cu_seqlens[-1].item()
    else:
        cu_seqlens, B, T = None, 2, 128
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    A = _make_wy_inverse(B, T, HV, BT, dtype)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    if varlen:
        w_ref, u_ref = recompute_w_u_fwd_varlen_ref(k, v, beta, A, g, cu_seqlens)
    else:
        w_ref, u_ref = recompute_w_u_fwd_ref(k, v, beta, A, g)

    if IS_PPU:
        from fla.ops.gated_delta_rule.backends.ppu import wy_fast as ppu_wy_fast
        tuner = ppu_wy_fast.recompute_w_u_fwd_kernel.fn
    else:
        tuner = wy_fast.recompute_w_u_fwd_kernel.fn
    # checked one by one: autotune must not be trusted to land on a safe config by luck
    configs = tuner.configs if IS_PPU else [None]
    for config in configs:
        with monkeypatch.context() as patch:
            if config is not None:
                patch.setattr(tuner, 'configs', [config])
                patch.setattr(tuner, 'cache', {})
            w_tri, u_tri = recompute_w_u_fwd(k, v, beta, A, g, cu_seqlens=cu_seqlens)
            if config is not None:
                assert tuner.best_config is config

        assert_close('u', u_ref, u_tri, 0.005)
        assert_close('w', w_ref, w_tri, 0.005)


def chunk_kkt_solve_ref(
    k: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_exp2: bool = True,
) -> torch.Tensor:
    """Torch baseline for `chunk_gated_delta_rule_fwd_kkt_solve_kernel`.

    For each chunk:
        L[i, j] = beta[i] * <k[i], k[j]> * exp2(g[i] - g[j])   (i > j)
        L[i, j] = 0                                              (i <= j)
        A = (I + L)^{-1}

    A tail shorter than `chunk_size` is inverted over the rows it owns.
    """
    B, T, H, K = k.shape
    HV = beta.shape[2]
    BT = chunk_size

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    A_out = torch.zeros(B, T, HV, BT, dtype=k.dtype, device=k.device)
    m = torch.tril(torch.ones(BT, BT, device=k.device), diagonal=-1)

    for it in range(0, T, BT):
        s, e = it, min(it + BT, T)
        n = e - s
        m_c = m[:n, :n]
        I = torch.eye(n, device=k.device, dtype=torch.float32)
        k_c = k_hv[:, s:e].float().permute(0, 2, 1, 3)  # [B, HV, n, K]
        kkt = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, HV, n, n]

        if g is not None:
            g_c = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, n]
            gdiff = g_c[:, :, :, None] - g_c[:, :, None, :]  # [B, HV, n, n]
            # strictly mask the upper-triangular part to 0 *before* exp2, so that
            # exp2 never sees a large positive value (which would overflow to inf
            # and turn into NaN after the zero mask is applied).
            gate = torch.exp2(gdiff.masked_fill(~m_c.bool(), 0.0)) if use_exp2 \
                else torch.exp(gdiff.masked_fill(~m_c.bool(), 0.0))
        else:
            gate = 1.0

        beta_c = beta[:, s:e].float().permute(0, 2, 1)  # [B, HV, n]
        L = kkt * gate * beta_c[:, :, :, None] * m_c
        A_c = torch.linalg.inv(I + L)  # [B, HV, n, n]
        A_out[:, s:e, :, :n] = A_c.permute(0, 2, 1, 3).to(k.dtype)

    return A_out


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_kkt_solve(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.nn.functional.normalize(k, p=2, dim=-1)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    A_ref = chunk_kkt_solve_ref(k, g, beta, BT)
    # `chunk_gated_delta_rule_fwd_kkt_solve_kernel` is launched inside the
    # supported wrapper (for chunk_size == 64); only its A output is checked here.
    # The kernel always uses exp2 for the gate on main.
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    _, _, A_tri = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        chunk_size=BT,
    )

    assert_close('A', A_ref, A_tri, 0.005)


def _kkt_solve_ref_fp64(
    k: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Float64 `(I + L)^{-1}` per chunk, laid out like the kernel's A output.

    Unlike `chunk_kkt_solve_ref` the accumulator is float64, and a chunk is
    inverted over the rows it actually owns, so a sequence tail shorter than
    `chunk_size` is supported.
    """
    B, T, H, _ = k.shape
    HV = beta.shape[2]
    BT = chunk_size
    k = k.double()
    if HV != H:
        k = k.repeat_interleave(HV // H, dim=2)
    beta = beta.double()
    g = None if g is None else g.double()

    m = torch.tril(torch.ones(BT, BT, dtype=torch.bool, device=k.device), diagonal=-1)
    A_out = torch.zeros(B, T, HV, BT, dtype=torch.float64, device=k.device)
    if cu_seqlens is None:
        spans = [(b, 0, T) for b in range(B)]
    else:
        assert B == 1
        spans = [(0, int(cu_seqlens[i]), int(cu_seqlens[i + 1]))
                 for i in range(len(cu_seqlens) - 1)]

    for b, bos, eos in spans:
        for s in range(bos, eos, BT):
            e = min(s + BT, eos)
            n = e - s
            k_c = k[b:b + 1, s:e].permute(0, 2, 1, 3)  # [1, HV, n, K]
            kkt = torch.matmul(k_c, k_c.transpose(-1, -2))
            if g is not None:
                g_c = g[b:b + 1, s:e].permute(0, 2, 1)
                gdiff = g_c[..., :, None] - g_c[..., None, :]
                gate = torch.exp2(gdiff.masked_fill(~m[:n, :n], 0.0))
            else:
                gate = 1.0
            beta_c = beta[b:b + 1, s:e].permute(0, 2, 1)
            L = kkt * gate * beta_c[..., :, None] * m[:n, :n]
            X = torch.linalg.inv(torch.eye(n, dtype=torch.float64, device=k.device) + L)
            A_out[b, s:e, :, :n] = X.permute(0, 2, 1, 3)
    return A_out


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'chunk_size'),
    [
        pytest.param(1, 256, 2, 2, 128, 64, id='dense'),
        pytest.param(1, 173, 2, 2, 128, 64, id='tail'),
    ],
)
def test_chunk_kkt_solve_correlated_keys_high_beta(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    chunk_size: int,
):
    """beta -> 2 with identical keys, the corner where blocking the inverse matters.

    Every key is the same unit vector, so each intra-chunk Gram matrix is all ones
    and L is a constant strictly-lower matrix scaled by beta. Solving a 16x16
    diagonal block by one nilpotent doubling of the whole block cancels in fp32:
    the [15, 0] entry of the inverse lands on -0.719 instead of -0.7849, and the
    solved A drifts by 0.56 RMS-relative instead of 0.9%. Inverting the same block
    in two 8x8 levels has to stay within bf16 rounding of the float64 solve.
    """
    torch.manual_seed(42)
    beta_eff = 1.9375  # 31/16; 2 * sigmoid() reaches, but never exceeds, 2
    k = torch.full((B, T, H, D), D ** -0.5, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, HV, D, dtype=torch.bfloat16, device=device)
    beta = torch.full((B, T, HV), beta_eff, dtype=torch.bfloat16, device=device)
    g = torch.zeros(B, T, HV, dtype=torch.float32, device=device)

    A_ref = _kkt_solve_ref_fp64(k, g, beta, chunk_size=chunk_size)
    _, _, A_tri = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        chunk_size=chunk_size,
    )

    assert_close('A', A_ref.float(), A_tri.float(), 0.02)


@pytest.mark.skipif(not IS_PPU_M890, reason='M890P paired diagonal inverse')
@pytest.mark.parametrize('cu_seqlens', [None, [0, 96, 173]], ids=['dense', 'packed'])
def test_chunk_kkt_solve_correlated_keys_high_beta_grouped(cu_seqlens, monkeypatch):
    """`PAIR_DIAGONALS` batches two diagonal inverses, which needs BK=32 with H < HV at K=128.

    The test above pins H == HV, so the paired path is never reached there.
    """
    from fla.ops.gated_delta_rule.backends.ppu.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel

    torch.manual_seed(42)
    B, T, H, HV, D, BT = 1, 173, 2, 8, 128, 64
    beta_eff = 1.9375
    k = torch.full((B, T, H, D), D ** -0.5, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, HV, D, dtype=torch.bfloat16, device=device)
    beta = torch.full((B, T, HV), beta_eff, dtype=torch.bfloat16, device=device)
    g = torch.zeros(B, T, HV, dtype=torch.float32, device=device)
    cu = None if cu_seqlens is None else torch.LongTensor(cu_seqlens).to(device)

    A_ref = _kkt_solve_ref_fp64(k, g, beta, cu_seqlens=cu, chunk_size=BT)

    tuner = chunk_gated_delta_rule_fwd_kkt_solve_kernel.fn
    configs = [c for c in tuner.configs if c.kwargs['BK'] == 32]
    assert configs
    for config in configs:
        with monkeypatch.context() as patch:
            patch.setattr(tuner, 'configs', [config])
            patch.setattr(tuner, 'cache', {})
            _, _, A_tri = chunk_gated_delta_rule_fwd_intra(
                k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_size=BT,
            )
            assert tuner.best_config is config

        assert_close('A', A_ref.float(), A_tri.float(), 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'cu_seqlens'),
    [
        pytest.param(1, 173, 2, 2, 64, None, id='tail'),
        pytest.param(1, 192, 2, 2, 64, [0, 155, 192], id='varlen'),
    ],
)
def test_chunk_kkt_solve_writes_every_A_element(
    monkeypatch: pytest.MonkeyPatch,
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int] | None,
):
    """`A` is allocated with `torch.empty`, so no stale pool bytes may survive.

    Rows past the end of a chunk or of a sequence belong to no chunk result, yet
    the kernel must still write them. Running the same call on a zero-filled
    allocation therefore has to reproduce the `torch.empty` result exactly.
    """
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    k = F.normalize(k, p=2, dim=-1)
    v = torch.randn(B, T, HV, D, dtype=torch.bfloat16, device=device)
    beta = torch.rand(B, T, HV, dtype=torch.bfloat16, device=device).sigmoid()
    g = _make_gate(B, T, HV, BT)
    cu = None if cu_seqlens is None else torch.LongTensor(cu_seqlens).to(device)

    w0, u0, A0 = chunk_gated_delta_rule_fwd_intra(
        k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_size=BT,
    )
    monkeypatch.setattr(torch, 'empty', torch.zeros)
    w1, u1, A1 = chunk_gated_delta_rule_fwd_intra(
        k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_size=BT,
    )

    assert torch.equal(A0, A1), 'A holds elements that the kernel never writes'
    assert torch.equal(w0, w1) and torch.equal(u0, u1)


def gdn_gate_fwd_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch baseline for `gdn_gate_fwd_kernel`: yg = -exp(A_log) * softplus(g + dt_bias)."""
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.float()
    return -torch.exp(A_log.float()) * F.softplus(x)


def gdn_gate_chunk_cumsum_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
    dt_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch baseline for `gdn_gate_chunk_cumsum_scalar_kernel` (forward, REVERSE=False).

    Computes the per-chunk cumulative sum of the gate activation.
    """
    gate = gdn_gate_fwd_ref(g, A_log, dt_bias)  # [B, T, H]
    B, T, H = g.shape
    BT = chunk_size
    assert T % BT == 0
    o = torch.cumsum(gate.reshape(B, T // BT, BT, H), dim=2).reshape(B, T, H)
    if scale is not None:
        o = o * scale
    return o


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, use_bias, dtype,
                     id=f"B{B}-T{T}-H{H}-use_bias{use_bias}-{dtype}")
        for (B, T, H, use_bias, dtype) in [
            (2, 128, 4, False, torch.bfloat16),
            (2, 128, 4, True, torch.bfloat16),
            (1, 256, 8, True, torch.float32),
        ]
    ],
)
def test_gdn_gate_fwd(B: int, T: int, H: int, use_bias: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None

    ref = gdn_gate_fwd_ref(g, A_log, dt_bias).to(dtype)
    tri = gdn_gate_fwd(g, A_log, dt_bias, output_dtype=dtype)

    assert_close('yg', ref, tri, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size', 'use_scale', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, chunk_size, use_scale, use_bias, dtype,
                     id=f"B{B}-T{T}-H{H}-BT{chunk_size}-scale{use_scale}-bias{use_bias}-{dtype}")
        for (B, T, H, chunk_size, use_scale, use_bias, dtype) in [
            (2, 128, 4, 64, False, False, torch.float32),
            (2, 128, 4, 64, True, True, torch.float32),
            (1, 256, 8, 64, True, False, torch.float32),
        ]
    ],
)
def test_gdn_gate_chunk_cumsum(
    B: int,
    T: int,
    H: int,
    chunk_size: int,
    use_scale: bool,
    use_bias: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None
    scale = 1.442695041 if use_scale else None  # RCP_LN2

    ref = gdn_gate_chunk_cumsum_ref(g, A_log, chunk_size, scale, dt_bias).to(dtype)
    tri = gdn_gate_chunk_cumsum(
        g=g,
        A_log=A_log,
        chunk_size=chunk_size,
        scale=scale,
        dt_bias=dt_bias,
        output_dtype=dtype,
    )

    assert_close('g_cumsum', ref, tri, 0.005)


def chunk_fwd_o_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Torch baseline for `chunk_fwd_kernel_o`.

    For each chunk [i_t*BT, (i_t+1)*BT) with hidden state h[i_t] (shape [K, V]):
        o_inter[t] = (q[t] @ h[i_t]) * exp2(g[t])
        A[t, s]    = (q[t] @ k[s]) * exp2(g[t] - g[s])   (s <= t)
        o_intra[t] = sum_{s <= t} A[t, s] * v[s]
        o[t]       = (o_inter[t] + o_intra[t]) * scale
    """
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    if HV != H:
        q_hv = q.repeat_interleave(HV // H, dim=2)
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q, k

    o = torch.empty(B, T, HV, V, dtype=v.dtype, device=v.device)
    m = torch.tril(torch.ones(BT, BT, device=v.device))

    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        q_c = q_hv[:, s:e].float()  # [B, BT, HV, K]
        k_c = k_hv[:, s:e].float()
        v_c = v[:, s:e].float()
        h_c = h[:, it].float()      # [B, HV, K, V]

        # inter-chunk: (q @ h) * exp2(g)
        o_inter = torch.einsum('bthk,bhkv->bthv', q_c, h_c)
        if g is not None:
            g_c = g[:, s:e].float()
            o_inter = o_inter * torch.exp2(g_c)[:, :, :, None]

        # intra-chunk attention scores
        scores = torch.matmul(q_c.permute(0, 2, 1, 3), k_c.permute(0, 2, 1, 3).transpose(-1, -2))
        if g is not None:
            g_ch = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
            gdiff = g_ch[:, :, :, None] - g_ch[:, :, None, :]
            scores = scores * torch.exp2(gdiff.masked_fill(~m.bool(), 0.0))
        scores = scores * m

        o_intra = torch.matmul(scores, v_c.permute(0, 2, 1, 3))  # [B, HV, BT, V]
        o_c = (o_inter.permute(0, 2, 1, 3) + o_intra) * scale
        o[:, s:e] = o_c.permute(0, 2, 1, 3).to(v.dtype)

    return o


def chunk_fwd_o_varlen_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    cu_seqlens: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Torch baseline for `chunk_fwd_kernel_o` under `cu_seqlens`.

    Same per-chunk math as `chunk_fwd_o_ref`, walked over the flat
    (sequence, intra-sequence chunk) list the kernel reads from `chunk_indices`,
    with `h` indexed by that global chunk position. A ragged tail is sliced to
    its valid token count instead of padded.
    """
    _, T, H, K = q.shape
    HV = v.shape[2]
    BT = chunk_size
    assert cu_seqlens[-1].item() == T

    if HV != H:
        q_hv = q.repeat_interleave(HV // H, dim=2)
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q, k

    o = torch.empty_like(v)
    bounds = cu_seqlens.tolist()
    i_tg = 0
    for i_n in range(len(bounds) - 1):
        bos, eos = bounds[i_n], bounds[i_n + 1]
        for i_t in range(triton.cdiv(eos - bos, BT)):
            s, e = bos + i_t * BT, min(bos + (i_t + 1) * BT, eos)
            q_c = q_hv[:, s:e].float()
            k_c = k_hv[:, s:e].float()
            v_c = v[:, s:e].float()
            h_c = h[:, i_tg].float()
            m = torch.tril(torch.ones(e - s, e - s, device=v.device))

            o_inter = torch.einsum('bthk,bhkv->bthv', q_c, h_c)
            if g is not None:
                o_inter = o_inter * torch.exp2(g[:, s:e].float())[:, :, :, None]

            scores = torch.matmul(q_c.permute(0, 2, 1, 3), k_c.permute(0, 2, 1, 3).transpose(-1, -2))
            if g is not None:
                g_ch = g[:, s:e].float().permute(0, 2, 1)
                gdiff = g_ch[:, :, :, None] - g_ch[:, :, None, :]
                scores = scores * torch.exp2(gdiff.masked_fill(~m.bool(), 0.0))
            scores = scores * m

            o_intra = torch.matmul(scores, v_c.permute(0, 2, 1, 3))
            o_c = (o_inter.permute(0, 2, 1, 3) + o_intra) * scale
            o[:, s:e] = o_c.permute(0, 2, 1, 3).to(v.dtype)
            i_tg += 1

    return o


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
            # D=128 is the head width the 8K training shapes use and no param above reaches it; HV spans the
            # grouped head counts and outside, and fp16 covers the non-bf16 path.
            (1, 256, 2, 2, 128, True, torch.bfloat16),
            (1, 256, 2, 4, 128, True, torch.bfloat16),
            (1, 256, 2, 6, 128, True, torch.bfloat16),
            (1, 256, 8, 8, 128, True, torch.bfloat16),
            (1, 256, 16, 16, 128, True, torch.bfloat16),
            (1, 256, 8, 32, 128, True, torch.bfloat16),
            (1, 256, 16, 48, 128, True, torch.bfloat16),
            (1, 256, 2, 2, 128, False, torch.bfloat16),
            (1, 256, 8, 8, 128, True, torch.float16),
        ]
    ],
)
def test_chunk_fwd_o(B: int, T: int, H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    # chunk_fwd_kernel_o expects h to share q/k's dtype (tl.dot has no cast).
    h = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    ref = chunk_fwd_o_ref(q, k, v, h, g, scale, BT)
    tri = chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=scale, chunk_size=BT)

    assert_close('o', ref, tri, 0.005)


@pytest.mark.parametrize(
    ('cu_seqlens', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(cu, H, HV, D, use_g, dtype,
                     id=f"cu{'-'.join(map(str, cu))}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (cu, H, HV, D, use_g, dtype) in [
            # Ragged tails, a sequence shorter than one chunk and a four-sequence case exercise the
            # chunk_indices walk; fp16 and use_g=False keep the dtype and gate paths that stay off bf16.
            ([0, 256], 2, 2, 128, True, torch.bfloat16),
            ([0, 128, 500], 2, 6, 128, True, torch.bfloat16),
            ([0, 300, 512], 8, 8, 128, True, torch.bfloat16),
            ([0, 64, 448], 8, 32, 128, True, torch.bfloat16),
            ([0, 7, 320], 16, 48, 128, True, torch.bfloat16),
            ([0, 200], 2, 2, 128, False, torch.bfloat16),
            ([0, 200], 8, 8, 128, True, torch.float16),
            ([0, 1, 65, 130, 448], 4, 16, 128, True, torch.bfloat16),
        ]
    ],
)
def test_chunk_fwd_o_varlen(cu_seqlens: list[int], H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices

    torch.manual_seed(42)
    BT = 64
    T = cu_seqlens[-1]
    scale = D ** -0.5
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    h = torch.randn(1, len(prepare_chunk_indices(cu, BT)), HV, D, D, dtype=dtype, device=device)
    g = chunk_local_cumsum(-torch.rand(1, T, HV, dtype=torch.float32, device=device),
                           chunk_size=BT, cu_seqlens=cu) if use_g else None

    ref = chunk_fwd_o_varlen_ref(q, k, v, h, g, scale, cu, BT)
    tri = chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=scale, cu_seqlens=cu, chunk_size=BT)

    assert_close('o', ref, tri, 0.005)


def chunk_gated_delta_rule_fwd_h_ref(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch baseline for `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`.

    Recurrence over chunks (state_v_first=False, USE_G, USE_GK=False). For each
    chunk [s, e) with last gate g_last = g[e-1]:
        h[it]          = h_state                         (state at chunk start)
        v_new[t]       = u[t] - w[t] @ h_state
        h_state        = h_state * exp2(g_last) + k^T @ (v_new * exp2(g_last - g))
    The final `h_state` is the returned final state (fp32).
    """
    B, T, H, K = k.shape
    HV = u.shape[2]
    V = u.shape[3]
    BT = chunk_size
    NT = triton.cdiv(T, BT)

    if HV != H:
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        k_hv = k

    h_all = torch.zeros(B, NT, HV, K, V, dtype=k.dtype, device=k.device)
    v_new = torch.zeros(B, T, HV, V, dtype=u.dtype, device=u.device)
    if initial_state is not None:
        h_state = initial_state.float().clone()
    else:
        h_state = torch.zeros(B, HV, K, V, device=k.device)

    for it in range(NT):
        s, e = it * BT, min((it + 1) * BT, T)
        h_all[:, it] = h_state.to(k.dtype)
        w_c = w[:, s:e].float()       # [B, BT, HV, K]
        u_c = u[:, s:e].float()       # [B, BT, HV, V]
        k_c = k_hv[:, s:e].float()    # [B, BT, HV, K]

        b_v = u_c - torch.einsum('bthk,bhkv->bthv', w_c, h_state)
        # v_new is the *ungated* residual (stored before the gate is applied to b_v).
        v_new[:, s:e] = b_v.to(u.dtype)
        if g is not None:
            g_c = g[:, s:e].float()   # [B, BT, HV]
            g_last = g_c[:, -1]       # [B, HV]
            b_v = b_v * torch.exp2(g_last[:, None, :, None] - g_c[:, :, :, None])
            h_state = h_state * torch.exp2(g_last)[:, :, None, None]
        h_state = h_state + torch.einsum('bthk,bthv->bhkv', k_c, b_v)

    return h_all, v_new, h_state


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_h0', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_h0, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_h0{use_h0}-{dtype}")
        for (B, T, H, HV, D, use_h0, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
        ]
    ],
)
def test_chunk_gated_delta_rule_fwd_h(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_h0: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = _make_gate(B, T, HV)
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None

    h_ref, vn_ref, fs_ref = chunk_gated_delta_rule_fwd_h_ref(k, w, u, g, h0, BT)
    h_tri, vn_tri, fs_tri = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=h0,
        output_final_state=True,
        chunk_size=BT,
    )

    assert_close('h', h_ref, h_tri, 0.005)
    assert_close('v_new', vn_ref, vn_tri, 0.005)
    assert_close('final_state', fs_ref, fs_tri, 0.005)


@pytest.mark.parametrize(
    ('m890', 'hv', 'allow_wide'),
    [
        pytest.param(False, 8, False, id='810E'),
        pytest.param(True, 12, True, id='M890P-small'),
        pytest.param(True, 16, False, id='M890P-large'),
    ],
)
def test_chunk_gated_delta_rule_fwd_h_prune_configs(m890, hv, allow_wide, monkeypatch):
    from fla.ops.common.backends.ppu import chunk_delta_h

    monkeypatch.setattr(chunk_delta_h, 'IS_PPU_M890', m890)
    legacy = triton.Config({'BV': 32})
    narrow, default, wide = [triton.Config({'BV': 32, 'BK': bk}) for bk in (32, 64, 128)]
    # A disk entry is appended to the candidates before pruning. BK=32 leaves 32 rows unwritten at K=160.
    configs = [legacy, default, wide, narrow]
    expected = [legacy, default, wide] if allow_wide else [legacy, default]
    prune = chunk_delta_h._prune_fwd_h_configs
    assert prune(configs, {}, K=160, HV=hv) == expected
    assert prune(configs, {'K': 160, 'HV': hv}) == expected


def test_fwd_h_narrow_prefetch_pruning(monkeypatch):
    from fla.ops.common.backends.ppu import chunk_delta_h

    monkeypatch.setattr(chunk_delta_h, 'IS_PPU_M890', True)
    plain = triton.Config({'BK': 128, 'BV': 16}, num_warps=8, num_stages=4)
    prefetch = triton.Config({'BK': 128, 'BV': 16, 'PREFETCH_NARROW_G': True}, num_warps=4, num_stages=3)
    prune = chunk_delta_h._prune_fwd_h_configs
    configs = [plain, prefetch]
    assert prune(configs, {}, K=128, V=128, HV=4) == [plain]
    assert prune(configs, {}, K=128, V=128, HV=6) == configs
    assert prune([prefetch], {}, K=128, V=128, HV=4) == [prefetch]


def test_fwd_h_grouped_prefetch_pruning(monkeypatch):
    from fla.ops.common.backends.ppu import chunk_delta_h

    monkeypatch.setattr(chunk_delta_h, 'IS_PPU_M890', True)
    plain = triton.Config({'BK': 128, 'BV': 16}, num_warps=8, num_stages=3)
    prefetch = triton.Config({'BK': 128, 'BV': 16, 'PREFETCH_NARROW_G': True}, num_warps=4, num_stages=3)
    configs = [plain, prefetch]
    prune = chunk_delta_h._prune_fwd_h_configs
    args = dict(H=2, HV=4, K=128, V=128, BT=64, STATE_V_FIRST=False, USE_G=True, USE_GK=False, STORE_FINAL_STATE=True)
    assert prune(configs, args) == configs
    assert prune(configs, args, STORE_FINAL_STATE=False) == [plain]
    assert prune(configs, args, H=4) == [plain]
    assert prune(configs, args, STATE_V_FIRST=True) == [plain]
    assert prune(configs, args, BT=32) == [plain]
    assert prune(configs, args, USE_G=False, USE_GK=True) == [plain]


@pytest.mark.skipif(not IS_PPU_M890, reason='M890P grouped-state tiles')
@pytest.mark.parametrize(('H', 'HV', 'BV'), [(2, 4, 16), (16, 32, 32)], ids=['narrow', 'split-k'])
@pytest.mark.parametrize('use_h0', [False, True], ids=['zero', 'initial'])
def test_fwd_h_grouped_empty_sequences(H, HV, BV, use_h0, monkeypatch):
    from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64

    torch.manual_seed(42)
    T, D = 95, 128
    k = torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device) * 0.05
    w = torch.randn(1, T, HV, D, dtype=torch.bfloat16, device=device) * 0.05
    u = torch.randn(1, T, HV, D, dtype=torch.bfloat16, device=device)
    g = _make_gate(1, T, HV)
    bounds = torch.tensor([0, 0, T, T], dtype=torch.int32, device=device)
    h0 = torch.randn(3, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None
    h_ref, vn_ref, fs_ref = chunk_gated_delta_rule_fwd_h_ref(k, w, u, g, h0[1:2] if use_h0 else None)

    tuner = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    tile = {'BV': 16, 'BK': 128, 'PREFETCH_NARROW_G': True} if BV == 16 else {'BV': 32}
    stages = 3 if BV == 16 else 2
    config = next(c for c in tuner.configs if c.kwargs == tile and c.num_warps == 4 and c.num_stages == stages)
    monkeypatch.setattr(tuner, 'configs', [config])
    monkeypatch.setattr(tuner, 'cache', {})
    h, vn, fs = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=bounds,
    )
    assert tuner.best_config is config
    for i in (0, 2):
        torch.testing.assert_close(fs[i], h0[i] if use_h0 else torch.zeros_like(fs[i]), rtol=0, atol=0)
    assert_close('h', h_ref, h, 0.005)
    assert_close('v_new', vn_ref, vn, 0.005)
    assert_close('final_state', fs_ref, fs[1:2], 0.005)


@pytest.mark.skipif(not (IS_PPU_810E or IS_PPU_M890), reason='PPU narrow forward tiles')
@pytest.mark.parametrize('empty_position', ['leading', 'trailing'])
@pytest.mark.parametrize('K', [128, 160], ids=['aligned', 'partial'])
@pytest.mark.parametrize('input_scale', [0.05, 1.0], ids=['scaled', 'unscaled'])
def test_chunk_gated_delta_rule_fwd_h_empty_sequence(K, input_scale, empty_position, monkeypatch):
    from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64

    torch.manual_seed(42)
    T, H, HV, V = 128, 2, 4, 64
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(1, T, HV, K, dtype=torch.bfloat16, device=device)
    if input_scale != 1.0:
        k = k * input_scale
        w = w * input_scale
    u = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    g = _make_gate(1, T, HV)
    h0 = torch.randn(2, HV, K, V, dtype=torch.float32, device=device)
    if empty_position == 'leading':
        cu_seqlens = torch.tensor([0, 0, T], dtype=torch.long, device=device)
        active, empty = 1, 0
    else:
        cu_seqlens = torch.tensor([0, T, T], dtype=torch.long, device=device)
        active, empty = 0, 1
    h_ref, vn_ref, fs_ref = chunk_gated_delta_rule_fwd_h_ref(k, w, u, g, h0[active:active + 1])

    # Fast autotuning normally skips the 810E gate prefetch and M890P wide K tiles.
    tuner = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    configs = [c for c in tuner.configs if c.kwargs['BV'] == 16 or c.kwargs.get('BK') == 128]
    assert configs
    for config in configs:
        with monkeypatch.context() as patch:
            patch.setattr(tuner, 'configs', [config])
            patch.setattr(tuner, 'cache', {})
            h, vn, fs = chunk_gated_delta_rule_fwd_h(
                k=k, w=w, u=u, g=g, initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens,
            )
            assert tuner.best_config is config
        torch.testing.assert_close(fs[empty], h0[empty], rtol=0, atol=0)
        assert_close('h', h_ref, h, 0.005)
        assert_close('v_new', vn_ref, vn, 0.005)
        assert_close('final_state', fs_ref, fs[active:active + 1], 0.005)


@pytest.mark.skipif(not IS_PPU_M890, reason='M890P grouped-state tiles')
@pytest.mark.parametrize('output_final_state', [False, True], ids=['no-final-state', 'final-state'])
@pytest.mark.parametrize('bounds', [None, [0, 0, 128, 192], [0, 0, 96, 173]], ids=['dense', 'varlen', 'partial'])
def test_chunk_gated_delta_rule_fwd_h_grouped_state_tiles(bounds, output_final_state, monkeypatch):
    """The grouped-state tiles need H < HV with K = V = 128 and a narrow tile.

    HV=4 at V=64 never reaches them: REPLAY_NARROW / STAGE_RECOMPUTE / STAGGER_STATE ask
    for BK=128 with BV=16, RECOMPUTE_GATE for BV=32, and all of them for HV in (4, 10].
    """
    from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    from fla.ops.utils.ppu import _IS_AIU_ENABLED

    if not _IS_AIU_ENABLED:
        pytest.skip('AIU staging is disabled, so the grouped-state tiles are not selected')

    torch.manual_seed(42)
    BT, H, HV, K, V = 64, 2, 6, 128, 128
    if bounds is not None:
        cu_seqlens = torch.tensor(bounds, dtype=torch.long, device=device)
        T = bounds[-1]
    else:
        cu_seqlens, T = None, 128
    N = 1 if cu_seqlens is None else len(cu_seqlens) - 1
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(1, T, HV, K, dtype=torch.bfloat16, device=device)
    u = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device)

    spans = [(0, T)] if cu_seqlens is None else [
        (int(cu_seqlens[i]), int(cu_seqlens[i + 1])) for i in range(N)
    ]
    refs = [
        chunk_gated_delta_rule_fwd_h_ref(k[:, s:e], w[:, s:e], u[:, s:e], g[:, s:e], h0[i:i + 1], BT)
        for i, (s, e) in enumerate(spans) if e > s
    ]
    h_ref = torch.cat([r[0] for r in refs], dim=1)
    vn_ref = torch.cat([r[1] for r in refs], dim=1)
    fs_ref = torch.cat([r[2] for r in refs], dim=0)

    tuner = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
    narrow, = [c for c in tuner.configs if c.kwargs.get('PREFETCH_NARROW_G')]
    bv32 = next(c for c in tuner.configs if c.kwargs == {'BV': 32})
    for config in (narrow, bv32):
        with monkeypatch.context() as patch:
            patch.setattr(tuner, 'configs', [config])
            patch.setattr(tuner, 'cache', {})
            h, vn, fs = chunk_gated_delta_rule_fwd_h(
                k=k, w=w, u=u, g=g, initial_state=h0,
                output_final_state=output_final_state, cu_seqlens=cu_seqlens,
            )
            assert tuner.best_config is config
        assert_close('h', h_ref, h, 0.005)
        assert_close('v_new', vn_ref, vn, 0.005)
        if not output_final_state:
            assert fs is None
        elif cu_seqlens is not None:
            # the empty sequence has no chunks, so it only copies its initial state
            torch.testing.assert_close(fs[0], h0[0], rtol=0, atol=0)
            assert_close('final_state', fs_ref, fs[1:], 0.005)
        else:
            assert_close('final_state', fs_ref, fs, 0.005)


def _uniform_cu_seqlens(n_docs: int, doc_len: int) -> torch.Tensor:
    return torch.arange(n_docs + 1, dtype=torch.long, device=device) * doc_len


def test_chunk_gated_delta_rule_fwd_h_varlen_many_documents():
    """A packed batch with N*HV > 65535 must launch and stay per-document exact.

    Sequences are independent, so running the same batch as two halves must reproduce
    the single launch; only the grid geometry differs between the two.
    """
    torch.manual_seed(42)
    BT, H, HV, D, dtype = 64, 32, 32, 32, torch.bfloat16
    n_docs, doc_len = 2050, 16
    T, split = n_docs * doc_len, n_docs // 2

    cu_seqlens = _uniform_cu_seqlens(n_docs, doc_len)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    w = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)

    h_tri, vn_tri, fs_tri = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=h0, output_final_state=True,
        cu_seqlens=cu_seqlens, chunk_size=BT,
    )

    halves = [(0, split), (split, n_docs)]
    parts = [
        chunk_gated_delta_rule_fwd_h(
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            u=u[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            initial_state=h0[lo:hi],
            output_final_state=True,
            cu_seqlens=_uniform_cu_seqlens(hi - lo, doc_len),
            chunk_size=BT,
        )
        for lo, hi in halves
    ]

    assert_close('h', torch.cat([p[0] for p in parts], dim=1), h_tri, 0.005)
    assert_close('v_new', torch.cat([p[1] for p in parts], dim=1), vn_tri, 0.005)
    assert_close('final_state', torch.cat([p[2] for p in parts], dim=0), fs_tri, 0.005)


def chunk_bwd_dv_local_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Torch baseline for `chunk_bwd_kernel_dv_local`.

    For each chunk, for t <= s:
        A[t, s] = scale * <k[t], q[s]> * exp2(g[s] - g[t])
        dv[t]   = sum_{s >= t} A[t, s] * do[s]
    """
    B, T, H, K = q.shape
    HV = do.shape[2]
    BT = chunk_size
    assert T % BT == 0

    if HV != H:
        q_hv = q.repeat_interleave(HV // H, dim=2)
        k_hv = k.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q, k

    dv = torch.empty(B, T, HV, do.shape[-1], dtype=do.dtype, device=do.device)
    m = torch.triu(torch.ones(BT, BT, device=do.device))

    for it in range(0, T, BT):
        s, e = it, it + BT
        q_c = q_hv[:, s:e].float()
        k_c = k_hv[:, s:e].float()
        do_c = do[:, s:e].float()

        scores = torch.matmul(k_c.permute(0, 2, 1, 3), q_c.permute(0, 2, 1, 3).transpose(-1, -2)) * scale
        if g is not None:
            g_c = g[:, s:e].float().permute(0, 2, 1)  # [B, HV, BT]
            gdiff = g_c[:, :, None, :] - g_c[:, :, :, None]  # g[s] - g[t]
            scores = scores * torch.exp2(gdiff.masked_fill(~m.bool(), 0.0))
        scores = scores * m

        dv_c = torch.matmul(scores, do_c.permute(0, 2, 1, 3))
        dv[:, s:e] = dv_c.permute(0, 2, 1, 3).to(do.dtype)

    return dv


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_bwd_dv_local(B: int, T: int, H: int, HV: int, D: int, use_g: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    ref = chunk_bwd_dv_local_ref(q, k, do, g, scale, BT)
    tri = chunk_bwd_dv_local(q=q, k=k, do=do, g=g, scale=scale, chunk_size=BT)

    assert_close('dv', ref, tri, 0.005)


@pytest.mark.skipif(not IS_NVIDIA_BLACKWELL, reason='Blackwell determinism regression')
@pytest.mark.parametrize('kernel', ['fwd_o', 'bwd_dv_local'])
def test_chunk_o_deterministic(kernel: str, monkeypatch):
    from fla.ops.common import chunk_o
    from fla.ops.utils import cache, chunk_local_cumsum, prepare_chunk_indices

    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.DISABLED)
    torch.manual_seed(42)
    T, H, D = 8192, 8, 128
    q, k, v = (torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16) for _ in range(3))
    cu_seqlens = torch.tensor([0, 5000, T], dtype=torch.int32, device=device)
    g = chunk_local_cumsum(-torch.rand(1, T, H, device=device), chunk_size=64, cu_seqlens=cu_seqlens)
    if kernel == 'fwd_o':
        h = torch.randn(1, len(prepare_chunk_indices(cu_seqlens, 64)), H, D, D, device=device, dtype=torch.bfloat16) * 0.01
        tuner = chunk_o.chunk_fwd_kernel_o
        def run(): return chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    else:
        tuner = chunk_o.chunk_bwd_kernel_dv_local
        def run(): return chunk_bwd_dv_local(q=q, k=k, do=v, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    while not hasattr(tuner, 'configs'):
        tuner = tuner.fn
    try:
        for config in list(tuner.configs):
            monkeypatch.setattr(tuner, 'configs', [config])
            tuner.cache.clear()
            first = run()
            assert all(torch.equal(first, run()) for _ in range(19)), config
    finally:
        tuner.cache.clear()


def test_chunk_bwd_dv_local_config_guard():
    """PPU pins a single launch config with wrapper-side tiling; the mainline kernel keeps the upstream sweep."""
    from fla.ops.common import chunk_o
    from fla.ops.common.backends.ppu import chunk_o as ppu_chunk_o

    # mainline: BK/BV stay host-side as upstream, the autotuner only sweeps warps/stages
    tuner = chunk_o.chunk_bwd_kernel_dv_local
    while not hasattr(tuner, 'configs'):
        tuner = tuner.fn
    assert all(c.kwargs == {} for c in tuner.configs)
    assert 'BK' in tuner.keys and 'BV' in tuner.keys

    options = ppu_chunk_o._dv_local_autotune_kwargs()
    assert len(options['configs']) == 1
    assert options['configs'][0].kwargs == {}
    assert (options['configs'][0].num_warps, options['configs'][0].num_stages) == (2, 3)
    assert options['key'] == ['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV', 'USE_G']
    # one K tile and two V tiles; a small head collapses into a single 16-wide tile
    assert ppu_chunk_o._dv_local_tile_kwargs(128, 128) == {'BK': 128, 'BV': 64}
    assert ppu_chunk_o._dv_local_tile_kwargs(64, 64) == {'BK': 64, 'BV': 32}
    assert ppu_chunk_o._dv_local_tile_kwargs(8, 17) == {'BK': 16, 'BV': 16}
    assert ppu_chunk_o._dv_local_tile_kwargs(256, 256) == {'BK': 128, 'BV': 64}


@pytest.mark.parametrize('ppu', [False, True])
@pytest.mark.parametrize(('K', 'V'), [(8, 17), (32, 64), (128, 128), (256, 256)])
def test_chunk_bwd_dv_local_tile_launch(ppu, K, V, monkeypatch):
    """Only mocks the backend selection and the launch kwargs, not a numeric run on real hardware."""
    if ppu:
        from fla.ops.common.backends.ppu import chunk_o as target
        host = target.chunk_bwd_dv_local_ppu
    else:
        from fla.ops.common import chunk_o as target
        from fla.ops.common.backends.ppu import PPUCommonBackend
        # force the dispatch fall-through so the mainline launch is measured on any board
        monkeypatch.setattr(PPUCommonBackend, 'is_available', classmethod(lambda cls: False))
        host = target.chunk_bwd_dv_local
    launches = []

    class CaptureKernel:
        def __getitem__(self, grid):
            assert grid == (2, 1)
            return lambda **kwargs: launches.append(kwargs)

    monkeypatch.setattr(target, 'chunk_bwd_kernel_dv_local', CaptureKernel())
    q = torch.zeros(1, 128, 1, K, dtype=torch.bfloat16, device=device)
    k = torch.zeros(1, 128, 1, K, dtype=torch.bfloat16, device=device)
    do = torch.zeros(1, 128, 1, V, dtype=torch.bfloat16, device=device)
    host(q=q, k=k, do=do, scale=K ** -0.5, chunk_size=64)

    assert len(launches) == 1
    if ppu:
        assert launches[0]['BK'] == min(max(1 << (K - 1).bit_length(), 16), 128)
        assert launches[0]['BV'] == min(max((1 << (V - 1).bit_length()) // 2, 16), 64)
    else:
        # upstream tiling: full next-power-of-2 blocks capped by the device's shared memory
        from fla.utils import check_shared_mem
        if check_shared_mem('hopper', k.device.index):
            const_tiling = 128
        elif check_shared_mem('ampere', k.device.index):
            const_tiling = 128  # q/k/do are all 16-bit here
        elif check_shared_mem('ada', k.device.index):
            const_tiling = 64
        else:
            const_tiling = 32
        assert launches[0]['BK'] == min(max(1 << (K - 1).bit_length(), 16), const_tiling)
        assert launches[0]['BV'] == min(max(1 << (V - 1).bit_length(), 16), const_tiling)


def chunk_bwd_dqkwg_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v_new: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None,
    dv: torch.Tensor | None,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Torch baseline for the `chunk_bwd_dqkwg` wrapper (gated, state_v_first=False).

    Obtained by reverse-mode autodiff of the forward sub-loss that the kernel
    differentiates:

        o      = chunk_fwd_o(q, k, v_new, h_start, g, scale)   # local output
        h_end  = state_update(h_start, k, v_new, g)            # state at chunk end
        L      = <do, o> + <dh, h_end>

    with `v_new`, `h_start` (= the chunk-start states `h`), `do` and `dh` treated
    as constants. `dh` is the gradient of the total loss w.r.t. the state at the
    END of each chunk (as produced by `chunk_gated_delta_rule_bwd_dhu`), so it
    already folds in all downstream propagation; the kernel only has to backprop
    through the local chunk_fwd_o and the local state update.

    Returns (dq, dk, dw, dg) matching the wrapper's output contract:
        dq, dk : [B, T, H, K]    (summed over the GVA head group)
        dw     : [B, T, HV, K]   (= -dv @ h_start, if w is not None)
        dg     : [B, T, HV]      (gradient w.r.t. the chunk-cumsum gate)
    """
    B, T, H, K = q.shape
    HV = do.shape[2]
    V = v_new.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    q_r = q.detach().float().requires_grad_()
    k_r = k.detach().float().requires_grad_()
    g_r = g.detach().float().requires_grad_() if g is not None else None

    if HV != H:
        q_hv = q_r.repeat_interleave(HV // H, dim=2)
        k_hv = k_r.repeat_interleave(HV // H, dim=2)
    else:
        q_hv, k_hv = q_r, k_r

    v_new_c = v_new.detach().float()
    h_start = h.detach().float()          # [B, NT, HV, K, V]
    dh_c = dh.detach().float()            # [B, NT, HV, K, V], dL/d(state at chunk end)
    do_c = do.detach().float()

    # local output (q_hv/k_hv are HV-shaped, so the ref sees H == HV)
    o = chunk_fwd_o_ref(q_hv, k_hv, v_new_c, h_start, g_r, scale, BT)

    # per-chunk state update: h_end[it] = exp2(g_last)*h_start[it] + k^T @ (v_new * exp2(g_last - g))
    h_end = torch.empty(B, NT, HV, K, V, dtype=torch.float32, device=q.device)
    for it in range(NT):
        s, e = it * BT, (it + 1) * BT
        hs = h_start[:, it]               # [B, HV, K, V]
        kc = k_hv[:, s:e]                 # [B, BT, HV, K]
        vc = v_new_c[:, s:e]              # [B, BT, HV, V]
        if g_r is not None:
            gc = g_r[:, s:e]              # [B, BT, HV]
            gl = gc[:, -1]                # [B, HV]
            bv = vc * torch.exp2(gl[:, None, :, None] - gc[:, :, :, None])
            he = hs * torch.exp2(gl)[:, :, None, None]
        else:
            bv = vc
            he = hs
        he = he + torch.einsum('bthk,bthv->bhkv', kc, bv)
        h_end[:, it] = he

    loss = (do_c * o.float()).sum() + (dh_c * h_end).sum()
    vars_ = [q_r, k_r] + ([g_r] if g_r is not None else [])
    grads = torch.autograd.grad(loss, vars_, allow_unused=True)
    dq = grads[0]
    dk = grads[1]
    dg = grads[2] if g_r is not None else None
    # The kernel computes dg via the identity sum(dq*q) - sum(dk*k), which drops the
    # ln2 factor that autodiff through exp2(g) produces. The missing RCP_LN2 is
    # compensated by the orchestration's reverse cumsum (see chunk_gated_delta_rule_bwd),
    # so the per-kernel dg contract is dL/d(g_cumsum) * RCP_LN2.
    if dg is not None:
        dg = dg * RCP_LN2

    # dw = -dv @ h_start (the kernel computes this from the `dv` input; `w` only sets the shape)
    if w is not None and dv is not None:
        du_c = dv.detach().float()        # [B, T, HV, V]
        dw = torch.empty(B, T, HV, K, dtype=torch.float32, device=q.device)
        for it in range(NT):
            s, e = it * BT, (it + 1) * BT
            dw[:, s:e] = -torch.einsum('bthv,bhkv->bthk', du_c[:, s:e], h_start[:, it])
        dw = dw.to(w.dtype)
    else:
        dw = None

    return dq.to(q.dtype), dk.to(k.dtype), dw, dg


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'use_w', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, use_w, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-use_w{use_w}-{dtype}")
        for (B, T, H, HV, D, use_g, use_w, dtype) in [
            (2, 128, 2, 2, 64, True, True, torch.bfloat16),
            (2, 128, 2, 4, 64, True, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, True, torch.float16),
            (2, 128, 2, 2, 64, False, True, torch.bfloat16),
            (2, 128, 2, 2, 64, False, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_bwd_dqkwg(B: int, T: int, H: int, HV: int, D: int, use_g: bool, use_w: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    BT = 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v_new = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    h = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    dh = torch.randn(B, NT, HV, D, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device) if use_w else None
    dv = torch.randn(B, T, HV, D, dtype=dtype, device=device) if use_w else None
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None

    dq_ref, dk_ref, dw_ref, dg_ref = chunk_bwd_dqkwg_ref(q, k, v_new, do, h, dh, w, dv, g, scale, BT)
    dq_tri, dk_tri, dw_tri, dg_tri = chunk_bwd_dqkwg(
        q=q, k=k, v=v_new, do=do, h=h, dh=dh, w=w, dv=dv, g=g, scale=scale, chunk_size=BT,
    )

    assert_close('dq', dq_ref, dq_tri, 0.006)
    assert_close('dk', dk_ref, dk_tri, 0.006)
    if use_w:
        assert_close('dw', dw_ref, dw_tri, 0.006)
    else:
        assert dw_ref is None and dw_tri is None
    if use_g:
        assert_close('dg', dg_ref, dg_tri, 0.006)
    else:
        assert dg_ref is None and dg_tri is None


@pytest.mark.skipif(not IS_PPU, reason='PPU FP32 gated backward precision')
@pytest.mark.parametrize(
    ('q_delta', 'k_delta'),
    [pytest.param(2**-15, 0, id='low-bit-q'), pytest.param(0, 2**-15, id='low-bit-k')],
)
def test_chunk_bwd_dqkwg_fp32_gate_cancellation(q_delta: float, k_delta: float):
    torch.manual_seed(42)
    q = torch.full((1, 64, 1, 64), 1 / 8 + q_delta, dtype=torch.float32, device=device)
    k = torch.full_like(q, 1 / 8 + k_delta)
    v = torch.eye(64, dtype=q.dtype, device=device).view_as(q)
    h = q.new_zeros((1, 1, 1, 64, 64))
    g = q.new_zeros((1, 64, 1))

    dq, dk, _, dg = chunk_bwd_dqkwg(q=q, k=k, v=v, do=v, h=h, dh=h, g=g, scale=1 / 8)

    # with dS = I / 8, both terms of the gate gradient are exactly representable and cancel
    assert torch.equal(dq, k / 8)
    assert torch.equal(dk, q / 8)
    assert torch.equal(dg, torch.zeros_like(g))


@pytest.mark.skipif(not IS_PPU_810E, reason='810E gated backward reduction')
def test_chunk_bwd_dqkwg_finite_opposite_products():
    q = torch.zeros(1, 64, 1, 64, dtype=torch.float32, device=device)
    q[0, 0, 0, :2] = 2.**63
    v, do = torch.zeros_like(q), torch.zeros_like(q)
    v[0, 0, 0, 1] = do[0, 0, 0, 0] = 1
    h = q.new_zeros((1, 1, 1, 64, 64))
    dh = torch.zeros_like(h)
    h[0, 0, 0, 0, 0], h[0, 0, 0, 1, 0] = 2.**64, -(2.**64)
    dh[..., 1] = -h[..., 0]
    g = q.new_zeros((1, 64, 1))

    # dS is zero. q*dq and k*dk each sum to zero, but their difference reaches 2**128.
    dq, dk, _, dg = chunk_bwd_dqkwg(q=q, k=q, v=v, do=do, h=h, dh=dh, g=g, scale=1.)
    assert torch.equal(dq[0, 0, 0], h[0, 0, 0, :, 0])
    assert torch.equal(dk, -dq)
    assert torch.equal(dg, torch.zeros_like(g))


@pytest.mark.skipif(not (IS_PPU_810E or IS_PPU_M890), reason='PPU narrow backward tiles')
@pytest.mark.parametrize(
    ('K', 'V', 'varlen'),
    [pytest.param(128, 128, False, id='dense'), pytest.param(160, 77, True, id='varlen-partial-kv')],
)
def test_chunk_bwd_dqkwg_narrow_tiles(K, V, varlen, monkeypatch):
    from fla.ops.common.backends.ppu.chunk_o import chunk_bwd_kernel_dqkwg

    torch.manual_seed(42)
    T, H, HV, BT = 192, 2, 4, 64
    scale = K ** -0.5
    # The packed split is chunk-aligned so the dense per-chunk reference still applies.
    cu_seqlens = torch.tensor([0, BT, T], dtype=torch.long, device=device) if varlen else None
    q = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device)
    do = torch.randn_like(v)
    h = torch.randn(1, T // BT, HV, K, V, dtype=torch.bfloat16, device=device)
    dh = torch.randn_like(h)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    dq_ref, dk_ref, _, dg_ref = chunk_bwd_dqkwg_ref(q, k, v, do, h, dh, None, None, g, scale, BT)

    tuner = chunk_bwd_kernel_dqkwg.fn
    configs = [c for c in tuner.configs if c.kwargs['BV'] in (16, 32)]
    assert {c.kwargs['BV'] for c in configs} == ({16, 32} if IS_PPU_810E else {32})
    for config in configs:
        with monkeypatch.context() as patch:
            patch.setattr(tuner, 'configs', [config])
            patch.setattr(tuner, 'cache', {})
            dq, dk, _, dg = chunk_bwd_dqkwg(
                q=q, k=k, v=v, do=do, h=h, dh=dh, g=g, scale=scale, chunk_size=BT, cu_seqlens=cu_seqlens,
            )
            assert tuner.best_config is config
        assert_close('dq', dq_ref, dq, 0.006)
        assert_close('dk', dk_ref, dk, 0.006)
        assert_close('dg', dg_ref, dg, 0.006)


def gdn_fwd_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None,
    h0: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
):
    """Full differentiable GDN forward in torch (chains the per-kernel torch
    baselines). Returns (o, final_state, intermediates) so that torch.autograd can
    produce reference gradients for every backward kernel and intermediate."""
    A = chunk_kkt_solve_ref(k, g, beta, chunk_size)
    w, u = recompute_w_u_fwd_ref(k, v, beta, A, g)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h_ref(k, w, u, g, h0, chunk_size)
    o = chunk_fwd_o_ref(q, k, v_new, h, g, scale, chunk_size)
    return o, final_state, dict(A=A, w=w, u=u, h=h, v_new=v_new)


def gdn_bwd_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    h0: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Reference input gradients for the GDN backward, obtained by
    torch.autograd on the gold-standard `naive_recurrent_gated_delta_rule`
    forward (the same reference used by `tests/ops/test_gdn.py`).

    Returns gradients of ``sum(do*o) + sum(dht*final_state)`` w.r.t. the inputs.
    These serve as the ground truth both for the end-to-end backward test and for
    cross-checking the per-kernel backward baselines.
    """
    q_r = q.detach().requires_grad_()
    k_r = k.detach().requires_grad_()
    v_r = v.detach().requires_grad_()
    beta_r = beta.detach().requires_grad_()
    g_r = g.detach().requires_grad_()
    h0_r = h0.detach().requires_grad_() if h0 is not None else None

    H, HV = q.shape[2], v.shape[2]
    # The naive reference does not handle GVA internally; expand q/k to HV heads
    # (as tests/ops/test_gdn.py does). torch.autograd folds the expanded-head
    # gradients back into q_r.grad / k_r.grad automatically.
    gqa = HV // H
    if gqa > 1:
        q_in = q_r.repeat_interleave(gqa, dim=2)
        k_in = k_r.repeat_interleave(gqa, dim=2)
    else:
        q_in, k_in = q_r, k_r

    o, final_state = naive_recurrent_gated_delta_rule(
        q_in, k_in, v_r, beta_r, g_r, scale, h0_r, output_final_state=True,
    )
    loss = (do * o).sum()
    if dht is not None:
        loss = loss + (dht * final_state).sum()
    loss.backward()

    return dict(
        dq=q_r.grad, dk=k_r.grad, dv=v_r.grad, dbeta=beta_r.grad,
        dg=g_r.grad, dh0=h0_r.grad if h0_r is not None else None,
    )


def gdn_gate_bwd_ref(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dyg: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Torch baseline for `gdn_gate_bwd_kernel`.

    gate = -exp(A_log) * softplus(g + dt_bias) = yg
    dg       = -exp(A_log) * dyg * sigmoid(g + dt_bias)
    dA_log[h] = sum_t dyg[t, h] * yg[t, h]
    dbias[h]  = sum_t dg[t, h]   (if dt_bias is not None)
    """
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.float()
    neg_expA = -torch.exp(A_log.float())
    yg = neg_expA * F.softplus(x)
    dg = neg_expA * dyg.float() * torch.sigmoid(x)
    reduce_dims = tuple(range(dyg.ndim - 1))
    dA_log = (dyg.float() * yg).sum(dim=reduce_dims)
    dbias = dg.sum(dim=reduce_dims) if dt_bias is not None else None
    return dg, dA_log, dbias


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'use_bias', 'dtype'),
    [
        pytest.param(B, T, H, use_bias, dtype, id=f"B{B}-T{T}-H{H}-use_bias{use_bias}-{dtype}")
        for (B, T, H, use_bias, dtype) in [
            (2, 128, 4, False, torch.bfloat16),
            (2, 128, 4, True, torch.bfloat16),
            (1, 256, 8, True, torch.float32),
        ]
    ],
)
def test_gdn_gate_bwd(B: int, T: int, H: int, use_bias: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    g = torch.randn(B, T, H, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dyg = torch.randn(B, T, H, dtype=dtype, device=device)
    dt_bias = torch.randn(H, dtype=torch.float32, device=device) if use_bias else None

    dg_ref, dA_ref, db_ref = gdn_gate_bwd_ref(g, A_log, dyg, dt_bias)
    dg_tri, dA_tri, db_tri = gdn_gate_bwd(g=g, A_log=A_log, dt_bias=dt_bias, dyg=dyg)

    assert_close('dg', dg_ref.to(dtype), dg_tri, 0.005)
    assert_close('dA_log', dA_ref, dA_tri, 0.005)
    if use_bias:
        assert_close('dt_bias', db_ref.to(dtype), db_tri, 0.005)


def prepare_wy_repr_bwd_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    g: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Torch baseline for the `prepare_wy_repr_bwd` wrapper (state_v_first=False).

    The kernel is the exact backward of `recompute_w_u_fwd`, including the gradient
    through the WY inverse ``A = (I + L)^{-1}`` (which depends on k, beta, g). We
    therefore recompute the *true* A from (k, g, beta) and let reverse-mode
    autodiff flow through it:

        A      = (I + L(k, g, beta))^{-1}
        w, u   = recompute_w_u_fwd(k, v, beta, A, g)
        L_loss = <dw, w> + <du, u>
        dk, dv, dbeta, dg = autograd(L_loss, [k, v, beta, g])  # gated case

    The passed `A` is intentionally not used for the gradient (the kernel likewise
    assumes A is the true inverse of (I + L)); the test feeds the same true A to
    the kernel so the forward values agree. Returns (dk, dv, dbeta, dg) matching the
    wrapper's output contract: dk is summed over the GVA head group.
    """
    k_r = k.detach().float().requires_grad_()
    v_r = v.detach().float().requires_grad_()
    beta_r = beta.detach().float().requires_grad_()
    g_r = g.detach().float().requires_grad_() if g is not None else None

    # true WY inverse, differentiable w.r.t. k, beta, g
    A_r = chunk_kkt_solve_ref(k_r, g_r, beta_r, chunk_size)
    w, u = recompute_w_u_fwd_ref(k_r, v_r, beta_r, A_r, g_r)

    loss = (dw.detach().float() * w.float()).sum() + (du.detach().float() * u.float()).sum()
    inputs = [k_r, v_r, beta_r] + ([g_r] if g_r is not None else [])
    dk, dv, db, *dg = torch.autograd.grad(loss, inputs)
    # As in chunk_bwd_dqkwg_ref, the kernel returns the gradient before the exp2 chain factor.
    return dk.to(k.dtype), dv.to(v.dtype), db, dg[0] * RCP_LN2 if dg else None


@pytest.mark.parametrize('K', [32, 192, 193, 256])
def test_prepare_wy_repr_bwd_config_guard(K):
    """PPU sweeps the WY bwd tiles in the autotuner and drops the small BK tiles once K > 192."""
    from fla.ops.gated_delta_rule.backends.ppu import wy_fast as ppu_wy_fast
    from fla.utils import IS_PPU_810E, IS_PPU_M890

    options = ppu_wy_fast._wy_bwd_autotune_kwargs()
    configs = options['configs']
    # The extra M890/810E tile is board-gated, so pin each board's own list.
    expected = [
        (32, 32, 2, 2), (32, 32, 2, 4), (16, 32, 4, 3), (16, 32, 4, 4),
        (64, 32, 4, 2), (64, 32, 4, 3), (128, 32, 8, 2), (128, 32, 8, 3),
    ]
    if IS_PPU_M890 or IS_PPU_810E:
        expected += [(32, 16, 2, 3)]
    # K > 192 keeps BK >= 64 only. The appended tile has BK = 32, so both
    # boards keep the same four large-K tiles there; pin them rather than slice.
    expected_kept = [
        (64, 32, 4, 2), (64, 32, 4, 3), (128, 32, 8, 2), (128, 32, 8, 3),
    ]
    assert [(c.kwargs['BK'], c.kwargs['BV'], c.num_warps, c.num_stages) for c in configs] == expected
    assert options['key'] == ['H', 'HV', 'K', 'V', 'BT', 'IS_VARLEN']
    prune = options['prune_configs_by']['early_config_prune']
    assert prune is ppu_wy_fast._prune_wy_bwd_configs
    kept = prune(configs, {}, K=K)
    assert [(c.kwargs['BK'], c.kwargs['BV'], c.num_warps, c.num_stages) for c in kept] == (
        expected_kept if K > 192 else expected
    )


@pytest.mark.skipif(not (IS_PPU_810E or IS_PPU_M890), reason='PPU WY backward BV=16 tile')
@pytest.mark.parametrize('use_g', [False, True], ids=['ungated', 'gated'])
@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
def test_prepare_wy_repr_bwd_narrow_tile(use_g, varlen, monkeypatch):
    from fla.ops.gated_delta_rule.backends.ppu.wy_fast import prepare_wy_repr_bwd_kernel

    torch.manual_seed(42)
    T, H, HV, D, BT = 192, 2, 4, 128, 64
    # The split is on a chunk boundary, so the dense per-chunk inverse and gradients apply to both layouts.
    cu_seqlens = torch.tensor([0, BT, T], dtype=torch.long, device=device) if varlen else None
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    v = torch.randn(1, T, HV, D, dtype=torch.bfloat16, device=device)
    beta = torch.rand(1, T, HV, dtype=torch.float32, device=device).sigmoid()
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None
    A = chunk_kkt_solve_ref(k, g, beta, BT)
    dw, du = torch.randn_like(v), torch.randn_like(v)
    dk_ref, dv_ref, db_ref, dg_ref = prepare_wy_repr_bwd_ref(k, v, beta, A, dw, du, g, BT)

    # Fast autotuning otherwise pins the first BV=32 tile.
    tuner = prepare_wy_repr_bwd_kernel.fn
    config, = [c for c in tuner.configs if c.kwargs['BK'] == 32 and c.kwargs['BV'] == 16]
    monkeypatch.setattr(tuner, 'configs', [config])
    monkeypatch.setattr(tuner, 'cache', {})
    dk, dv, db, dg = prepare_wy_repr_bwd(k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g, cu_seqlens=cu_seqlens)
    assert tuner.best_config is config
    assert_close('dk', dk_ref, dk, 0.006)
    assert_close('dv', dv_ref, dv, 0.006)
    assert_close('db', db_ref, db, 0.006)
    if use_g:
        assert dg is not None
        assert_close('dg', dg_ref, dg, 0.006)
    else:
        assert dg is None


@pytest.mark.skipif(not (IS_PPU_810E or IS_PPU_M890), reason='PPU WY backward BV=16 tile at grouped head counts')
@pytest.mark.parametrize('HV', [8, 16, 32], ids=['HV8', 'HV16', 'HV32'])
@pytest.mark.parametrize('cu_seqlens', [None, [0, 64, 192], [0, 96, 173]],
                         ids=['dense', 'packed', 'packed-tail'])
def test_prepare_wy_repr_bwd_narrow_tile_grouped(HV, cu_seqlens, monkeypatch):
    """`SHORT_DK` / `NARROW_DA` only switch on above HV=6, so HV=4 never reaches them.

    The BV=16 tile then accumulates dA over a BK=16 key tile once HV > 12 packs the sequence.
    """
    from fla.ops.gated_delta_rule.backends.ppu.wy_fast import prepare_wy_repr_bwd_kernel

    torch.manual_seed(42)
    H, D, BT = 2, 128, 64
    T = 192 if cu_seqlens is None else cu_seqlens[-1]
    cu = None if cu_seqlens is None else torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    v = torch.randn(1, T, HV, D, dtype=torch.bfloat16, device=device)
    beta = torch.rand(1, T, HV, dtype=torch.float32, device=device).sigmoid()
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    dw, du = torch.randn_like(v), torch.randn_like(v)

    if cu is None:
        A = chunk_kkt_solve_ref(k, g, beta, BT)
        dk_ref, dv_ref, db_ref, dg_ref = prepare_wy_repr_bwd_ref(k, v, beta, A, dw, du, g, BT)
    else:
        # the kernel chunks each sequence from its own start, so a boundary off the chunk
        # grid moves every later chunk; build the inverse and the gradients per sequence
        A = torch.zeros(1, T, HV, BT, dtype=k.dtype, device=device)
        for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            A[:, s:e] = chunk_kkt_solve_ref(k[:, s:e], g[:, s:e], beta[:, s:e], BT)
        dk_ref, dv_ref, db_ref, dg_ref = prepare_wy_repr_bwd_varlen_ref(
            k, v, beta, A, dw, du, g, cu, BT)

    tuner = prepare_wy_repr_bwd_kernel.fn
    config, = [c for c in tuner.configs if c.kwargs['BK'] == 32 and c.kwargs['BV'] == 16]
    monkeypatch.setattr(tuner, 'configs', [config])
    monkeypatch.setattr(tuner, 'cache', {})
    dk, dv, db, dg = prepare_wy_repr_bwd(k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g, cu_seqlens=cu)
    assert tuner.best_config is config
    assert_close('dk', dk_ref, dk, 0.006)
    assert_close('dv', dv_ref, dv, 0.006)
    assert_close('db', db_ref, db, 0.006)
    assert_close('dg', dg_ref, dg, 0.006)


@pytest.mark.parametrize('ppu', [False, True])
@pytest.mark.parametrize(('K', 'V'), [(8, 17), (32, 64), (192, 128), (193, 128), (256, 256)])
def test_prepare_wy_repr_bwd_tile_launch(ppu, K, V, monkeypatch):
    """Only mocks the backend selection and the launch kwargs, not a numeric run on real hardware."""
    if ppu:
        from fla.ops.gated_delta_rule.backends.ppu import wy_fast as target
        host = target.prepare_wy_repr_bwd_ppu
    else:
        from fla.ops.gated_delta_rule import wy_fast as target
        from fla.ops.gated_delta_rule.backends.ppu import PPUGDNBackend
        # force the dispatch fall-through so the mainline launch is measured on any board
        monkeypatch.setattr(PPUGDNBackend, 'is_available', classmethod(lambda cls: False))
        host = target.prepare_wy_repr_bwd
    launches = []

    class CaptureKernel:
        def __getitem__(self, grid):
            assert grid == (1, 1)
            return lambda **kwargs: launches.append(kwargs)

    monkeypatch.setattr(target, 'prepare_wy_repr_bwd_kernel', CaptureKernel())
    k = torch.zeros(1, 64, 1, K, dtype=torch.bfloat16, device=device)
    v = torch.zeros(1, 64, 1, V, dtype=torch.bfloat16, device=device)
    beta = torch.ones(1, 64, 1, dtype=torch.bfloat16, device=device)
    A = torch.zeros(1, 64, 1, 64, dtype=torch.bfloat16, device=device)
    host(k=k, v=v, beta=beta, A=A, dw=k, du=v)
    assert len(launches) == 1
    if ppu:
        # the tiles come from the autotuner, so the host passes no BK/BV
        assert 'BK' not in launches[0]
        assert 'BV' not in launches[0]
    else:
        from fla.utils import check_shared_mem
        limit = 64 if check_shared_mem() else 32
        assert launches[0]['BK'] == min(max(1 << (K - 1).bit_length(), 16), limit)
        assert launches[0]['BV'] == min(max(1 << (V - 1).bit_length(), 16), limit)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'dtype', 'beta_dtype'),
    [
        pytest.param(B, T, H, HV, D, use_g, dtype, beta_dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_g{use_g}-{dtype}"
                     + ("" if beta_dtype == dtype else f"-beta_{str(beta_dtype).split('.')[-1]}"))
        for (B, T, H, HV, D, use_g, dtype, beta_dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16, torch.bfloat16),
            (2, 128, 2, 4, 64, True, torch.bfloat16, torch.bfloat16),
            (1, 256, 4, 4, 32, True, torch.float16, torch.float16),
            (2, 128, 2, 2, 64, False, torch.bfloat16, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16, torch.bfloat16),
            (1, 128, 1, 1, 64, False, torch.bfloat16, torch.bfloat16),
            # mixed dtype, production layout: beta stays fp32 while k/v/dw/du are low
            # precision. In the no-g branch `k * beta` promotes to fp32, so that product
            # must be cast back to the dot operand dtype (16e3b566). Without the cast
            # tl.dot sees fp32 x bf16/fp16 operands and the kernel no longer compiles.
            (2, 128, 2, 2, 64, False, torch.bfloat16, torch.float32),
            (2, 128, 2, 4, 64, False, torch.bfloat16, torch.float32),
            (1, 256, 4, 4, 32, False, torch.float16, torch.float32),
            # same mixed layout on the gated branch, so the two branches stay aligned
            (2, 128, 2, 4, 64, True, torch.bfloat16, torch.float32),
        ]
    ],
)
def test_prepare_wy_repr_bwd(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    dtype: torch.dtype,
    beta_dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    # normalize k so the (I + L) inverse is well-conditioned (production always
    # L2-normalizes q/k before the op, as in test_gdn_full_bwd); random k makes
    # the inverse ill-conditioned and blows up autodiff through it.
    k = F.normalize(k, p=2, dim=-1)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=beta_dtype, device=device).sigmoid()
    g = torch.randn(B, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None
    # the kernel's backward assumes A is the true (I + L)^{-1}; feed the true A so
    # the kernel and the autograd baseline see identical forward values.
    A = chunk_kkt_solve_ref(k, g, beta, BT)
    dw = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(B, T, HV, D, dtype=dtype, device=device)

    dk_ref, dv_ref, db_ref, dg_ref = prepare_wy_repr_bwd_ref(k, v, beta, A, dw, du, g, BT)
    dk_tri, dv_tri, db_tri, dg_tri = prepare_wy_repr_bwd(k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g)

    assert_close('dk', dk_ref, dk_tri, 0.006)
    assert_close('dv', dv_ref, dv_tri, 0.006)
    assert_close('db', db_ref, db_tri, 0.006)
    # each gradient follows its own input dtype: db tracks beta, not k/v
    assert (dk_tri.dtype, dv_tri.dtype, db_tri.dtype) == (dtype, dtype, beta_dtype)
    if use_g:
        assert dg_tri is not None
        assert_close('dg', dg_ref, dg_tri, 0.006)
    else:
        assert dg_tri is None


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'cu_seqlens', 'use_g', 'dtype'),
    [
        pytest.param(H, HV, D, cu_seqlens, use_g, dtype,
                     id=f"H{H}-HV{HV}-D{D}-cu{cu_seqlens}-use_g{use_g}-{dtype}")
        for (H, HV, D, cu_seqlens, use_g, dtype) in [
            (2, 2, 64, [0, 64, 128], False, torch.bfloat16),
            (2, 4, 64, [0, 128, 256], False, torch.bfloat16),
            (1, 1, 64, [0, 64, 128], False, torch.bfloat16),
            (2, 2, 64, [0, 64, 128], True, torch.bfloat16),
        ]
    ],
)
def test_recompute_w_u_fwd_varlen(
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int],
    use_g: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device).sigmoid()
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1 if use_g else None
    A = _make_wy_inverse(1, T, HV, BT, dtype)

    w_ref, u_ref = recompute_w_u_fwd_varlen_ref(k, v, beta, A, g, cu_seqlens)
    w_tri, u_tri = recompute_w_u_fwd(k, v, beta, A, g, cu_seqlens=cu_seqlens)

    assert_close('u', u_ref, u_tri, 0.005)
    assert_close('w', w_ref, w_tri, 0.005)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'cu_seqlens', 'dtype', 'beta_dtype'),
    [
        pytest.param(H, HV, D, cu_seqlens, dtype, beta_dtype,
                     id=f"H{H}-HV{HV}-D{D}-cu{cu_seqlens}-{dtype}"
                     + ("" if beta_dtype == dtype else f"-beta_{str(beta_dtype).split('.')[-1]}"))
        for (H, HV, D, cu_seqlens, dtype, beta_dtype) in [
            (2, 2, 64, [0, 64, 128], torch.bfloat16, torch.bfloat16),
            (2, 4, 64, [0, 128, 256], torch.bfloat16, torch.bfloat16),
            (1, 1, 64, [0, 64, 128], torch.bfloat16, torch.bfloat16),
            # mixed dtype on the varlen path: same no-g k*beta promotion as above
            (2, 2, 64, [0, 64, 128], torch.bfloat16, torch.float32),
            (2, 4, 64, [0, 128, 256], torch.bfloat16, torch.float32),
            (1, 1, 64, [0, 64, 128], torch.float16, torch.float32),
        ]
    ],
)
def test_prepare_wy_repr_bwd_varlen(
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    beta_dtype: torch.dtype,
):
    torch.manual_seed(42)
    BT = 64
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = F.normalize(k, p=2, dim=-1)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=beta_dtype, device=device).sigmoid()
    A = chunk_kkt_solve_ref(k, None, beta, BT)
    dw = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(1, T, HV, D, dtype=dtype, device=device)

    dk_ref, dv_ref, db_ref, _ = prepare_wy_repr_bwd_varlen_ref(
        k, v, beta, A, dw, du, None, cu_seqlens, BT,
    )
    dk_tri, dv_tri, db_tri, dg_tri = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=None, cu_seqlens=cu_seqlens,
    )

    assert_close('dk', dk_ref, dk_tri, 0.006)
    assert_close('dv', dv_ref, dv_tri, 0.006)
    assert_close('db', db_ref, db_tri, 0.006)
    # each gradient follows its own input dtype: db tracks beta, not k/v
    assert (dk_tri.dtype, dv_tri.dtype, db_tri.dtype) == (dtype, dtype, beta_dtype)
    assert dg_tri is None


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_h0', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_h0, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_h0{use_h0}-{dtype}")
        for (B, T, H, HV, D, use_h0, dtype) in [
            (2, 128, 2, 2, 64, True, torch.bfloat16),
            (2, 128, 2, 4, 64, False, torch.bfloat16),
            (1, 128, 4, 4, 32, True, torch.float16),
        ]
    ],
)
def test_gdn_full_bwd(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_h0: bool,
    dtype: torch.dtype,
):
    """Validate the full GDN backward pipeline against torch-fwd + autograd.

    This is the same reference style as `tests/ops/test_gdn.py` (torch forward
    + autograd), and is used here as the ground truth to (a) validate the whole
    backward pipeline end-to-end and (b) cross-check the per-kernel backward
    baselines. A real Triton kernel bug (e.g. the prepare_wy_repr_bwd issue from
    #984) shows up here as a mismatched input gradient.
    """
    torch.manual_seed(42)
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = _make_gate(B, T, HV)
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    dht = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # match tests/ops/test_gdn.py: L2-normalize q and k before the op so the
    # gradients are comparable and the chunk-kernel inputs stay bounded.
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)

    ref = gdn_bwd_autograd(q, k, v, beta, g, h0, do, dht, scale)

    q_t = q.detach().requires_grad_()
    k_t = k.detach().requires_grad_()
    v_t = v.detach().requires_grad_()
    beta_t = beta.detach().requires_grad_()
    g_t = g.detach().requires_grad_()
    h0_t = h0.detach().requires_grad_() if h0 is not None else None
    o, final_state = chunk_gated_delta_rule(
        q_t, k_t, v_t, g_t, beta_t, scale, h0_t, output_final_state=True,
    )
    loss = (do * o).sum() + (dht * final_state).sum()
    loss.backward()

    assert_close('dq', ref['dq'].to(dtype), q_t.grad, 0.006)
    assert_close('dk', ref['dk'].to(dtype), k_t.grad, 0.008)
    assert_close('dv', ref['dv'].to(dtype), v_t.grad, 0.006)
    assert_close('dbeta', ref['dbeta'].to(dtype), beta_t.grad, 0.008)
    assert_close('dg', ref['dg'].to(dtype), g_t.grad, 0.008)
    if use_h0:
        assert_close('dh0', ref['dh0'], h0_t.grad, 0.006)


def chunk_gated_delta_rule_bwd_dhu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    h0: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    dv_local: torch.Tensor,
    scale: float,
    chunk_size: int = 64,
    gk: torch.Tensor | None = None,
    state_v_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Torch baseline for `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`.

    The kernel's `dh` is the gradient w.r.t. the chunk-*end* states, produced by a
    reverse recurrence that autodiff on the forward states cannot reproduce
    directly (the reverse-pass gradient flows through a running accumulator, not
    through the stored forward states). We therefore evaluate that same reverse
    recurrence in plain torch:

        b_dh = dht
        for it = NT-1 ... 0:
            dh[it]  = b_dh
            b_dv    = (k[it] @ b_dh) * exp2(g_last[it] - g[it]) + dv_local[it]
            dv2[it] = b_dv
            b_dh    = b_dh * exp2(g_last[it]) [* exp2(gk_last[it])]
                      + (q_gated[it]^T @ do[it]) * scale
                      - w[it]^T @ b_dv
        dh0   = b_dh

    With `state_v_first=True`, `b_dh`/`dh`/`dht`/`dh0` are `[..., V, K]` and the
    contractions are transposed accordingly. `gk` is the per-key vector gate
    `[B, T, HV, K]`. `u` is unused (the kernel consumes `dv_local`) and kept only
    for a uniform call signature.
    """
    del u  # unused: the kernel differentiates w.r.t. dv_local, not u
    B, T, H, K = k.shape
    HV = do.shape[2]
    V = do.shape[3]
    BT = chunk_size
    assert T % BT == 0
    NT = T // BT

    if HV != H:
        q_hv = q.float().repeat_interleave(HV // H, dim=2)
        k_hv = k.float().repeat_interleave(HV // H, dim=2)
    else:
        q_hv = q.float()
        k_hv = k.float()
    w_f = w.float()
    do_f = do.float()
    dv_f = dv_local.float()
    g_f = g.float() if g is not None else None
    gk_f = gk.float() if gk is not None else None

    if state_v_first:
        dh = torch.zeros(B, NT, HV, V, K, dtype=torch.float32, device=k.device)
        dh_shape = (B, HV, V, K)
        kdh_eq, qdo_eq, wdv_eq = 'bthk,bhvk->bthv', 'bthk,bthv->bhvk', 'bthk,bthv->bhvk'
    else:
        dh = torch.zeros(B, NT, HV, K, V, dtype=torch.float32, device=k.device)
        dh_shape = (B, HV, K, V)
        kdh_eq, qdo_eq, wdv_eq = 'bthk,bhkv->bthv', 'bthk,bthv->bhkv', 'bthk,bthv->bhkv'
    dv2 = torch.zeros(B, T, HV, V, dtype=torch.float32, device=k.device)
    if dht is not None:
        b_dh = dht.float().clone()
    else:
        b_dh = torch.zeros(*dh_shape, dtype=torch.float32, device=k.device)

    for it in range(NT - 1, -1, -1):
        s, e = it * BT, (it + 1) * BT
        dh[:, it] = b_dh
        q_c = q_hv[:, s:e]            # [B, BT, HV, K]
        k_c = k_hv[:, s:e]            # [B, BT, HV, K]
        w_c = w_f[:, s:e]             # [B, BT, HV, K]
        do_c = do_f[:, s:e]           # [B, BT, HV, V]
        dv_c = dv_f[:, s:e]           # [B, BT, HV, V]
        kdh = torch.einsum(kdh_eq, k_c, b_dh)   # [B, BT, HV, V]
        if g_f is not None:
            g_c = g_f[:, s:e]         # [B, BT, HV]
            g_last = g_c[:, -1]       # [B, HV]
            b_dv = kdh * torch.exp2(g_last[:, None, :, None] - g_c[:, :, :, None]) + dv_c
            q_gated = q_c * torch.exp2(g_c)[:, :, :, None]
            b_dh = b_dh * torch.exp2(g_last)[:, :, None, None]
        else:
            b_dv = kdh + dv_c
            q_gated = q_c
        dv2[:, s:e] = b_dv
        if gk_f is not None:
            gk_last = torch.exp2(gk_f[:, e - 1])  # [B, HV, K]
            if state_v_first:
                b_dh = b_dh * gk_last[:, :, None, :]
            else:
                b_dh = b_dh * gk_last[:, :, :, None]
        b_dh = b_dh + torch.einsum(qdo_eq, q_gated, do_c) * scale
        b_dh = b_dh - torch.einsum(wdv_eq, w_c, b_dv)

    dh0 = b_dh if h0 is not None else None
    return dh, dh0, dv2


@pytest.mark.skipif(not IS_PPU, reason='PPU-only tuning over BK=32/64/128')
@pytest.mark.parametrize('K', [32, 128, 129, 160, 192, 193, 256])
@pytest.mark.parametrize('keyword_launch', [False, True])
def test_chunk_gated_delta_rule_bwd_dhu_prune_configs(K, keyword_launch):
    # the BK-tuned kernel lives in the PPU backend; the mainline keeps the upstream one
    from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
    configs = chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64.fn.configs
    if keyword_launch:
        kept = _prune_dhu_configs(configs, {}, K=K)
    else:
        kept = _prune_dhu_configs(configs, {'K': K})
    expected_bk = {32, 64, 128} if K <= 128 else ({64, 128} if K <= 192 else {128})
    assert {c.kwargs['BK'] for c in kept} == expected_bk
    assert kept == [c for c in configs if c.kwargs['BK'] in expected_bk]
    assert all(4 * c.kwargs['BK'] >= K for c in kept)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_h0', 'use_g', 'dtype'),
    [
        pytest.param(B, T, H, HV, D, use_h0, use_g, dtype,
                     id=f"B{B}-T{T}-H{H}-HV{HV}-D{D}-use_h0{use_h0}-use_g{use_g}-{dtype}")
        for (B, T, H, HV, D, use_h0, use_g, dtype) in [
            (2, 128, 2, 2, 64, True, True, torch.bfloat16),
            (2, 128, 2, 4, 64, False, True, torch.bfloat16),
            (1, 256, 4, 4, 32, True, True, torch.float16),
            (2, 128, 2, 2, 64, True, False, torch.bfloat16),
            (1, 128, 2, 2, 96, True, True, torch.bfloat16),
            (1, 128, 2, 2, 100, True, False, torch.float16),
            (1, 128, 1, 1, 160, True, True, torch.bfloat16),
            (1, 128, 1, 1, 192, True, True, torch.bfloat16),
            (1, 128, 1, 1, 160, True, False, torch.bfloat16),
            (1, 128, 1, 1, 192, True, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_gated_delta_rule_bwd_dhu(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_h0: bool,
    use_g: bool,
    dtype: torch.dtype,
    monkeypatch,
):
    torch.manual_seed(42)
    BT = 64
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = _make_gate(B, T, HV) if use_g else None
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device) if use_h0 else None
    dht = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # the kernel takes dv_local as input; compute it via its own baseline
    dv_local = chunk_bwd_dv_local_ref(q, k, do, g, scale, BT)
    dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu_ref(
        q, k, w, u, g, h0, do, dht, dv_local, scale, BT,
    )
    # on PPU the dispatched host launches the backend kernel, so pin its configs there
    if IS_PPU:
        from fla.ops.common.backends.ppu.chunk_delta_h import chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64 as dhu_kernel
    else:
        dhu_kernel = chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
    tuner = dhu_kernel.fn
    # checked one by one: autotune must not be trusted to land on a safe config by luck
    configs = _prune_dhu_configs(tuner.configs, {}, K=D) if IS_PPU and D in (160, 192) else [None]
    for config in configs:
        with monkeypatch.context() as patch:
            if config is not None:
                patch.setattr(tuner, 'configs', [config])
                patch.setattr(tuner, 'cache', {})
            dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
                q=q, k=k, w=w, g=g, h0=h0, dht=dht, do=do, dv=dv_local, scale=scale, chunk_size=BT,
            )
            if config is not None:
                assert tuner.best_config is config

        assert_close('dh', dh_ref.to(dtype), dh_tri, 0.006)
        assert_close('dv2', dv2_ref.to(dtype), dv2_tri, 0.006)
        if use_h0:
            assert_close('dh0', dh0_ref, dh0_tri, 0.006)


def test_chunk_gated_delta_rule_bwd_dhu_k256_state_v_first_gk():
    """K=V=256 + state_v_first + USE_GK so K-slabs 3/4 actually run."""
    torch.manual_seed(42)
    B, T, H, HV, D, BT = 1, 128, 1, 1, 256, 64
    dtype = torch.bfloat16
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    gk = torch.randn(B, T, HV, D, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    dht = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    dv_local = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu_ref(
        q, k, w, u, None, h0, do, dht, dv_local, scale, BT,
        gk=gk, state_v_first=True,
    )
    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, g=None, gk=gk, h0=h0, dht=dht, do=do, dv=dv_local,
        scale=scale, chunk_size=BT, state_v_first=True,
    )

    assert_close('dh', dh_ref.to(dtype), dh_tri, 0.006)
    assert_close('dv2', dv2_ref.to(dtype), dv2_tri, 0.006)
    assert_close('dh0', dh0_ref, dh0_tri, 0.006)


def test_chunk_gated_delta_rule_bwd_dhu_varlen_many_documents():
    """The backward counterpart of `test_chunk_gated_delta_rule_fwd_h_varlen_many_documents`."""
    torch.manual_seed(42)
    BT, H, HV, D, dtype = 64, 32, 32, 32, torch.bfloat16
    n_docs, doc_len = 2050, 16
    T, split = n_docs * doc_len, n_docs // 2
    scale = D ** -0.5

    cu_seqlens = _uniform_cu_seqlens(n_docs, doc_len)
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    w = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    dv = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)
    dht = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)

    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, g=g, h0=h0, dht=dht, do=do, dv=dv, scale=scale,
        cu_seqlens=cu_seqlens, chunk_size=BT,
    )

    halves = [(0, split), (split, n_docs)]
    parts = [
        chunk_gated_delta_rule_bwd_dhu(
            q=q[:, lo * doc_len:hi * doc_len],
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            h0=h0[lo:hi],
            dht=dht[lo:hi],
            do=do[:, lo * doc_len:hi * doc_len],
            dv=dv[:, lo * doc_len:hi * doc_len],
            scale=scale,
            cu_seqlens=_uniform_cu_seqlens(hi - lo, doc_len),
            chunk_size=BT,
        )
        for lo, hi in halves
    ]

    assert_close('dh', torch.cat([p[0] for p in parts], dim=1), dh_tri, 0.006)
    assert_close('dh0', torch.cat([p[1] for p in parts], dim=0), dh0_tri, 0.006)
    assert_close('dv2', torch.cat([p[2] for p in parts], dim=1), dv2_tri, 0.006)


@pytest.mark.parametrize(
    ('B', 'T', 'HV', 'K', 'G', 'dtype'),
    [
        pytest.param(B, T, HV, K, G, dtype, id=f"B{B}-T{T}-HV{HV}-K{K}-G{G}-{dtype}")
        for (B, T, HV, K, G, dtype) in [
            (1, 1024, 32, 128, 2, torch.bfloat16),
            (1, 1024, 48, 128, 2, torch.bfloat16),
            (2, 256, 8, 64, 2, torch.float16),
            (1, 128, 4, 32, 2, torch.float32),
            # 35 rows: the last block is partial and the group is not 2
            (1, 7, 15, 128, 3, torch.bfloat16),
            # K not a power of two: the kernel would need a masked load, torch takes over
            (1, 64, 12, 100, 3, torch.bfloat16),
        ]
    ],
)
def test_sum_group_heads(B: int, T: int, HV: int, K: int, G: int, dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(B, T, HV, K, dtype=dtype, device=device)
    ref = x.view(B, T, HV // G, G, K).sum(3)
    out = sum_group_heads(x, G)

    assert out.shape == ref.shape
    assert out.dtype == dtype
    assert_close('sum_group_heads', ref, out, 0.005)
    if G == 2:
        # one fp32 add per element: there is no summation order to differ from torch
        assert torch.equal(out, ref)

    # a strided head slice must reduce the same logical heads as the contiguous layout
    xnc = torch.randn(B, T, 2 * HV, K, dtype=dtype, device=device)[:, :, ::2, :]
    assert torch.equal(sum_group_heads(xnc, G), xnc.reshape(B, T, HV // G, G, K).sum(3))

    if not K & (K - 1):
        # the 64-bit index variant only turns on above 2**31 elements, so run the
        # kernel directly to at least compile and check it on this shape
        n_rows = B * T * (HV // G)
        out64 = torch.empty_like(out)
        group_heads_sum_kernel[(triton.cdiv(n_rows, 1024 // K),)](
            x, out64, n_rows, G=G, K=K, BLOCK_R=max(1, 1024 // K), I64=True, num_warps=4,
        )
        assert torch.equal(out64, out)

    # a single head per group is the identity and must not launch anything
    assert sum_group_heads(x, 1) is x


@pytest.mark.skipif(not IS_PPU, reason='PPU CP pre-process kernel')
@pytest.mark.parametrize('K', [16, 64, 128])
def test_cp_pre_process_fwd_merged_explicit_block_size(K: int):
    # Megatron gdp.py launches the CP pre-process with an explicit BLOCK_SIZE
    # (32 if K <= 64 else 64); autotuning BLOCK_SIZE would reject that launch
    # as a conflicting meta-parameter. The column tiling must not change the
    # result either.
    from fla.ops.cp.backends.ppu.chunk_delta_h import pre_process_fwd_kernel_merged

    T, H, BT = 256, 8, 64
    dtype = torch.bfloat16
    k = torch.randn(T, H, K, device=device, dtype=dtype) * 0.1
    w = torch.randn(T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(T, H, K, device=device, dtype=dtype) * 0.1
    g = _make_gate(1, T, H, chunk_size=BT).squeeze(0)

    results = {}
    for bs in ([32, 64, 128] if K >= 128 else [32, 64]):
        u = v.clone()
        hm = torch.zeros(H, K, 2 * K, device=device, dtype=torch.float32)
        grid = ((triton.cdiv(K, bs) + triton.cdiv(K, bs)) * H,)
        pre_process_fwd_kernel_merged[grid](
            k=k, v=v, w=w, g=g, gk=None, bg=None, u=u, hm=hm, cu_seqlens=None,
            T=T, H=H, HV=H, K=K, V=K, BT=BT, BK1=triton.next_power_of_2(K),
            BLOCK_SIZE=bs, MULTI_SEQS=False,
        )
        assert torch.isfinite(u).all() and torch.isfinite(hm).all()
        assert hm.abs().sum() > 0
        results[bs] = (u, hm)

    ref_u, ref_hm = results[32]
    for bs, (u, hm) in results.items():
        assert_close(f'u_bs{bs}', ref_u, u, 0.005)
        assert_close(f'hm_bs{bs}', ref_hm, hm, 0.005)
