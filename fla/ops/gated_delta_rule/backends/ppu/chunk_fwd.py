# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PPU fused kkt + solve_tril path for the GDN intra-chunk forward."""

import torch
import triton
import triton.language as tl

from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.ops.utils.solve_tril import solve_tril
from fla.utils import IS_PPU_810E, IS_PPU_M890, IS_TF32_SUPPORTED, autotune_cache_kwargs

if IS_TF32_SUPPORTED:
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32')
else:
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')

# The diagonal-block inverse is the base of every later term, and its rounding error
# is amplified by each doubling level. Plain tf32 there costs ~1e-2 on the solved
# matrix; tf32x3 (3-pass) matches fp32 to ~1e-7 for a third of the fp32 FMA cost.
SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('tf32x3' if IS_TF32_SUPPORTED else 'ieee')

# The wider grid only earns its keep on the 890P it was swept on. Anywhere else a
# fresh process pays for every config of every new (H, HV, K, BC) key before the
# first call returns, and BK=128 is far more expensive to compile than it is to
# run: on ZW-810E it turned the chunk_solve UT from 13 s into 211 s. BK=128 and
# 4 stages never won a measured 890P shape, so the 890P grid keeps the winner
# (BK=64 / 1 warp / 2 stages) and drops them; other boards keep the upstream
# grid, and the 810E adds single-stage variants of its winner.
_KKT_SOLVE_PRUNE = None
if IS_PPU_M890:
    _KKT_SOLVE_CONFIGS = [
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64]
        for num_warps in [1, 2]
        for num_stages in [2, 3]
    ]
elif IS_PPU_810E:
    # The k loop runs only K/BK iterations, so there is little load latency to
    # hide, while extra pipeline stages double-buffer the k tiles in shared
    # memory and add TSM load conflicts on an already busy memory pipe. Keep
    # the upstream grid and add single-stage variants of its winner. BK=128
    # loads each full K row in one transaction instead of two half-row loads.
    _KKT_SOLVE_CONFIGS = [
        triton.Config({'BK': BK}, num_warps=num_warps)
        for BK in [32, 64]
        for num_warps in [1, 2, 4]
    ] + [
        triton.Config({'BK': 64}, num_warps=1, num_stages=1),
        triton.Config({'BK': 128}, num_warps=1, num_stages=1),
    ]

    def _prune_kkt_solve_configs(configs, named_args, **kwargs):
        # The full-width BK=128 tile needs enough value heads per chunk to pay
        # off; at small HV autotune can pick it on a reading that does not hold
        # in steady state, so keep it out of the sweep there.
        hv = named_args.get('HV', kwargs.get('HV', 0))
        if hv < 8:
            return [c for c in configs if c.kwargs.get('BK') != 128]
        return configs

    _KKT_SOLVE_PRUNE = {'early_config_prune': _prune_kkt_solve_configs}
else:
    _KKT_SOLVE_CONFIGS = [
        triton.Config({'BK': BK}, num_warps=num_warps)
        for BK in [32, 64]
        for num_warps in [1, 2, 4]
    ]

# narrow key tiles can hold all four masked sub-chunks
_MASKED_KKT_MAX_BK = tl.constexpr(32 if IS_PPU_M890 else 64 if IS_PPU_810E else 0)
_BATCH_DIAGONALS = tl.constexpr(IS_PPU_M890)
_ON_810E = tl.constexpr(IS_PPU_810E)

# M890P: heads on the fastest grid axis run the GQA-group heads sharing a k tile
# back-to-back. The launcher reads this same constant so the grid cannot drift.
_SWAP_GRID = tl.constexpr(IS_PPU_M890)
# Grid axes 1 and 2 are limited to 65535 blocks; axis 0 is not. Swapping puts NT on
# axis 1, so the swap is only legal while NT fits there. Packed varlen inputs can
# exceed it (one chunk per document), and those must keep NT on axis 0.
_GRID_AXIS1_MAX = 65535


@triton.jit
def _nilpotent_inverse(b_N, m_I, BC: tl.constexpr, PRECISION: tl.constexpr):
    """prod_{j<log2(BC)} (I + N^(2^j)) = sum_k N^k, exact when N^BC == 0.

    Only used with BC <= 8, i.e. at most the (I + N)(I + N^2)(I + N^4) product.
    """
    b_P = b_N + m_I
    b_N2 = tl.dot(b_N, b_N, input_precision=PRECISION)
    b_P = b_P + tl.dot(b_P, b_N2, input_precision=PRECISION)
    if BC > 4:
        b_N4 = tl.dot(b_N2, b_N2, input_precision=PRECISION)
        b_P = b_P + tl.dot(b_P, b_N4, input_precision=PRECISION)
    return b_P


@triton.jit
def _tril_inverse_neumann(b_A, m_I, BC: tl.constexpr, PRECISION: tl.constexpr):
    """(I + A)^-1 for strictly-lower-triangular A, by nilpotent doubling.

    A^BC == 0, so (I + A)^-1 = sum_k (-A)^k = prod_j (I + N^(2^j)), N = -A,
    with log2(BC) factors, all on tensor cores instead of BC-2 serial row
    eliminations.

    Doubling a whole [BC, BC] block is exact in exact arithmetic but not backward
    stable: the intermediates reach ||N||^(2^j) while the result is O(1), so the
    fp32 accumulations cancel. With correlated keys and beta near 2 (the
    `allow_neg_eigval` range) a 16x16 block of 31/16 loses the [15, 0] entry,
    -0.7849456 -> -0.71875; rows-elimination stays at 1e-7. For BC == 16 the
    block is therefore split into its two 8x8 diagonal halves,

        X = [[X00, 0], [-X11 A10 X00, X11]],

    where X00 and X11 are exact 8-level doublings (N^8 == 0 there) of the
    block-diagonal part D of N = -A: D^k keeps only the two diagonal blocks, so
    the same doubling sequence yields blockdiag(X00, X11) at the cost of the
    unsplit call. Every intermediate then stays within reach of the fp32
    mantissa: the same block lands at 4e-6.
    """
    b_N = -b_A
    if BC <= 8:
        b_X = _nilpotent_inverse(b_N, m_I, BC, PRECISION)
    else:
        m_lo = tl.arange(0, BC) < BC // 2
        m_hi = tl.arange(0, BC) >= BC // 2
        b_A10 = tl.where(m_hi[:, None] & m_lo[None, :], b_A, 0.)
        # N10 == -A10, so adding A10 back zeroes the off-diagonal block.
        b_P = _nilpotent_inverse(b_N + b_A10, m_I, BC // 2, PRECISION)
        b_X = b_P - tl.dot(tl.dot(b_P, b_A10, input_precision=PRECISION), b_P,
                           input_precision=PRECISION)
    return b_X


@triton.jit
def _paired_tril_inverse(a, b, m_I, BC: tl.constexpr, PRECISION: tl.constexpr):
    """Solve adjacent blocks with the same two half-block inverses as _tril_inverse_neumann."""
    half: tl.constexpr = BC // 2
    i = tl.arange(0, BC)
    lower = (i[:, None] >= half) & (i[None, :] < half)
    pair = tl.permute(tl.join(a, b), (2, 0, 1))
    n = -pair + tl.where(lower, pair, 0.)
    p = n + m_I
    n2 = tl.dot(n, n, input_precision=PRECISION)
    # stack the two products that share N^2 as their right operand
    stack = tl.reshape(tl.permute(tl.join(n2, p), (0, 3, 1, 2)), (2, 2 * BC, BC))
    products = tl.dot(stack, n2, input_precision=PRECISION)
    n4, pn2 = tl.split(tl.permute(tl.reshape(products, (2, 2, BC, BC)), (0, 2, 3, 1)))
    p = p + pn2
    diag = p + tl.dot(p, n4, input_precision=PRECISION)

    # pack the corrections on the diagonal to keep the two solves independent
    left, right = tl.split(tl.permute(tl.reshape(diag, (2, 2, half, 2, half)), (0, 2, 4, 1, 3)))
    x00, _ = tl.split(left)
    _, x11 = tl.split(right)
    left, _ = tl.split(tl.permute(tl.reshape(pair, (2, 2, half, 2, half)), (0, 2, 4, 1, 3)))
    _, a10 = tl.split(left)
    operands = (x11, a10, x00)
    packed = ()
    on_diag = (i[:, None] // half) == (i[None, :] // half)
    for j in tl.static_range(3):
        block = operands[j]
        tile = tl.reshape(tl.permute(tl.join(block, block), (0, 1, 3, 2)), (BC, BC))
        packed += (tl.where(on_diag, tile, 0.),)
    prod = tl.dot(packed[0], packed[1], input_precision=PRECISION)
    corr = tl.dot(prod, packed[2], input_precision=PRECISION)

    # restore the lower-left block of each inverse
    left, right = tl.split(tl.permute(tl.reshape(corr, (2, half, 2, half)), (1, 3, 0, 2)))
    first, _ = tl.split(left)
    _, second = tl.split(right)
    both = tl.permute(tl.join(first, second), (2, 0, 1))
    cols = tl.permute(tl.join(both, both), (0, 1, 3, 2))
    rows = tl.permute(tl.join(cols, cols), (0, 4, 1, 2, 3))
    inverse = diag - tl.where(lower, tl.reshape(rows, (2, BC, BC)), 0.)
    return tl.split(tl.permute(inverse, (1, 2, 0)))


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_KKT_SOLVE_CONFIGS,
    key=['H', 'HV', 'K', 'BC'],
    prune_configs_by=_KKT_SOLVE_PRUNE,
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kkt_solve_kernel(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SWAP_GRID: tl.constexpr = False,
):
    """
    Fused kernel: compute beta * K @ K^T (lower triangular) + solve_tril (I+A)^{-1} in one pass.

    This kernel fuses chunk_scaled_dot_kkt_fwd and solve_tril into a single kernel,
    avoiding the HBM round-trip for the intermediate A matrix.

    Steps:
    1. Compute all 10 lower-triangular [BC, BC] blocks of beta * K @ K^T in registers
    2. Apply gate and beta scaling
    3. Invert the diagonal blocks by nilpotent doubling (all matmul)
    4. Block merge to get full (I+A)^{-1}
    5. Write result to A (output)
    """
    if SWAP_GRID:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    CHUNK_GATES: tl.constexpr = (
        _ON_810E and HV == 4 and H == 2 and USE_G and K == 128 and BT == 64 and BC == 16
        and BK == 32 and k.dtype.element_ty == tl.bfloat16 and A.dtype.element_ty == tl.bfloat16
    )
    if i_t * BT >= T:
        return

    if CHUNK_GATES:
        bos += i_t * BT
        T -= i_t * BT
        i_t = 0

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    k += (bos * H + i_h // (HV // H)) * K
    A += (bos * HV + i_h) * BT

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    # load beta for each sub-chunk
    if CHUNK_GATES:
        rows = i_tc0 + tl.arange(0, BT)
        p_tile = beta + bos * HV + i_h + rows * HV
        values = tl.load(p_tile, mask=rows < T, other=0.0).to(tl.float32)
        first, last = tl.split(tl.permute(tl.reshape(values, (2, 2, BC)), (2, 1, 0)))
        b_b0, b_b1 = tl.split(first)
        b_b2, b_b3 = tl.split(last)
    else:
        p_b0 = beta + bos * HV + i_h + (i_tc0 + o_i) * HV
        p_b1 = beta + bos * HV + i_h + (i_tc1 + o_i) * HV
        p_b2 = beta + bos * HV + i_h + (i_tc2 + o_i) * HV
        p_b3 = beta + bos * HV + i_h + (i_tc3 + o_i) * HV
        b_b0 = tl.load(p_b0, mask=m_tc0, other=0.0).to(tl.float32)
        b_b1 = tl.load(p_b1, mask=m_tc1, other=0.0).to(tl.float32)
        b_b2 = tl.load(p_b2, mask=m_tc2, other=0.0).to(tl.float32)
        b_b3 = tl.load(p_b3, mask=m_tc3, other=0.0).to(tl.float32)

    # load gate if used
    if USE_G:
        if CHUNK_GATES:
            rows = i_tc0 + tl.arange(0, BT)
            p_tile = g + bos * HV + i_h + rows * HV
            values = tl.load(p_tile, mask=rows < T, other=0.0).to(tl.float32)
            first, last = tl.split(tl.permute(tl.reshape(values, (2, 2, BC)), (2, 1, 0)))
            b_g0, b_g1 = tl.split(first)
            b_g2, b_g3 = tl.split(last)
        else:
            p_g0 = g + bos * HV + i_h + (i_tc0 + o_i) * HV
            p_g1 = g + bos * HV + i_h + (i_tc1 + o_i) * HV
            p_g2 = g + bos * HV + i_h + (i_tc2 + o_i) * HV
            p_g3 = g + bos * HV + i_h + (i_tc3 + o_i) * HV

            b_g0 = tl.load(p_g0, mask=m_tc0, other=0.0).to(tl.float32)
            b_g1 = tl.load(p_g1, mask=m_tc1, other=0.0).to(tl.float32)
            b_g2 = tl.load(p_g2, mask=m_tc2, other=0.0).to(tl.float32)
            b_g3 = tl.load(p_g3, mask=m_tc3, other=0.0).to(tl.float32)

    ############################################################################
    # Step 1: compute all 10 lower-triangular [BC, BC] blocks of K @ K^T
    ############################################################################

    STAGE_KEYS: tl.constexpr = (
        _ON_810E and USE_G
        and ((HV == 8 and (H == 2 or H == 4)) or (HV == 16 and H == 4))
        and K == 128 and BK == 64 and BT == 64 and BC == 16
        and k.dtype.element_ty == tl.bfloat16 and A.dtype.element_ty == tl.bfloat16
    )

    # 4 diagonal blocks
    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A33 = tl.zeros([BC, BC], dtype=tl.float32)

    # 6 off-diagonal blocks
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        p_k0 = k + (i_tc0 + o_i)[:, None] * (H*K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & (o_k[None, :] < K), other=0.0)
        if STAGE_KEYS:
            b_k1 = tl.load(p_k0 + BC * (H*K), mask=m_tc1[:, None], other=0.0)
            b_k2 = tl.load(p_k0 + 2 * BC * (H*K), mask=m_tc2[:, None], other=0.0)
            b_k3 = tl.load(p_k0 + 3 * BC * (H*K), mask=m_tc3[:, None], other=0.0)
        # diagonal block 0
        b_A00 = tl.dot(b_k0, tl.trans(b_k0), b_A00)

        if BK <= _MASKED_KKT_MAX_BK or i_tc1 < T:
            if not STAGE_KEYS:
                p_k1 = k + (i_tc1 + o_i)[:, None] * (H*K) + o_k[None, :]
                b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & (o_k[None, :] < K), other=0.0)
            # diagonal block 1
            b_A11 = tl.dot(b_k1, tl.trans(b_k1), b_A11)
            # off-diagonal (1,0)
            b_A10 = tl.dot(b_k1, tl.trans(b_k0), b_A10)

            if BK <= _MASKED_KKT_MAX_BK or i_tc2 < T:
                if not STAGE_KEYS:
                    p_k2 = k + (i_tc2 + o_i)[:, None] * (H*K) + o_k[None, :]
                    b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & (o_k[None, :] < K), other=0.0)
                # diagonal block 2
                b_A22 = tl.dot(b_k2, tl.trans(b_k2), b_A22)
                # off-diagonal (2,0), (2,1)
                b_A20 = tl.dot(b_k2, tl.trans(b_k0), b_A20)
                b_A21 = tl.dot(b_k2, tl.trans(b_k1), b_A21)

                if BK <= _MASKED_KKT_MAX_BK or i_tc3 < T:
                    if not STAGE_KEYS:
                        p_k3 = k + (i_tc3 + o_i)[:, None] * (H*K) + o_k[None, :]
                        b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & (o_k[None, :] < K), other=0.0)
                    # diagonal block 3
                    b_A33 = tl.dot(b_k3, tl.trans(b_k3), b_A33)
                    # off-diagonal (3,0), (3,1), (3,2)
                    b_A30 = tl.dot(b_k3, tl.trans(b_k0), b_A30)
                    b_A31 = tl.dot(b_k3, tl.trans(b_k1), b_A31)
                    b_A32 = tl.dot(b_k3, tl.trans(b_k2), b_A32)

    ############################################################################
    # Step 2: apply gate and beta scaling
    ############################################################################

    # apply gate, beta scaling, and masking
    # m_d: strictly lower triangular mask for diagonal blocks
    # m_tc: boundary mask to prevent NaN from 0 * inf (IEEE 754) when
    #   out-of-bounds g loads as 0 via boundary_check and exp2(0 - g_inbounds) overflows
    m_d = o_i[:, None] > o_i[None, :]

    if USE_G:
        b_A00 *= tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], exp2(b_g0[:, None] - b_g0[None, :]), 0.)
        b_A11 *= tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], exp2(b_g1[:, None] - b_g1[None, :]), 0.)
        b_A22 *= tl.where(m_d & m_tc2[:, None] & m_tc2[None, :], exp2(b_g2[:, None] - b_g2[None, :]), 0.)
        b_A33 *= tl.where(m_d & m_tc3[:, None] & m_tc3[None, :], exp2(b_g3[:, None] - b_g3[None, :]), 0.)

        b_A10 *= tl.where(m_tc1[:, None] & m_tc0[None, :], exp2(b_g1[:, None] - b_g0[None, :]), 0.)
        b_A20 *= tl.where(m_tc2[:, None] & m_tc0[None, :], exp2(b_g2[:, None] - b_g0[None, :]), 0.)
        b_A21 *= tl.where(m_tc2[:, None] & m_tc1[None, :], exp2(b_g2[:, None] - b_g1[None, :]), 0.)
        b_A30 *= tl.where(m_tc3[:, None] & m_tc0[None, :], exp2(b_g3[:, None] - b_g0[None, :]), 0.)
        b_A31 *= tl.where(m_tc3[:, None] & m_tc1[None, :], exp2(b_g3[:, None] - b_g1[None, :]), 0.)
        b_A32 *= tl.where(m_tc3[:, None] & m_tc2[None, :], exp2(b_g3[:, None] - b_g2[None, :]), 0.)
    else:
        b_A00 = tl.where(m_d, b_A00, 0.)
        b_A11 = tl.where(m_d, b_A11, 0.)
        b_A22 = tl.where(m_d, b_A22, 0.)
        b_A33 = tl.where(m_d, b_A33, 0.)

    # diagonal blocks: scaled by beta
    b_A00 = b_A00 * b_b0[:, None]
    b_A11 = b_A11 * b_b1[:, None]
    b_A22 = b_A22 * b_b2[:, None]
    b_A33 = b_A33 * b_b3[:, None]

    # off-diagonal blocks: full block, scaled by beta
    b_A10 = b_A10 * b_b1[:, None]
    b_A20 = b_A20 * b_b2[:, None]
    b_A21 = b_A21 * b_b2[:, None]
    b_A30 = b_A30 * b_b3[:, None]
    b_A31 = b_A31 * b_b3[:, None]
    b_A32 = b_A32 * b_b3[:, None]

    ############################################################################
    # Step 3: invert the diagonal blocks -> (I + A_diag)^{-1}
    #
    # Nilpotent doubling: A_diag^BC == 0, so the inverse is the finite series
    # sum_k (-A_diag)^k, evaluated as log2(BC) matmul factors. Rows past T are
    # zero, which makes their inverse rows the identity, so the partial-chunk
    # case needs no extra handling.
    ############################################################################

    m_I = o_i[:, None] == o_i[None, :]

    PAIR_DIAGONALS: tl.constexpr = (
        _BATCH_DIAGONALS and BK == 32 and H < HV and HV <= 32 and USE_G and K == 128
        and BT == 64 and BC == 16 and k.dtype.element_ty == tl.bfloat16 and A.dtype.element_ty == tl.bfloat16
    )
    if PAIR_DIAGONALS:
        b_Ai00, b_Ai11 = _paired_tril_inverse(b_A00, b_A11, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)
        b_Ai22, b_Ai33 = _paired_tril_inverse(b_A22, b_A33, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)
    else:
        b_Ai00 = _tril_inverse_neumann(b_A00, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)
        b_Ai11 = _tril_inverse_neumann(b_A11, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)
        b_Ai22 = _tril_inverse_neumann(b_A22, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)
        b_Ai33 = _tril_inverse_neumann(b_A33, m_I, BC, SOLVE_TRIL_DIAG_PRECISION)

    ############################################################################
    # Step 4: block merge -> full (I + A)^{-1}
    ############################################################################

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_A10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai00,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_A21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai11,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_A32, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai22,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )

    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_A20, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_A21, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_A31, b_Ai11, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_A32, b_Ai21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_A30, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_A31, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_A32, b_Ai20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    ############################################################################
    # Step 5: store full (I + A)^{-1} to output A
    ############################################################################

    p_A00 = A + (i_tc0 + o_i)[:, None] * (HV*BT) + o_i[None, :]
    p_A10 = A + (i_tc1 + o_i)[:, None] * (HV*BT) + o_i[None, :]
    p_A11 = A + (i_tc1 + o_i)[:, None] * (HV*BT) + (BC + o_i)[None, :]
    p_A20 = A + (i_tc2 + o_i)[:, None] * (HV*BT) + o_i[None, :]
    p_A21 = A + (i_tc2 + o_i)[:, None] * (HV*BT) + (BC + o_i)[None, :]
    p_A22 = A + (i_tc2 + o_i)[:, None] * (HV*BT) + (2*BC + o_i)[None, :]
    p_A30 = A + (i_tc3 + o_i)[:, None] * (HV*BT) + o_i[None, :]
    p_A31 = A + (i_tc3 + o_i)[:, None] * (HV*BT) + (BC + o_i)[None, :]
    p_A32 = A + (i_tc3 + o_i)[:, None] * (HV*BT) + (2*BC + o_i)[None, :]
    p_A33 = A + (i_tc3 + o_i)[:, None] * (HV*BT) + (3*BC + o_i)[None, :]

    m_A0 = m_tc0[:, None] & (o_i[None, :] < BT)
    m_A1 = m_tc1[:, None] & (o_i[None, :] < BT)
    m_A2 = m_tc2[:, None] & (o_i[None, :] < BT)
    m_A3 = m_tc3[:, None] & (o_i[None, :] < BT)
    m_A11 = m_tc1[:, None] & ((BC + o_i)[None, :] < BT)
    m_A21 = m_tc2[:, None] & ((BC + o_i)[None, :] < BT)
    m_A22 = m_tc2[:, None] & ((2*BC + o_i)[None, :] < BT)
    m_A31 = m_tc3[:, None] & ((BC + o_i)[None, :] < BT)
    m_A32 = m_tc3[:, None] & ((2*BC + o_i)[None, :] < BT)
    m_A33 = m_tc3[:, None] & ((3*BC + o_i)[None, :] < BT)

    tl.store(p_A00, b_Ai00.to(A.dtype.element_ty), mask=m_A0)
    tl.store(p_A10, b_Ai10.to(A.dtype.element_ty), mask=m_A1)
    tl.store(p_A11, b_Ai11.to(A.dtype.element_ty), mask=m_A11)
    tl.store(p_A20, b_Ai20.to(A.dtype.element_ty), mask=m_A2)
    tl.store(p_A21, b_Ai21.to(A.dtype.element_ty), mask=m_A21)
    tl.store(p_A22, b_Ai22.to(A.dtype.element_ty), mask=m_A22)
    tl.store(p_A30, b_Ai30.to(A.dtype.element_ty), mask=m_A3)
    tl.store(p_A31, b_Ai31.to(A.dtype.element_ty), mask=m_A31)
    tl.store(p_A32, b_Ai32.to(A.dtype.element_ty), mask=m_A32)
    tl.store(p_A33, b_Ai33.to(A.dtype.element_ty), mask=m_A33)

    # The six upper-triangular blocks are exactly zero ((I+A)^{-1} of a lower-triangular
    # A is lower triangular). Writing them here lets the caller allocate A with
    # torch.empty instead of paying a separate full-tensor zero fill.
    b_zero = tl.zeros([BC, BC], dtype=A.dtype.element_ty)
    p_A01 = A + (i_tc0 + o_i)[:, None] * (HV*BT) + (BC + o_i)[None, :]
    p_A02 = A + (i_tc0 + o_i)[:, None] * (HV*BT) + (2*BC + o_i)[None, :]
    p_A03 = A + (i_tc0 + o_i)[:, None] * (HV*BT) + (3*BC + o_i)[None, :]
    p_A12 = A + (i_tc1 + o_i)[:, None] * (HV*BT) + (2*BC + o_i)[None, :]
    p_A13 = A + (i_tc1 + o_i)[:, None] * (HV*BT) + (3*BC + o_i)[None, :]
    p_A23 = A + (i_tc2 + o_i)[:, None] * (HV*BT) + (3*BC + o_i)[None, :]
    tl.store(p_A01, b_zero, mask=m_tc0[:, None])
    tl.store(p_A02, b_zero, mask=m_tc0[:, None])
    tl.store(p_A03, b_zero, mask=m_tc0[:, None])
    tl.store(p_A12, b_zero, mask=m_tc1[:, None])
    tl.store(p_A13, b_zero, mask=m_tc1[:, None])
    tl.store(p_A23, b_zero, mask=m_tc2[:, None])


def chunk_gated_delta_rule_fwd_intra_ppu(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    GDN intra-chunk forward: fused or unfused kkt + solve_tril + recompute_w_u.

    For ``chunk_size == 64``, this uses the fused kkt + solve_tril path. For
    other supported chunk sizes, it computes the mathematically equivalent
    representation with ``chunk_scaled_dot_kkt_fwd`` followed by ``solve_tril``.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        v (torch.Tensor):
            The value tensor of shape `[B, T, HV, V]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, HV]`. Default: `None`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, HV]`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths. Default: `None`.
        chunk_size (int):
            The chunk size. Default: 64.
        chunk_indices (torch.LongTensor):
            Precomputed chunk indices. Default: `None`.

    Returns:
        w (torch.Tensor): shape `[B, T, HV, K]`
        u (torch.Tensor): shape `[B, T, HV, V]`
        A (torch.Tensor): shape `[B, T, HV, BT]`, the solved (I+A)^{-1} matrix
    """
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"`chunk_size` must be 16, 32, or 64, got {chunk_size}.")

    B, T, H, K, HV = *k.shape, beta.shape[2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    if BT == 64:
        # Step 1: fused kkt + solve_tril
        BC = 16
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
        # Head-major order runs the heads sharing a k tile back to back. It pays at
        # small chunk counts, and at any chunk count when there is no GQA grouping
        # or HV is small; past that the order costs more than the reuse it buys.
        swap = _SWAP_GRID.value and NT <= _GRID_AXIS1_MAX and (H == HV or HV <= 16 or NT <= 128)
        grid = (B * HV, NT) if swap else (NT, B * HV)
        chunk_gated_delta_rule_fwd_kkt_solve_kernel[grid](
            k=k,
            g=g,
            beta=beta,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            SWAP_GRID=swap,
        )
    else:
        # Step 1: mathematically equivalent unfused kkt + solve_tril
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
            output_dtype=torch.float32,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
        )

    # Step 2: recompute_w_u
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, A
