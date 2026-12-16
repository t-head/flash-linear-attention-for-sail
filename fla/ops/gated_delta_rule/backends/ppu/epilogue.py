# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import triton
import triton.language as tl


@triton.jit
def _sum_group(d, p, mask, G: tl.constexpr):
    grad = tl.load(d + p, mask, 0).to(tl.float32)
    for i in tl.static_range(1, G):
        grad += tl.load(d + p + i * 128, mask, 0).to(tl.float32)
    return grad.to(d.dtype.element_ty).to(tl.float32)


@triton.jit
def _grouped_norm_bwd_kernel(y, rstd, d0, d1, dx, rows, G: tl.constexpr, ADD: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.arange(0, 128)
    p = row[:, None] * (G * 128) + col[None, :]
    # Round each group sum and the key-gradient addition before normalization.
    grad = _sum_group(d0, p, row[:, None] < rows, G)
    if ADD:
        other = _sum_group(d1, p, row[:, None] < rows, G)
        grad = (grad + other).to(d0.dtype.element_ty).to(tl.float32)
    off = row[:, None] * 128 + col[None, :]
    normalized = tl.load(y + off, row[:, None] < rows, 0).to(tl.float32)
    inv = tl.load(rstd + row, row < rows, 0)
    result = grad * inv[:, None] - tl.sum(grad * normalized, 1)[:, None] * normalized * inv[:, None]
    tl.store(dx + off, result.to(dx.dtype.element_ty), row[:, None] < rows)
