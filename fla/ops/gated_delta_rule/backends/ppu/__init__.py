# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""M890P backend selection for gated delta rule."""

import os
from functools import cache

import torch

from fla.backends import BaseBackend, register
from fla.utils import find_spec_cached


@register('gated_delta_rule')
class PPUGDNBackend(BaseBackend):
    backend_type = 'ppu_gdn'
    env_var = 'FLA_PPU_GDN'
    default_enable = False
    priority = 2

    @classmethod
    @cache
    def is_available(cls) -> bool:
        try:
            return find_spec_cached('triton.experimental.gluon.language.ppu.ppu0015') is not None
        except ImportError:
            return False

    def chunk_gated_delta_rule_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        cp_context=None,
        **kwargs,
    ) -> tuple[bool, str | None]:
        if q.device.type != 'cuda' or 'M890P' not in torch.cuda.get_device_name(q.device):
            return False, 'requires M890P'
        if os.environ.get('PPU_ENABLE_FP32_MMA') != '1':
            return False, 'requires PPU_ENABLE_FP32_MMA=1'
        if not use_qk_l2norm_in_kernel:
            return False, 'requires internal Q/K normalization'
        if use_beta_sigmoid_in_kernel or allow_neg_eigval or chunk_indices is not None or cp_context is not None:
            return False, 'requires precomputed beta, internal chunk planning and no context parallelism'
        if cu_seqlens is None and (cu_seqlens_cpu is not None or state_v_first):
            return False, 'dense inputs require key-first state and no sequence offsets'
        if set(kwargs) - {'chunk_size', 'use_gate_in_kernel', 'A_log', 'dt_bias'}:
            return False, 'unsupported optional arguments'
        if (kwargs.get('chunk_size', 64) not in (32, 64) or kwargs.get('use_gate_in_kernel', False)
                or kwargs.get('A_log') is not None or kwargs.get('dt_bias') is not None):
            return False, 'requires precomputed gates and chunk_size=32 or 64'
        if q.ndim != 4 or q.shape != k.shape or v.ndim != 4:
            return False, 'requires matching four-dimensional Q/K tensors'
        if (q.shape[2:] != (16, 128) or v.shape[2:] not in ((32, 128), (48, 128)) or q.shape[:2] != v.shape[:2]
                or g.shape != v.shape[:3] or beta.shape != g.shape or q.shape[0] == 0 or q.shape[1] == 0):
            return False, 'requires nonempty Hq=Hk=16, Hv=32 or 48, K=V=128 tensors'
        if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
            return False, 'requires BF16 Q/K/V'
        if g.dtype != torch.float32 or beta.dtype != torch.float32:
            return False, 'requires FP32 gates and beta'
        tensors = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
        if any(x.device != q.device or not x.is_contiguous() for x in tensors):
            return False, 'requires contiguous tensors on one device'
        sequences = q.shape[0]
        if cu_seqlens is not None:
            if (not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.device != q.device or cu_seqlens.ndim != 1
                    or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in (torch.int32, torch.int64)
                    or not cu_seqlens.is_contiguous() or q.shape[0] != 1):
                return False, 'requires packed [1, T, H, D] inputs and contiguous device offsets'
            if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
                return False, 'packed gradients use the portable implementation'
            sequences = cu_seqlens.numel() - 1
        if initial_state is not None and (
            initial_state.dtype != torch.float32 or initial_state.shape != (sequences, v.shape[2], 128, 128)
        ):
            return False, 'requires FP32 initial state with shape [B, Hv, 128, 128]'
        return True, None

    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        cp_context=None,
        **kwargs,
    ):
        from fla.ops.gated_delta_rule.backends.ppu.chunk import chunk_gated_delta_rule

        # Dense coefficient and backward kernels use grid Y for batch/head pairs.
        # Split only the independent batch axis, keeping the full sequence and all heads together.
        max_batch = 65535 // v.shape[2]
        if q.shape[0] > max_batch:
            outputs, states = [], []
            for start in range(0, q.shape[0], max_batch):
                rows = slice(start, start + max_batch)
                o, ht = chunk_gated_delta_rule(
                    q=q[rows],
                    k=k[rows],
                    v=v[rows],
                    g=g[rows],
                    beta=beta[rows],
                    scale=scale,
                    initial_state=initial_state[rows] if initial_state is not None else None,
                    output_final_state=output_final_state,
                )
                outputs.append(o)
                if output_final_state:
                    states.append(ht)
            return torch.cat(outputs), torch.cat(states) if output_final_state else None
        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
        )
