# Copyright 2025-2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Attention layer that delegates runtime execution to the current backend."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn

from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.model_executor.forward_context import get_forward_context
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    gqa_head_split,
    load_gqa_fused_attention,
)


class GqaConfig(Protocol):
    dtype: torch.dtype
    hidden_size: int
    rms_norm_eps: float
    attention_bias: bool
    n_heads: int
    n_kv_heads: int
    head_dim: int
    tp_size: int


class Attention(nn.Module):
    """Thin attention layer that dispatches to the current backend."""

    # Specialized graph backends must opt in explicitly; a tensor shape
    # shared by unrelated models is not a model capability.
    supports_cp_nope_prefill: bool = False
    uses_kpool: bool = False

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int,
        layer_id: int,
        causal: bool = True,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5 if scale is None else scale
        self.sliding_window = sliding_window
        self.layer_id = layer_id
        self.causal = causal

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        backend = get_forward_context().attention_backend
        return backend.execute(q, k, v, self)


class GqaAttention(nn.Module):
    row_parallel_cls: type[RowParallelLinear] = RowParallelLinear
    qkv_bias_only = False

    def __init__(self, cfg: GqaConfig, layer_id: int, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads, self.num_kv_heads = gqa_head_split(cfg.n_heads, cfg.n_kv_heads, cfg.tp_size)
        self.head_dim = cfg.head_dim
        self.attn = Attention(
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            getattr(cfg, "sliding_window", 0),
            layer_id,
            getattr(cfg, "causal", True),
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.attn_output_gate = getattr(cfg, "attn_output_gate", False)
        self.qkv_split = ((2 if self.attn_output_gate else 1) * self.q_size, self.kv_size, self.kv_size)
        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size, sum(self.qkv_split), cfg.tp_size, bias=cfg.attention_bias, dtype=cfg.dtype, device=device
        )
        self.o_proj = self.row_parallel_cls(
            self.q_size,
            cfg.hidden_size,
            cfg.tp_size,
            bias=cfg.attention_bias and not self.qkv_bias_only,
            dtype=cfg.dtype,
            device=device,
        )

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        load_gqa_fused_attention(self, weights, context)
        self._finish_loading()

    def _finish_loading(self) -> None:
        self.o_proj.process_weights_after_loading()
