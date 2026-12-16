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

from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn as nn

from xllm.python.model_executor.forward_context import get_forward_context

if TYPE_CHECKING:
    from xllm.python.layers.kda import KdaForgetGate


class AttentionLayer(nn.Module):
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


class Attention(AttentionLayer):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        backend = get_forward_context().attention_backend
        return backend.execute(q, k, v, self)


class KdaAttention(AttentionLayer):
    forget_gate: KdaForgetGate
    activation: str
    conv_weight_t: torch.Tensor | None

    def __init__(self, num_heads: int, head_dim: int, layer_id: int) -> None:
        super().__init__(num_heads, num_heads, head_dim, 0, layer_id)
        self.qkv_dim = num_heads * head_dim
        self.register_buffer("conv_weight_t", None, persistent=False)


class _MLAConfig(Protocol):
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    sliding_window: int
    causal: bool


class MLAAttention(AttentionLayer):
    def __init__(self, cfg: _MLAConfig, num_heads: int, layer_id: int) -> None:
        super().__init__(
            num_heads,
            1,
            cfg.kv_lora_rank + cfg.qk_rope_head_dim,
            cfg.sliding_window,
            layer_id,
            causal=cfg.causal,
            scale=(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5,
        )
