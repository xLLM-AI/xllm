# Copyright 2026 The xLLM Authors.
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

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.positional_encoding import partial_rotary_embedding

from xllm.python.layers.attention import GqaAttention
from xllm.python.layers.layernorm import GemmaRMSNorm
from xllm.python.layers.qwen3_5.common import (
    PartialRotaryEmbedding,
    Qwen3_5AttentionConfig,
    RotaryInput,
)

if TYPE_CHECKING:
    from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm


class Qwen3_5Attention(GqaAttention):
    normalization_cls: type[GemmaRMSNorm | NpuGemmaRMSNorm] = GemmaRMSNorm

    def __init__(
        self,
        cfg: Qwen3_5AttentionConfig,
        layer_id: int,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__(cfg, layer_id, device)
        self.q_norm = self.normalization_cls(self.head_dim, cfg.rms_norm_eps, dtype=cfg.dtype, device=device)
        self.k_norm = self.normalization_cls(self.head_dim, cfg.rms_norm_eps, dtype=cfg.dtype, device=device)
        self.rotary = rotary

    def _project_qkv(
        self,
        hidden: torch.Tensor,
        rotary: RotaryInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        qkv = self.qkv_proj(hidden)
        q, k, v = qkv.split(self.qkv_split, dim=-1)
        q = q.unflatten(-1, (self.num_heads, -1))
        gate = None
        if self.attn_output_gate:
            q, gate = q.chunk(2, dim=-1)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        cos, sin = cast("tuple[torch.Tensor, torch.Tensor]", rotary)
        q = partial_rotary_embedding(self.q_norm(q), cos, sin).reshape(-1, self.q_size)
        k = partial_rotary_embedding(self.k_norm(k), cos, sin).reshape(-1, self.kv_size)
        return q, k, v, gate

    def forward(
        self,
        hidden: torch.Tensor,
        rotary: RotaryInput,
    ) -> torch.Tensor:
        q, k, v, gate = self._project_qkv(hidden, rotary)
        output = self.attn(q, k, v)
        if gate is not None:
            output = output * (gate.sigmoid_() if gate.ndim == 2 else gate.reshape_as(output).sigmoid())
        return self.o_proj(output)
