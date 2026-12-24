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

"""Backend-neutral Qwen3.5 contracts and value objects."""

from __future__ import annotations

from typing import Protocol

import torch

from xllm.python.layers.attention import GqaConfig
from xllm.python.layers.moe_parallel import RoutedMoEConfig
from xllm.python.layers.rotary_embedding import RotaryEmbedding

RotaryInput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


class Qwen3_5AttentionConfig(GqaConfig, Protocol):
    max_position_embeddings: int
    rope_theta: float
    partial_rotary_factor: float
    rope_scaling_mrope_section: list[int]
    rope_scaling_mrope_interleaved: bool
    attn_output_gate: bool


class Qwen3_5GatedDeltaNetConfig(Protocol):
    dtype: torch.dtype
    hidden_size: int
    rms_norm_eps: float
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    tp_size: int


class Qwen3_5MoEConfig(RoutedMoEConfig, Protocol):
    shared_expert_intermediate_size: int
    tp_size: int
    tp_rank: int
    moe_tp_rank: int
    enable_mega_moe: bool
    mega_moe_context: torch.Tensor | None
    mega_moe_ccl_buffer_size: int
    mega_moe_num_max_tokens_per_rank: int


class Qwen3_5DecoderConfig(
    Qwen3_5AttentionConfig,
    Qwen3_5GatedDeltaNetConfig,
    Qwen3_5MoEConfig,
    Protocol,
):
    intermediate_size: int
    layer_types: list[str]

    def is_moe_layer(self, layer_id: int) -> bool: ...


class PartialRotaryEmbedding(RotaryEmbedding):
    mrope_gather_pattern: torch.Tensor | None

    def __init__(self, cfg: Qwen3_5AttentionConfig, device: torch.device) -> None:
        rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        if rotary_dim <= 0 or rotary_dim % 2:
            raise ValueError("partial rotary dimension must be positive and even")
        sections = tuple(cfg.rope_scaling_mrope_section)
        if sections and (len(sections) != 3 or min(sections) < 0 or sum(sections) != rotary_dim // 2):
            raise ValueError("mrope_section must partition the half rotary dimension into three axes")
        super().__init__(rotary_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.dtype, device)
        self.mrope_section = sections
        self.mrope_interleaved = cfg.rope_scaling_mrope_interleaved
        self.register_buffer("mrope_gather_pattern", None, persistent=False)

    def forward(self, positions: torch.Tensor) -> RotaryInput:
        if positions.ndim != 1 and (positions.ndim != 2 or positions.size(0) != 3 or not self.mrope_section):
            raise ValueError("rotary positions must be [N] or [3, N] with mrope_section")
        if self.mrope_gather_pattern is None:
            return self.coefficients(self.cos_sin_cache[positions.long()])
        num_tokens = positions.size(-1)
        if positions.ndim == 1:
            rows = self.cos_sin_cache.index_select(0, positions)
            return torch.cat((rows, rows, rows), dim=-1)
        indices = positions.transpose(0, 1).reshape(-1)
        return self.cos_sin_cache.index_select(0, indices).view(num_tokens, 3 * self.head_dim)

    def coefficients(self, cos_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if cos_sin.ndim == 2:
            cos, sin = cos_sin.chunk(2, dim=-1)
            return cos, sin
        values = cos_sin.view(3, cos_sin.size(1), 2, self.head_dim // 2).transpose(1, 2)
        temporal, height, width = self.mrope_section
        if self.mrope_interleaved:
            merged = values[0].clone(memory_format=torch.contiguous_format)
            merged[..., 1 : height * 3 : 3] = values[1, ..., 1 : height * 3 : 3]
            merged[..., 2 : width * 3 : 3] = values[2, ..., 2 : width * 3 : 3]
        else:
            boundary = temporal + height
            merged = torch.cat(
                (values[0, ..., :temporal], values[1, ..., temporal:boundary], values[2, ..., boundary:]), dim=-1
            )
        return merged[0], merged[1]
