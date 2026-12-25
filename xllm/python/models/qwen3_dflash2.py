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

"""Qwen3-style DFlash2 draft model for Python NPU execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader
from xllm.python.models.qwen3 import Qwen3DecoderLayer
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)


@dataclass
class DFlash2Qwen3Config(DFlashQwen3Config):
    supports_reduced_draft_vocab: ClassVar[bool] = True
    num_speculative_tokens: int = 0
    conv_group_size: int = 0
    conv_kernel_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> DFlash2Qwen3Config:
        cfg = super().from_dict(d, parallel_config)
        nested = d.get("dflash_config")
        dflash_config = nested if isinstance(nested, dict) else {}

        def pick(field_name: str) -> int:
            for source in (dflash_config.get(field_name), d.get(field_name), d.get(f"dflash2_{field_name}")):
                if source is not None and source > 0:
                    return int(source)
            message = f"DFlash2 {field_name} must be positive"
            raise ValueError(message)

        cfg.num_speculative_tokens = int(d["num_speculative_tokens"])
        cfg.conv_group_size = pick("conv_group_size")
        cfg.conv_kernel_size = pick("conv_kernel_size")
        cfg.selector_rank = pick("selector_rank")
        cfg.selector_top_k = pick("selector_top_k")
        return cfg

    def validate(self) -> None:
        super().validate()
        if self.hidden_size % self.conv_group_size:
            raise ValueError("DFlash2 conv_group_size must divide hidden_size")
        if self.selector_top_k > self.draft_vocab_size:
            raise ValueError("DFlash2 selector_top_k must not exceed draft_vocab_size")


class DFlash2CandidateSelector(nn.Module):
    def __init__(self, cfg: DFlash2Qwen3Config, device: torch.device) -> None:
        super().__init__()
        self.hidden_projection = nn.Linear(
            cfg.hidden_size, cfg.selector_rank, bias=False, dtype=cfg.dtype, device=device
        )
        shape = (cfg.vocab_size, cfg.selector_rank)
        self.predecessor_codebook = nn.Parameter(torch.empty(shape, dtype=cfg.dtype, device=device))
        self.successor_codebook = nn.Parameter(torch.empty(shape, dtype=cfg.dtype, device=device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        candidate_ids: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        successors = F.embedding(candidate_ids, self.successor_codebook)
        anchor = anchor_token_ids.view(-1, 1, 1).expand(-1, 1, candidate_ids.size(-1))
        predecessor_ids = torch.cat((anchor, candidate_ids[:, :-1]), dim=1)
        predecessors = F.embedding(predecessor_ids, self.predecessor_codebook)
        return torch.einsum(
            "blpr,blcr->blpc",
            predecessors * hidden.unsqueeze(2),
            successors,
        )


class DFlash2GroupedConv(nn.Module):
    def __init__(self, cfg: DFlash2Qwen3Config, device: torch.device) -> None:
        super().__init__()
        self.block_size = cfg.num_speculative_tokens + 1
        self.taps = cfg.conv_kernel_size
        self.group_size = cfg.conv_group_size
        self.num_groups = cfg.hidden_size // self.group_size
        self.base_kernel = nn.Parameter(torch.empty(2, self.taps, cfg.hidden_size, dtype=cfg.dtype, device=device))
        self.kernel_projection = nn.Linear(
            cfg.hidden_size, 2 * self.taps * self.num_groups, bias=False, dtype=cfg.dtype, device=device
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden).view(hidden.size(0), 2, self.taps, self.num_groups)
        return self.convolve(hidden, coefficients[:, 0], 0), coefficients[:, 1]

    def convolve(self, hidden: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        blocks = hidden.view(-1, self.block_size, self.num_groups, self.group_size)
        weights = self.base_kernel[side].view(self.taps, self.num_groups, self.group_size) + delta.unsqueeze(-1)
        weights = weights.view(-1, self.block_size, self.taps, self.num_groups, self.group_size)
        output = weights[:, :, 0] * blocks
        for tap in range(1, min(self.taps, self.block_size)):
            output[:, tap:].add_(weights[:, tap:, tap] * blocks[:, :-tap])
        return output.view_as(hidden)


class DFlash2Qwen3DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, cfg: DFlash2Qwen3Config, layer_id: int, device: torch.device) -> None:
        super().__init__(cfg, layer_id, device)
        self.attention_conv = DFlash2GroupedConv(cfg, device)
        self.mlp_conv = DFlash2GroupedConv(cfg, device)

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mrope_section: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        hidden, attention_coefficients = self.attention_conv.prepare(hidden)
        hidden = self.self_attn(positions, hidden, cos_sin_cache, cos, sin, mrope_section)
        hidden = self.attention_conv.convolve(hidden, attention_coefficients, 1)

        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden, mlp_coefficients = self.mlp_conv.prepare(hidden)
        hidden = self.mlp(hidden)
        hidden = self.mlp_conv.convolve(hidden, mlp_coefficients, 1)
        return hidden, residual

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        super().load_weights(weights, context)
        for name in ("attention_conv", "mlp_conv"):
            module = getattr(self, name)
            weights.load_tensor(module.base_kernel, f"{name}.base_kernel")
            weights.load_tensor(module.kernel_projection.weight, f"{name}.kernel_projection.weight")


class DFlash2Qwen3Model(DFlashQwen3Model):
    def __init__(self, cfg: DFlash2Qwen3Config, device: torch.device) -> None:
        super().__init__(cfg, device, decoder_layer_type=DFlash2Qwen3DecoderLayer)
        self.candidate_selector = DFlash2CandidateSelector(cfg, device)

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        super().load_weights(weights)
        for name in (
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ):
            weights.load_tensor(self.get_parameter(name), name)


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model: DFlash2Qwen3Model
    config_cls = DFlash2Qwen3Config
    model_cls = DFlash2Qwen3Model
