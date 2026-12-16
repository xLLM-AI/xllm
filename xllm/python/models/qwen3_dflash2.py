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
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.layers import DFlash2GroupedConv
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader
from xllm.python.models.glm5_dspark import MLADraftConfig
from xllm.python.models.qwen3 import Qwen3DecoderLayer
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)

if TYPE_CHECKING:
    from typing_extensions import Self


@dataclass
class DFlash2Qwen3Config(DFlashQwen3Config):
    num_speculative_tokens: int = 0
    conv_group_size: int = 0
    conv_kernel_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        cfg = super().from_dict(d, parallel_config)
        dflash_config = d.get("dflash_config") or {}

        def pick(field_name: str) -> int:
            for source in (dflash_config.get(field_name), d.get(field_name), d.get(f"dflash2_{field_name}")):
                if source is not None and source > 0:
                    return int(source)
            raise ValueError(f"DFlash2 {field_name} must be positive")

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
        if self.selector_top_k > self.vocab_size:
            raise ValueError("DFlash2 selector_top_k must not exceed vocab_size")


class DFlash2CandidateSelector(nn.Module):
    def __init__(self, cfg: DFlash2Qwen3Config, device: torch.device) -> None:
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.hidden_projection = nn.Linear(
            cfg.hidden_size, cfg.selector_rank, bias=False, dtype=cfg.dtype, device=device
        )
        self.predecessor_codebook = nn.Parameter(
            torch.empty(cfg.vocab_size, cfg.selector_rank, dtype=cfg.dtype, device=device)
        )
        self.successor_codebook = nn.Parameter(torch.empty_like(self.predecessor_codebook))

    def forward(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values, candidate_ids = torch.topk(unary_logits, self.top_k, dim=-1)
        values = values.to(torch.float32)
        hidden = self.hidden_projection(hidden_states)
        successors = F.embedding(candidate_ids, self.successor_codebook)
        anchor = anchor_token_ids.view(-1, 1, 1).expand(-1, 1, self.top_k)
        predecessor_ids = torch.cat((anchor, candidate_ids[:, :-1]), dim=1)
        predecessors = F.embedding(predecessor_ids, self.predecessor_codebook)
        pair_scores = torch.einsum(
            "blpr,blcr->blpc",
            predecessors * hidden.unsqueeze(2),
            successors,
        )
        return candidate_ids, values.unsqueeze(2) + pair_scores


class DFlash2Qwen3DecoderLayer(Qwen3DecoderLayer):
    def __init__(
        self,
        cfg: DFlash2Qwen3Config,
        layer_id: int,
        device: torch.device,
    ) -> None:
        super().__init__(cfg, layer_id, device)
        conv = partial(
            DFlash2GroupedConv,
            cfg.hidden_size,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            cfg.num_speculative_tokens + 1,
            cfg.dtype,
            device,
        )
        self.attention_conv = conv()
        self.mlp_conv = conv()

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        rope_input: torch.Tensor,
        rope_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            if hidden.size(0) % self.attention_conv.num_decode_tokens_per_req:
                raise ValueError("DFlash2 convolution rows must contain complete sequence blocks")
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        hidden = self.attention_conv(hidden, self.self_attn, rope_input, rope_cache)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp_conv(hidden, self.mlp), residual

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
    config_cls: type[DFlashQwen3Config] = DFlash2Qwen3Config
    model_cls: type[DFlashQwen3Model] = DFlash2Qwen3Model

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        if config.get("enable_mla") or (config.get("dflash_config") or {}).get("attention_mode") == "mla":
            self.config_cls = DFlash2MLAConfig
        super().__init__(config, parallel_config, device)

    def dflash2_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.candidate_selector(hidden_states, unary_logits, anchor_token_ids)


@dataclass
class DFlash2MLAConfig(MLADraftConfig, DFlash2Qwen3Config):
    pass
