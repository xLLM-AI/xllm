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
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python.attention.backend import LayerCache
from xllm.python.layers import DFlash2GroupedConv
from xllm.python.layers.rotary_embedding import gather_half_rope_cos_sin
from xllm.python.model_executor.forward_context import LayerSynchronizer
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader
from xllm.python.models.glm5_dspark import Glm5DSparkAttention, Glm5DSparkConfig
from xllm.python.models.qwen3 import Qwen3Attention, Qwen3DecoderLayer
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)


@dataclass
class DFlash2Qwen3Config(DFlashQwen3Config):
    num_speculative_tokens: int = 0
    conv_group_size: int = 0
    conv_kernel_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    mla: Glm5DSparkConfig | None = None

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
        if dflash_config.get("attention_mode") == "mla" or (d.get("enable_mla") and d.get("kv_lora_rank")):
            cfg.mla = Glm5DSparkConfig.from_dict(d, parallel_config)
            cfg.mla.causal = dflash_config.get("causal", True)
            cfg.head_dim = cfg.mla.qk_rope_head_dim
            if min(cfg.mla.q_lora_rank, cfg.mla.kv_lora_rank, cfg.mla.v_head_dim, cfg.head_dim) <= 0:
                raise ValueError("Invalid DFlash2 MLA projection dimensions")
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
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.hidden_projection = nn.Linear(
            hidden_size,
            rank,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank, dtype=dtype, device=device))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank, dtype=dtype, device=device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if unary_logits.size(-1) != self.successor_codebook.size(0):
            raise ValueError("DFlash2 selector vocabulary size mismatch")
        if anchor_token_ids.shape != (hidden_states.size(0),):
            raise ValueError("DFlash2 selector anchor-token shape mismatch")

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
    @staticmethod
    def build_attention(
        cfg: DFlash2Qwen3Config, layer_id: int, device: torch.device
    ) -> Qwen3Attention | Glm5DSparkAttention:
        if cfg.mla is None:
            return Qwen3Attention(cfg, layer_id, device)
        attention = Glm5DSparkAttention(cfg.mla, layer_id, device)
        attention.sliding_window = cfg.sliding_window
        return attention

    def __init__(
        self,
        cfg: DFlash2Qwen3Config,
        layer_id: int,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__(cfg, layer_id, device)
        block_size = cfg.num_speculative_tokens + 1
        self.attention_conv = DFlash2GroupedConv(
            cfg.hidden_size,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            block_size,
            dtype,
            device,
        )
        self.mlp_conv = DFlash2GroupedConv(
            cfg.hidden_size,
            cfg.conv_kernel_size,
            cfg.conv_group_size,
            block_size,
            dtype,
            device,
        )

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
        if isinstance(self.self_attn, Glm5DSparkAttention):
            cos, sin = gather_half_rope_cos_sin(cos_sin_cache, positions)
            hidden = self.self_attn(hidden, cos, sin)
        else:
            hidden = self.self_attn(positions, hidden, cos_sin_cache, cos, sin, mrope_section)
        hidden = self.attention_conv.finish(hidden, attention_coefficients)

        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden, mlp_coefficients = self.mlp_conv.prepare(hidden)
        hidden = self.mlp(hidden)
        hidden = self.mlp_conv.finish(hidden, mlp_coefficients)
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
        dtype = cfg.dtype
        self.candidate_selector = DFlash2CandidateSelector(
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.selector_rank,
            cfg.selector_top_k,
            dtype,
            device,
        )

    def _build_context_kv_buffers(self) -> None:
        if self.cfg.mla is None:
            super()._build_context_kv_buffers()

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[LayerCache],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        if self.cfg.mla is None:
            return super().write_context_kv(target_hidden, positions, cache_slots, kv_caches, layer_synchronizer)
        hidden = self.hidden_norm(self.fc(target_hidden))
        cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.long())
        for layer, cache in zip(self.layers, kv_caches, strict=True):
            latent, rope = layer.self_attn.project_context(hidden, cos, sin)
            reshape_paged_cache(cache_slots, latent, rope, cache.key, cache.value)
            if layer_synchronizer is not None and layer_synchronizer.record_event(layer.layer_id) is False:
                return None
        return hidden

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

    def dflash2_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.candidate_selector(hidden_states, unary_logits, anchor_token_ids)
