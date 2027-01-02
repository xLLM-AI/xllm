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

"""Dense MLA DSpark draft with compressed latent/RoPE KV caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from xllm.python.layers import RMSNorm, RowParallelLinear
from xllm.python.layers.attention import MLAAttention
from xllm.python.layers.rotary_embedding import (
    apply_rotary_half,
    gather_half_rope_cos_sin,
)
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    record_layer_event,
)
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    mla_head_split,
)
from xllm.python.models.qwen3 import Qwen3DecoderLayer
from xllm.python.models.qwen3_dflash import DFlashQwen3Config, DFlashQwen3Model
from xllm.python.models.qwen3_dspark import Qwen3DSparkConfig, Qwen3DSparkForCausalLM

if TYPE_CHECKING:
    from typing_extensions import Self


@dataclass
class MLADraftConfig(DFlashQwen3Config):
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rope_interleave: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        if int(parallel_config.get("kv_split_size", 1)) > 1 or int(parallel_config.get("cp_size", 1)) > 1:
            raise NotImplementedError(
                "Dense MLA drafting requires unsharded KV caches; use kv_split_size=1 and cp_size=1"
            )
        values: dict[str, Any] = dict(d.get("transformer_layer_config") or {})
        values.update({key: value for key, value in d.items() if value is not None})
        qk_nope_head_dim = int(values.get("qk_nope_head_dim", cls.qk_nope_head_dim))
        qk_rope_head_dim = int(values.get("qk_rope_head_dim", cls.qk_rope_head_dim))
        values["head_dim"] = qk_nope_head_dim + qk_rope_head_dim
        values["n_kv_heads"] = 1
        cfg = super().from_dict(values, parallel_config)
        cfg.q_lora_rank = int(values.get("q_lora_rank", cls.q_lora_rank))
        cfg.kv_lora_rank = int(values.get("kv_lora_rank", cls.kv_lora_rank))
        cfg.qk_nope_head_dim = qk_nope_head_dim
        cfg.qk_rope_head_dim = qk_rope_head_dim
        cfg.v_head_dim = int(values.get("v_head_dim", cls.v_head_dim))
        cfg.rope_interleave = bool(values.get("rope_interleave", cls.rope_interleave))
        return cfg

    def build_attention(self, layer_id: int, device: torch.device) -> Glm5DSparkAttention:
        return Glm5DSparkAttention(self, layer_id, device)

    @property
    def rotary_dim(self) -> int:
        return self.qk_rope_head_dim

    def validate(self) -> None:
        super().validate()
        if min(self.q_lora_rank, self.kv_lora_rank, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim) <= 0:
            raise ValueError("MLA projection dimensions must be positive")
        if self.qk_rope_head_dim % 2:
            raise ValueError("MLA RoPE dimension must be even")
        if self.attention_bias:
            raise ValueError("MLA does not support attention bias")


@dataclass
class Glm5DSparkConfig(MLADraftConfig, Qwen3DSparkConfig):
    tie_word_embeddings: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        cfg = super().from_dict(d, parallel_config)
        cfg.sliding_window = 0
        cfg.rope_scaling = {}
        return cfg


def _apply_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
    if not interleaved:
        return apply_rotary_half(value, cos, sin)
    pairs = value.reshape(*value.shape[:-1], -1, 2)
    first, second = pairs.unbind(-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-1).flatten(-2)


class Glm5DSparkAttention(MLAAttention):
    def __init__(self, cfg: MLADraftConfig, layer_id: int, device: torch.device) -> None:
        dtype = cfg.dtype
        heads, _ = mla_head_split(cfg.n_heads, cfg.tp_size)
        super().__init__(cfg, heads, layer_id)
        self.cfg = cfg
        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False, dtype=dtype, device=device)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, heads * cfg.head_dim, bias=False, dtype=dtype, device=device)
        self.kv_a_proj_with_mqa = nn.Linear(
            cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False, dtype=dtype, device=device
        )
        self.kv_a_layernorm = RMSNorm(cfg.kv_lora_rank, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.kv_b_proj = nn.Linear(
            cfg.kv_lora_rank, heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), bias=False, dtype=dtype, device=device
        )
        self.o_proj = RowParallelLinear(
            heads * cfg.v_head_dim, cfg.hidden_size, cfg.tp_size, dtype=dtype, device=device
        )

    def project_context(
        self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent, rope = self.kv_a_proj_with_mqa(hidden).split((self.cfg.kv_lora_rank, self.cfg.qk_rope_head_dim), dim=-1)
        return self.kv_a_layernorm(latent).unsqueeze(1), _apply_rope(
            rope.unsqueeze(1), cos, sin, interleaved=self.cfg.rope_interleave
        )

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        query = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden)))
        query = query.view(hidden.shape[0], self.num_heads, self.cfg.head_dim)
        q_nope, q_rope = query.split((self.cfg.qk_nope_head_dim, self.cfg.qk_rope_head_dim), dim=-1)
        kv_weight = self.kv_b_proj.weight.view(self.num_heads, -1, self.cfg.kv_lora_rank)
        key_weight, value_weight = torch.split(kv_weight, [self.cfg.qk_nope_head_dim, self.cfg.v_head_dim], dim=1)
        q_latent = torch.einsum("thd,hdr->thr", q_nope, key_weight)
        q_pe = _apply_rope(q_rope, cos, sin, interleaved=self.cfg.rope_interleave)
        latent, key_pe = self.project_context(hidden, cos, sin)
        output = get_forward_context().attention_backend.execute_mla(q_latent.contiguous(), q_pe, latent, key_pe, self)
        values = torch.einsum("thr,hvr->thv", output, value_weight)
        return self.o_proj(values.reshape(hidden.shape[0], -1))

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        for name in ("q_a_proj", "q_a_layernorm", "kv_a_proj_with_mqa", "kv_a_layernorm"):
            weights.load_tensor(getattr(self, name).weight, f"{name}.weight")
        for name in ("q_b_proj", "kv_b_proj"):
            weights.load_tensor(
                getattr(self, name).weight, f"{name}.weight", dim=0, rank=context.tp_rank, world_size=context.tp_size
            )
        weights.load_tensor(
            self.o_proj.weight, "o_proj.weight", dim=1, rank=context.tp_rank, world_size=context.tp_size
        )
        self.o_proj.process_weights_after_loading()


class Glm5DSparkDecoderLayer(Qwen3DecoderLayer):
    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), cos, sin)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Glm5DSparkModel(DFlashQwen3Model):
    def __init__(self, cfg: Glm5DSparkConfig, device: torch.device) -> None:
        super().__init__(cfg, device, decoder_layer_type=Glm5DSparkDecoderLayer)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_input_ids(input_ids)
        rotation = self.embedding_rotation
        if rotation is not None:
            hidden = (hidden.to(rotation.dtype) @ rotation.T).to(hidden.dtype)
        cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.to(torch.long))
        for layer_id, layer in enumerate(self.layers):
            hidden = layer(hidden, cos, sin)
            record_layer_event(layer_id)
        return self.norm(hidden)

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        backbone = self._load_backbone(weights)
        self.fc.load_weight(backbone.get_tensor("context_proj.weight"))
        backbone.load_tensor(self.hidden_norm.weight, "context_norm.weight")


class Glm5DSparkForCausalLM(Qwen3DSparkForCausalLM):
    config_cls = Glm5DSparkConfig
    model_cls = Glm5DSparkModel
