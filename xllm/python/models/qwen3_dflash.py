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

"""Qwen3-style DFlash draft model for the Python NPU executor."""

from __future__ import annotations

from collections.abc import Sequence, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python.layers import ColumnParallelLinear, HiddenParallelEmbedding, RMSNorm
from xllm.python.layers.rotary_embedding import (
    apply_rotary_half,
    gather_half_rope_cos_sin,
)
from xllm.python.model_executor.forward_context import LayerSynchronizer
from xllm.python.model_loader import (
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    load_causal_lm_weights,
    shard_tensor,
)
from xllm.python.models.base import PyModelBase
from xllm.python.models.qwen3 import Qwen3Config, Qwen3DecoderLayer, Qwen3Model

if TYPE_CHECKING:
    from typing_extensions import Self

    from xllm.python.attention.backend import LayerCache
    from xllm.python.models.glm5_dspark import Glm5DSparkAttention
    from xllm.python.models.minimax_m3_dspark import MiniMaxM3DSparkModel


@dataclass
class DFlashQwen3Config(Qwen3Config):
    supports_reduced_draft_vocab: ClassVar[bool] = False

    draft_vocab_size: int = 0
    causal: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        normalized_config = dict(d)
        nested = d.get("dflash_config") or {}
        normalized_config["causal"] = nested.get("causal", d.get("causal") or cls.causal)
        rope_parameters = d.get("rope_parameters") or {}
        if normalized_config.get("rope_theta") is None:
            normalized_config["rope_theta"] = rope_parameters.get("rope_theta")
        if d.get("rope_scaling_rope_type"):
            normalized_config["rope_scaling"] = {
                "rope_type": d["rope_scaling_rope_type"],
                "factor": d["rope_scaling_factor"],
                "original_max_position_embeddings": d["rope_scaling_original_max_position_embeddings"],
                "beta_fast": d["rope_scaling_beta_fast"],
                "beta_slow": d["rope_scaling_beta_slow"],
                "attention_factor": d["rope_scaling_attn_factor"],
            }
        cfg = super().from_dict(normalized_config, parallel_config)
        cfg.draft_vocab_size = int(d.get("draft_vocab_size", cfg.vocab_size))
        world_size = cfg.tp_size * cfg.dp_size
        if int(parallel_config.get("world_size", world_size)) != world_size:
            raise ValueError("world_size must equal tp_size * dp_size")
        return cfg

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.n_layers <= 0:
            raise ValueError("invalid Qwen3-style block-diffusion dimensions")
        if self.vocab_size % self.tp_size:
            raise ValueError("vocab_size must be divisible by tp_size")
        if self.draft_vocab_size != self.vocab_size:
            if not self.supports_reduced_draft_vocab:
                raise ValueError("reduced-vocabulary block-diffusion drafts are not supported")
            if self.draft_vocab_size <= 0 or self.draft_vocab_size % self.tp_size:
                raise ValueError("reduced draft_vocab_size must be positive and divisible by tp_size")
        if self.layers_to_capture:
            raise ValueError("DFlash draft model does not support layers_to_capture")
        gqa_head_split(self.n_heads, self.n_kv_heads, self.tp_size)


def validate_draft_kv_caches(layers: Sized, caches: list[LayerCache]) -> None:
    if len(caches) != len(layers):
        raise ValueError("draft KV cache layer count mismatch")
    for layer_id, cache in enumerate(caches):
        if cache.key is None or cache.value is None:
            raise RuntimeError(f"draft KV cache is missing for layer {layer_id}")


def load_draft_lm_head(
    model: DFlashQwen3Model | MiniMaxM3DSparkModel, weights: ScopedWeightLoader
) -> ColumnParallelLinear | None:
    if not weights.has("lm_head.weight"):
        return None

    cfg = model.cfg
    head = ColumnParallelLinear(
        cfg.hidden_size,
        cfg.draft_vocab_size // cfg.tp_size,
        cfg.tp_size,
        gather_output=True,
        dtype=cfg.dtype,
        device=model.norm.weight.device,
    )
    weights.load_tensor(head.weight, "lm_head.weight", dim=0, rank=cfg.tp_rank, world_size=cfg.tp_size)
    return head


class DFlashContextProjection(ColumnParallelLinear):
    def __init__(self, cfg: DFlashQwen3Config, device: torch.device) -> None:
        super().__init__(
            0, cfg.hidden_size // cfg.tp_size, cfg.tp_size, gather_output=True, dtype=cfg.dtype, device=device
        )
        self.tp_rank = cfg.tp_rank

    def load_weight(self, weight: torch.Tensor) -> None:
        if weight.ndim != 2 or weight.size(0) != self.weight.size(0) * self.tp_size or not weight.size(1):
            raise ValueError("Invalid draft context projection shape")
        shard = shard_tensor(weight, 0, self.tp_rank, self.tp_size, name="fc.weight", contiguous=False)
        self.weight = nn.Parameter(shard.to(self.weight).contiguous())


class DFlashQwen3Model(Qwen3Model):
    @property
    def context_projection_weight(self) -> torch.Tensor:
        return self.fc.weight

    def __init__(
        self,
        cfg: DFlashQwen3Config,
        device: torch.device,
        *,
        decoder_layer_type: type[Qwen3DecoderLayer] = Qwen3DecoderLayer,
    ) -> None:
        super().__init__(
            cfg,
            device,
            create_embedding=False,
            decoder_layer_type=decoder_layer_type,
        )
        self.cfg = cfg
        self.fc = DFlashContextProjection(cfg, device)
        self.hidden_norm = RMSNorm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            dtype=cfg.dtype,
            device=device,
        )
        self.register_buffer("_fused_kv_weight", None, persistent=False)
        self.register_buffer("_fused_kv_bias", None, persistent=False)
        self.register_buffer("_k_norm_weights", None, persistent=False)

    def _build_context_kv_buffers(self) -> None:
        kv_weights: list[torch.Tensor] = []
        kv_biases: list[torch.Tensor] = []
        k_norm_weights: list[torch.Tensor] = []
        has_bias = self.layers[0].self_attn.qkv_proj.bias is not None
        for layer in self.layers:
            attention = layer.self_attn
            kv_weights.append(attention.qkv_proj.weight[attention.q_size :])
            if has_bias:
                kv_biases.append(attention.qkv_proj.bias[attention.q_size :])
            k_norm_weights.append(attention.k_norm.weight)
        self._fused_kv_weight = torch.cat(kv_weights, dim=0).detach()
        self._fused_kv_bias = torch.cat(kv_biases, dim=0).detach() if has_bias else None
        self._k_norm_weights = torch.stack(k_norm_weights, dim=0).detach().float().view(self.cfg.n_layers, 1, 1, -1)

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[LayerCache],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        validate_draft_kv_caches(self.layers, kv_caches)
        if not self._uses_mla and self._fused_kv_weight is None:
            raise RuntimeError("draft context KV buffers are not initialized")

        projected_hidden = self.hidden_norm(self.fc(target_hidden))
        if self._uses_mla:
            cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.to(torch.long))
            for layer_id, cache in enumerate(kv_caches):
                attention = cast("Glm5DSparkAttention", self.layers[layer_id].self_attn)
                latent, rope = attention.project_context(projected_hidden, cos, sin)
                reshape_paged_cache(cache_slots, latent, rope, cache.key, cache.value)
                if layer_synchronizer is not None and layer_synchronizer.record_event(attention.layer_id) is False:
                    return None
            return projected_hidden

        all_kv = F.linear(
            projected_hidden,
            self._fused_kv_weight,
            self._fused_kv_bias,
        )
        all_kv = all_kv.unflatten(-1, (self.cfg.n_layers, 2, -1, self.cfg.head_dim)).permute(2, 1, 0, 3, 4)
        keys_fp32 = all_kv[0].float()
        variance = keys_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = keys_fp32 * torch.rsqrt(variance + self.cfg.rms_norm_eps)
        keys = (normalized * self._k_norm_weights).to(all_kv.dtype)
        del keys_fp32, variance, normalized

        cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.to(torch.long))
        all_keys = apply_rotary_half(keys, cos, sin)
        del keys, cos, sin
        all_values = all_kv[1].contiguous()

        for layer_id, cache in enumerate(kv_caches):
            reshape_paged_cache(cache_slots, all_keys[layer_id], all_values[layer_id], cache.key, cache.value)
            if layer_synchronizer is not None and layer_synchronizer.record_event(layer_id) is False:
                return None
        return projected_hidden

    def _load_backbone(self, weights: ScopedWeightLoader) -> ScopedWeightLoader:
        cfg = self.cfg
        backbone = load_causal_lm_weights(
            self, None, weights, cfg.load_context, tie_word_embeddings=False, load_embedding=False
        )
        if weights.has("embed_tokens.weight"):
            reference = self.norm.weight
            embedding = HiddenParallelEmbedding(
                cfg.vocab_size,
                cfg.hidden_size // cfg.tp_size,
                cfg.tp_size,
                dtype=reference.dtype,
                device=reference.device,
            )
            weights.load_tensor(
                embedding.weight, "embed_tokens.weight", dim=1, rank=cfg.tp_rank, world_size=cfg.tp_size
            )
            self.embed_tokens = embedding
        return backbone

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        self._load_backbone(weights)
        self.fc.load_weight(weights.get_tensor("fc.weight"))
        weights.load_tensor(self.hidden_norm.weight, "hidden_norm.weight")
        if not self._uses_mla:
            self._build_context_kv_buffers()


class DFlashQwen3ForCausalLM(PyModelBase):
    model: DFlashQwen3Model
    config_cls: type[DFlashQwen3Config] = DFlashQwen3Config
    model_cls: type[DFlashQwen3Model] = DFlashQwen3Model

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.cfg = self.config_cls.from_dict(config, parallel_config)
        self.cfg.validate()
        self.model = self.model_cls(self.cfg, device)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.lm_head = None

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = ScopedWeightLoader(state_dicts, src_prefixes=("", "model."))
        self.model.load_weights(weights)
        head = load_draft_lm_head(self.model, weights)
        if head is not None:
            self.lm_head = head
