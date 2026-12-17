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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, Qwen3Config
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python import distributed
from xllm.python.layers import ColumnParallelLinear, HiddenParallelEmbedding, RMSNorm
from xllm.python.model_config import ModelRuntime, gqa_kwargs, model_args
from xllm.python.model_executor.forward_context import LayerSynchronizer
from xllm.python.model_loader import (
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    load_causal_lm_weights,
    shard_tensor,
)
from xllm.python.models.base import PyModelBase
from xllm.python.models.qwen3 import Qwen3DecoderLayer, Qwen3Model

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache


def draft_kwargs(cls: type[PretrainedConfig], config: dict[str, Any], **defaults: Any) -> dict[str, Any]:
    values = gqa_kwargs(cls, config, causal=False, **defaults)
    values["draft_vocab_size"] = config.get("draft_vocab_size", values.get("vocab_size", cls.vocab_size))
    if config.get("rope_scaling_rope_type"):
        values["rope_parameters"].update(
            rope_type=config["rope_scaling_rope_type"],
            factor=config["rope_scaling_factor"],
            original_max_position_embeddings=config["rope_scaling_original_max_position_embeddings"],
            beta_fast=config["rope_scaling_beta_fast"],
            beta_slow=config["rope_scaling_beta_slow"],
            attention_factor=config["rope_scaling_attn_factor"],
        )
    return values


def dflash_config(config: dict[str, Any]) -> PretrainedConfig:
    return Qwen3Config(**draft_kwargs(Qwen3Config, config))


def validate_draft_config(cfg: PretrainedConfig, runtime: ModelRuntime, *, allow_reduced_vocab: bool = False) -> None:
    parallel = runtime.parallel
    if cfg.hidden_size <= 0 or cfg.num_hidden_layers <= 0 or cfg.num_attention_heads <= 0:
        raise ValueError("invalid Qwen3-style block-diffusion dimensions")
    if min(parallel.tp_size, parallel.dp_size) <= 0:
        raise ValueError("parallel sizes must be positive")
    if parallel.tp_size * parallel.dp_size != parallel.world_size:
        raise ValueError("world_size must equal tp_size * dp_size")
    if not 0 <= parallel.dp_rank < parallel.dp_size:
        raise ValueError("dp_rank must be in [0, dp_size)")
    if not 0 <= parallel.tp_rank < parallel.tp_size:
        raise ValueError("tp_rank must be in [0, tp_size)")
    if cfg.hidden_size % parallel.tp_size:
        raise ValueError("hidden_size must be divisible by tp_size")
    if cfg.vocab_size % parallel.tp_size:
        raise ValueError("vocab_size must be divisible by tp_size")
    if cfg.draft_vocab_size != cfg.vocab_size:
        if not allow_reduced_vocab:
            raise ValueError("reduced-vocabulary block-diffusion drafts are not supported")
        if cfg.draft_vocab_size <= 0 or cfg.draft_vocab_size % parallel.tp_size:
            raise ValueError("reduced draft_vocab_size must be positive and divisible by tp_size")
    if runtime.layers_to_capture:
        raise ValueError("DFlash draft model does not support layers_to_capture")
    gqa_head_split(cfg.num_attention_heads, cfg.num_key_value_heads, parallel.tp_size)


def load_draft_lm_head(
    weights: ScopedWeightLoader,
    cfg: PretrainedConfig,
    runtime: ModelRuntime,
    final_norm_weight: torch.Tensor,
) -> ColumnParallelLinear | None:
    if not weights.has("lm_head.weight"):
        return None

    parallel = runtime.parallel
    head = ColumnParallelLinear(
        final_norm_weight.numel(),
        cfg.draft_vocab_size // parallel.tp_size,
        parallel.tp_size,
        gather_output=True,
        dtype=final_norm_weight.dtype,
        device=final_norm_weight.device,
    )
    weights.load_tensor(head.weight, "lm_head.weight", dim=0, rank=parallel.tp_rank, world_size=parallel.tp_size)
    return head


class DFlashContextProjection(nn.Module):
    """Column-parallel projection with checkpoint-defined input width."""

    def __init__(
        self,
        out_features: int,
        tp_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.out_features = out_features
        self.tp_size = tp_size
        self.weight = nn.Parameter(torch.empty(out_features // tp_size, 0, dtype=dtype, device=device))

    def load_weight(self, weight: torch.Tensor, tp_rank: int) -> None:
        if weight.dim() != 2 or weight.size(0) != self.out_features:
            raise ValueError("DFlash fc.weight has an invalid shape")
        weight = shard_tensor(weight, 0, tp_rank, self.tp_size, name="fc.weight", contiguous=False)
        self.weight = nn.Parameter(weight.to(dtype=self.weight.dtype, device=self.weight.device).contiguous())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.weight.size(1) == 0:
            raise RuntimeError("block-diffusion context projection weight is not loaded")
        if hidden.size(-1) != self.weight.size(1):
            raise ValueError("target auxiliary hidden size does not match the draft fc.weight")
        output = F.linear(hidden, self.weight)
        if self.tp_size > 1:
            output = distributed.all_gather(
                output,
                dim=-1,
                world_size=self.tp_size,
            )
        return output


class DFlashQwen3Model(Qwen3Model):
    @property
    def context_projection_weight(self) -> torch.Tensor:
        return self.fc.weight

    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        device: torch.device,
        *,
        decoder_layer_type: type[Qwen3DecoderLayer] = Qwen3DecoderLayer,
    ) -> None:
        super().__init__(
            cfg,
            runtime,
            device,
            create_embedding=False,
            decoder_layer_type=decoder_layer_type,
        )
        self.runtime = runtime
        self.cfg = cfg
        self.fc = DFlashContextProjection(
            cfg.hidden_size,
            runtime.parallel.tp_size,
            cfg.dtype,
            device,
        )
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
        self._fused_kv_weight = torch.cat(kv_weights, dim=0).detach().contiguous()
        self._fused_kv_bias = torch.cat(kv_biases, dim=0).detach().contiguous() if has_bias else None
        self._k_norm_weights = (
            torch.stack(k_norm_weights, dim=0).detach().float().view(self.cfg.num_hidden_layers, 1, 1, -1)
        )

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[LayerCache],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        if len(kv_caches) != self.cfg.num_hidden_layers:
            raise ValueError("draft KV cache layer count mismatch")
        if self._fused_kv_weight is None or self._k_norm_weights is None:
            raise RuntimeError("draft context KV buffers are not initialized")

        projected_hidden = self.hidden_norm(self.fc(target_hidden))
        all_kv = F.linear(
            projected_hidden,
            self._fused_kv_weight,
            self._fused_kv_bias,
        )
        num_context = projected_hidden.size(0)
        num_kv_heads = self.layers[0].self_attn.num_kv_heads
        all_kv = all_kv.view(
            num_context,
            self.cfg.num_hidden_layers,
            2,
            num_kv_heads,
            self.cfg.head_dim,
        ).permute(2, 1, 0, 3, 4)
        keys_fp32 = all_kv[0].float()
        variance = keys_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = keys_fp32 * torch.rsqrt(variance + self.cfg.rms_norm_eps)
        keys = (normalized * self._k_norm_weights).to(all_kv.dtype)
        del keys_fp32, variance, normalized

        flat_keys = keys.reshape(self.cfg.num_hidden_layers * num_context, num_kv_heads, self.cfg.head_dim)
        repeated_positions = positions.to(torch.long).repeat(self.cfg.num_hidden_layers)
        cos_sin = self.rotary.cos_sin_cache.index_select(0, repeated_positions)
        cos_half, sin_half = cos_sin.chunk(2, dim=-1)
        cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
        sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
        first, second = flat_keys.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        all_keys = (flat_keys * cos + rotated * sin).view_as(keys)
        del keys, flat_keys, repeated_positions, cos_sin, cos_half, sin_half, cos, sin, first, second, rotated
        all_values = all_kv[1].contiguous()

        for layer_id, cache in enumerate(kv_caches):
            key_cache, value_cache = cache.key, cache.value
            if key_cache is None or value_cache is None:
                raise RuntimeError(f"draft KV cache is missing for layer {layer_id}")
            reshape_paged_cache(
                cache_slots,
                all_keys[layer_id].contiguous(),
                all_values[layer_id],
                key_cache,
                value_cache,
            )
            if layer_synchronizer is not None and layer_synchronizer.record_event(layer_id) is False:
                return None
        return projected_hidden

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        context = self.runtime.parallel
        load_causal_lm_weights(self, None, weights, context, tie_word_embeddings=False, load_embedding=False)
        if weights.has("embed_tokens.weight"):
            embedding = HiddenParallelEmbedding(
                self.cfg.vocab_size,
                self.cfg.hidden_size // context.tp_size,
                context.tp_size,
                dtype=self.fc.weight.dtype,
                device=self.fc.weight.device,
            )
            weights.load_tensor(
                embedding.weight, "embed_tokens.weight", dim=1, rank=context.tp_rank, world_size=context.tp_size
            )
            self.embed_tokens = embedding
        self.fc.load_weight(weights.get_tensor("fc.weight"), context.tp_rank)
        weights.load_tensor(self.hidden_norm.weight, "hidden_norm.weight")
        self._build_context_kv_buffers()


class DFlashQwen3ForCausalLM(PyModelBase):
    model: DFlashQwen3Model
    build_config = staticmethod(dflash_config)
    model_cls: type[DFlashQwen3Model] = DFlashQwen3Model

    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        super().__init__()
        config = model_args(config)
        self.runtime = ModelRuntime.from_args(config, parallel_config)
        self.cfg = self.build_config(config)
        validate_draft_config(self.cfg, self.runtime)
        self.model = self.model_cls(self.cfg, self.runtime, device)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.lm_head = None

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = ScopedWeightLoader(state_dicts, src_prefixes=("", "model."))
        self.model.load_weights(weights)
        head = load_draft_lm_head(weights, self.cfg, self.runtime, self.model.norm.weight)
        if head is not None:
            self.lm_head = head
