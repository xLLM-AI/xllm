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

"""MiniMax-M3.1-Flash BF16 DSpark model."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from xllm_kernel.ops.kv_cache import reshape_paged_cache
from xllm_kernel.ops.positional_encoding import partial_rotary_embedding

from xllm.python.layers import (
    Attention,
    ColumnParallelLinear,
    GatedMLP,
    HiddenParallelEmbedding,
    RotaryEmbedding,
    RowParallelLinear,
)
from xllm.python.layers.layernorm import GemmaRMSNorm
from xllm.python.layers.rotary_embedding import gather_half_rope_cos_sin
from xllm.python.model_executor.forward_context import record_layer_event
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    load_causal_lm_weights,
    load_gqa_fused_attention,
)
from xllm.python.models.dspark import DSparkForCausalLMBase
from xllm.python.models.qwen3_dflash import DFlashContextProjection
from xllm.python.models.qwen3_dspark import Qwen3DSparkConfig

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.model_executor.forward_context import LayerSynchronizer


@dataclass
class MiniMaxM3DSparkConfig(Qwen3DSparkConfig):
    # The M3 loader accepts only sliding_attention layers. An explicit
    # ModelArgs.causal still takes precedence over this checkpoint default.
    causal: bool = True
    rotary_dim: int = 0
    swiglu_alpha: float = 0.0
    swiglu_beta: float = 1.0
    swiglu_limit: float = 0.0

    @classmethod
    def from_dict(cls, config: dict[str, Any], parallel_config: dict[str, Any]) -> MiniMaxM3DSparkConfig:
        cfg = super().from_dict(config, parallel_config)
        path = Path(config["model_path"]) / "config.json"
        text = json.loads(path.read_text(encoding="utf-8"))["text_config"]
        if (
            not text["use_gemma_norm"]
            or text.get("dspark_hidden_norm_type", "gemma") != "gemma"
            or text.get("dspark_final_norm_type", "gemma") != "gemma"
            or not config["use_qk_norm"]
            or text["qk_norm_type"] != "per_head"
            or text.get("attention_output_gate", False)
            or cfg.attention_bias
        ):
            raise ValueError("MiniMax-M3 DSpark requires Gemma RMSNorm and ungated per-head QK normalization")
        if (
            not text["dspark_use_dense_ffn"]
            or config["hidden_act"] != "swigluoai"
            or text["dspark_markov_head_type"] != "vanilla"
            or text.get("dspark_hybrid_context_fusion", False)
            or cfg.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported MiniMax-M3 DSpark configuration")
        cfg.rotary_dim = int(config["rotary_dim"])
        cfg.swiglu_alpha = float(text["swiglu_alpha"])
        cfg.swiglu_beta = float(text.get("swiglu_beta", 1.0))
        cfg.swiglu_limit = float(config["swiglu_limit"])
        if not 0 < cfg.rotary_dim <= cfg.head_dim or cfg.rotary_dim % 2:
            raise ValueError("MiniMax-M3 DSpark requires a positive even rotary width within each head")
        return cfg


class MiniMaxM3DSparkWeightLoader(ScopedWeightLoader):
    def get_tensor(self, local_name: str) -> torch.Tensor:
        tensor = super().get_tensor(local_name)
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"MiniMax-M3 DSpark expects BF16 {local_name}, got {tensor.dtype}")
        return tensor

    def load_lm_head(self, cfg: MiniMaxM3DSparkConfig, device: torch.device) -> ColumnParallelLinear | None:
        if not self.has("lm_head.weight"):
            return None
        # GemmaRMSNorm stores FP32 offsets, but the output head consumes BF16 activations.
        head = ColumnParallelLinear(
            cfg.hidden_size,
            cfg.draft_vocab_size // cfg.tp_size,
            cfg.tp_size,
            gather_output=True,
            dtype=cfg.dtype,
            device=device,
        )
        self.load_tensor(head.weight, "lm_head.weight", dim=0, rank=cfg.tp_rank, world_size=cfg.tp_size)
        return head


class MiniMaxM3DSparkMLP(GatedMLP):
    def __init__(self, cfg: MiniMaxM3DSparkConfig, device: torch.device) -> None:
        super().__init__(cfg.hidden_size, cfg.intermediate_size, cfg.tp_size, cfg.dtype, device)
        self.cfg = cfg

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        activated = torch.ops.npu.npu_clipped_swiglu(
            self.gate_up_proj(hidden_states),
            dim=-1,
            alpha=self.cfg.swiglu_alpha,
            limit=self.cfg.swiglu_limit,
            bias=self.cfg.swiglu_beta,
            interleaved=False,
        )
        return self.down_proj(activated)


class MiniMaxM3DSparkAttention(nn.Module):
    def __init__(self, cfg: MiniMaxM3DSparkConfig, layer_id: int, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        num_heads, num_kv_heads = gqa_head_split(cfg.n_heads, cfg.n_kv_heads, cfg.tp_size)
        self.q_size = num_heads * cfg.head_dim
        self.kv_size = num_kv_heads * cfg.head_dim
        self.attn = Attention(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=cfg.head_dim,
            sliding_window=cfg.sliding_window,
            layer_id=layer_id,
            causal=cfg.causal,
        )
        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size, self.q_size + 2 * self.kv_size, cfg.tp_size, dtype=cfg.dtype, device=device
        )
        self.o_proj = RowParallelLinear(self.q_size, cfg.hidden_size, cfg.tp_size, dtype=cfg.dtype, device=device)
        self.q_norm = GemmaRMSNorm(cfg.head_dim, cfg.rms_norm_eps, device=device)
        self.k_norm = GemmaRMSNorm(cfg.head_dim, cfg.rms_norm_eps, device=device)

    def prepare_key(self, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return partial_rotary_embedding(self.k_norm(key), cos, sin)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(hidden).split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = partial_rotary_embedding(self.q_norm(q.unflatten(-1, (-1, self.cfg.head_dim))), cos, sin)
        k = self.prepare_key(k.unflatten(-1, (-1, self.cfg.head_dim)), cos, sin)
        output = self.attn(q.flatten(-2), k.flatten(-2), v.contiguous())
        return self.o_proj(output)

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        load_gqa_fused_attention(self, weights, context, self.cfg.n_kv_heads)
        self.o_proj.process_weights_after_loading()


class MiniMaxM3DSparkDecoderLayer(nn.Module):
    def __init__(self, cfg: MiniMaxM3DSparkConfig, layer_id: int, device: torch.device) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.self_attn = MiniMaxM3DSparkAttention(cfg, layer_id, device)
        self.mlp = MiniMaxM3DSparkMLP(cfg, device)

    def forward(
        self, hidden: torch.Tensor, residual: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(hidden, cos, sin)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        weights = weights.with_prefix("decoder_layer.")
        weights.load_tensor(self.input_layernorm.weight, "input_layernorm.weight")
        weights.load_tensor(self.post_attention_layernorm.weight, "post_attention_layernorm.weight")
        self.self_attn.load_weights(weights.with_prefix("self_attn."), context)
        self.mlp.load_weights(weights.with_prefix("mlp."), context)
        self.mlp.process_weights_after_loading()


class MiniMaxM3DSparkModel(nn.Module):
    embedding_rotation: torch.Tensor | None = None

    def __init__(self, cfg: MiniMaxM3DSparkConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens: HiddenParallelEmbedding | None = None
        self.fc = DFlashContextProjection(cfg.hidden_size, cfg.tp_size, cfg.dtype, device)
        self.hidden_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.rotary = RotaryEmbedding(cfg.rotary_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.dtype, device)
        self.layers = nn.ModuleList(MiniMaxM3DSparkDecoderLayer(cfg, i, device) for i in range(cfg.n_layers))
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.register_buffer("_fused_kv_weight", None, persistent=False)

    @property
    def context_projection_weight(self) -> torch.Tensor:
        return self.fc.weight

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        context = ParallelLoadContext(self.cfg.tp_rank, self.cfg.tp_size)
        self.fc.load_weight(weights.get_tensor("fc.weight"), context.tp_rank)
        load_causal_lm_weights(self, None, weights, context, tie_word_embeddings=False, load_embedding=False)
        weights.load_tensor(self.hidden_norm.weight, "hidden_norm.weight")
        self._fused_kv_weight = torch.cat(
            [layer.self_attn.qkv_proj.weight[layer.self_attn.q_size :] for layer in self.layers]
        ).detach()

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is None:
            raise RuntimeError("MiniMax-M3 DSpark requires the target embedding")
        hidden = self.embed_tokens(input_ids)
        rotation = self.embedding_rotation
        if rotation is not None:
            hidden = (hidden.to(rotation.dtype) @ rotation.T).to(hidden.dtype)
        cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.long())
        residual = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, cos, sin)
            record_layer_event(i)
        output, _ = self.norm(hidden, residual)
        return output

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[LayerCache],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        if len(kv_caches) != len(self.layers):
            raise ValueError("MiniMax-M3 DSpark cache layer count mismatch")
        if self._fused_kv_weight is None:
            raise RuntimeError("MiniMax-M3 DSpark context weights have not been loaded")
        projected = self.hidden_norm(self.fc(target_hidden))
        kv = F.linear(projected, self._fused_kv_weight)
        num_kv_heads = self.layers[0].self_attn.attn.num_kv_heads
        kv = kv.view(projected.size(0), len(self.layers), 2, num_kv_heads, self.cfg.head_dim)
        keys, values = kv.permute(2, 1, 0, 3, 4).contiguous().unbind(0)
        cos, sin = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.long())
        for i, (layer, cache) in enumerate(zip(self.layers, kv_caches)):
            if cache.key is None or cache.value is None:
                raise RuntimeError(f"MiniMax-M3 DSpark requires K/V pages for layer {i}")
            k = layer.self_attn.prepare_key(keys[i], cos, sin)
            reshape_paged_cache(cache_slots, k.contiguous(), values[i], cache.key, cache.value)
            if layer_synchronizer is not None and layer_synchronizer.record_event(i) is False:
                return None
        return projected


class MiniMaxM3DSparkForCausalLM(DSparkForCausalLMBase):
    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        cfg = MiniMaxM3DSparkConfig.from_dict(config, parallel_config)
        cfg.validate()
        super().__init__(
            vocab_size=cfg.vocab_size,
            draft_vocab_size=cfg.draft_vocab_size,
            markov_rank=cfg.markov_rank,
            dtype=cfg.dtype,
            device=device,
        )
        self.cfg = cfg
        self.model = MiniMaxM3DSparkModel(cfg, device)
        self.lm_head = None

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = MiniMaxM3DSparkWeightLoader(
            state_dicts,
            src_prefixes=("language_model.model.dspark.",),
            name_aliases={"norm.weight": ("final_norm.weight",)},
        )
        self.model.load_weights(weights)
        self.lm_head = weights.load_lm_head(self.cfg, self.model.norm.weight.device)
        for name in ("markov_w1", "markov_w2"):
            weights.load_tensor(getattr(self.markov_head, name).weight, f"markov_head.{name}.weight")
