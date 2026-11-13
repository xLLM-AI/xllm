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

"""DeepSeek-V4 DSpark draft model for the Python NPU executor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from xllm.python import distributed
from xllm.python.attention.csa_attention import scatter_by_slot
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.qlinear import QLinear
from xllm.python.layers.rotary_embedding import expand_half_rope_cos_sin
from xllm.python.model_executor.forward_context import LayerSynchronizer
from xllm.python.model_loader import StateDictLike, W8A8WeightLoader
from xllm.python.model_loader.module_loaders import load_w8a8_dynamic_projection
from xllm.python.models.deepseek_v4 import (
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    _find_checkpoint_key,
    _require_checkpoint_key,
)
from xllm.python.models.dspark import DSparkForCausalLMBase

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models.deepseek_v4 import DeepseekV4DecoderLayer


@dataclass
class DeepseekV4DSparkConfig(DeepseekV4Config):
    """DeepSeek-V4 target configuration narrowed to its DSpark draft."""

    causal: bool = False
    draft_vocab_size: int = 0
    markov_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> DeepseekV4DSparkConfig:
        config = super().from_dict(d, parallel_config)
        target_layer_ids = d.get("dspark_target_layer_ids")
        if target_layer_ids is not None:
            config.n_layers = len(target_layer_ids)
        else:
            draft_layers = d.get("n_layers", 0) if config.model_type == "deepseek_v4_dspark" else 0
            config.n_layers = int(d.get("dspark_num_layers", draft_layers))
        config.draft_vocab_size = int(d.get("draft_vocab_size", config.vocab_size))
        config.markov_rank = int(d.get("markov_rank", d.get("dspark_markov_rank", 0)))
        if config.n_layers <= 0:
            raise ValueError("DeepSeek-V4 DSpark requires at least one draft layer")
        if config.markov_rank <= 0:
            raise ValueError("DeepSeek-V4 DSpark requires dspark_markov_rank > 0")
        if config.draft_vocab_size <= 0 or config.draft_vocab_size % config.tp_size:
            raise ValueError("draft_vocab_size must be positive and divisible by tp_size")
        config.model_type = "deepseek_v4_dspark"
        config.n_hash_layers = 0
        config.compress_ratios = [1] * config.n_layers
        return config


class DeepseekV4DSparkModel(DeepseekV4Model):
    """DeepSeek-V4 decoder layers with shared target-context projection."""

    def __init__(
        self,
        cfg: DeepseekV4DSparkConfig,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__(cfg, device)
        self.main_proj = QLinear(
            cfg.hidden_size * cfg.n_layers,
            cfg.hidden_size,
            dtype=dtype,
            device=device,
            kind="dynamic",
        )
        self.main_norm = RMSNorm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            dtype=dtype,
            device=device,
        )

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[LayerCache],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        if len(kv_caches) != len(self.layers):
            raise ValueError("DeepSeek-V4 DSpark cache/layer count mismatch")
        expected_width = self.main_proj.in_features
        if target_hidden.shape[1:] != (expected_width,):
            message = f"DeepSeek-V4 DSpark expects target hidden states of shape [tokens, {expected_width}]"
            raise ValueError(message)
        if positions.numel() != target_hidden.size(0) or cache_slots.numel() != target_hidden.size(0):
            message = "DeepSeek-V4 DSpark position and cache slot counts must match target tokens"
            raise ValueError(message)
        swa_caches: list[torch.Tensor] = []
        for layer_id, layer_cache in enumerate(kv_caches):
            if layer_cache.swa is None:
                message = f"DeepSeek-V4 DSpark SWA cache is missing for layer {layer_id}"
                raise RuntimeError(message)
            swa_caches.append(layer_cache.swa)

        positions = positions.to(torch.int64).contiguous()
        cos_sin = self.rotary.cos_sin_cache.index_select(0, positions)
        cos, sin = expand_half_rope_cos_sin(cos_sin)
        projected = self.main_norm(self.main_proj(target_hidden))
        cache_slots = cache_slots.reshape(-1).to(device=projected.device, dtype=torch.long)
        for layer_id, (layer, swa_cache) in enumerate(zip(self.layers, swa_caches, strict=False)):
            attention = cast("DeepseekV4DecoderLayer", layer).self_attn
            scatter_by_slot(swa_cache, cache_slots, attention.project_kv(projected, cos, sin))
            if layer_synchronizer is not None and not layer_synchronizer.record_event(layer_id):
                return None
        return projected


class _DSparkLmHead(QLinear):
    def __init__(self, cfg: DeepseekV4DSparkConfig, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__(
            cfg.hidden_size, cfg.draft_vocab_size // cfg.tp_size, dtype=dtype, device=device, kind="dynamic"
        )
        self.tp_size = cfg.tp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = super().forward(x)
        if self.tp_size > 1:
            return distributed.tp_all_gather(logits, dim=-1, world_size=self.tp_size)
        return logits


class DeepseekV4DSparkForCausalLM(
    DeepseekV4ForCausalLM,
    DSparkForCausalLMBase,
):
    """DeepSeek-V4 DSpark draft calculator driven by the C++ worker."""

    _fill_missing_attention_offsets = True

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        cfg = DeepseekV4DSparkConfig.from_dict(config, parallel_config)
        dtype = cfg.dtype
        DSparkForCausalLMBase.__init__(
            self,
            vocab_size=cfg.vocab_size,
            draft_vocab_size=cfg.draft_vocab_size,
            markov_rank=cfg.markov_rank,
            dtype=dtype,
            device=device,
        )
        self.cfg = cfg
        self.model = DeepseekV4DSparkModel(cfg, device)
        self.lm_head = _DSparkLmHead(cfg, dtype, device)

    def _load_quant_aware_linear(
        self,
        loader: W8A8WeightLoader,
        weight_key: str,
        parameter_module: str,
    ) -> None:
        linear = cast("QLinear", self.get_submodule(parameter_module))
        shard_dim = 0 if linear is self.lm_head else None
        checkpoint_module = weight_key.removesuffix(".weight")
        if not loader.has(checkpoint_module + ".weight_scale"):
            weight = loader.get_tensor(weight_key)
            linear.resolve_quant(False)
            if shard_dim is not None:
                weight = loader.shard(weight, dim=shard_dim)
            loader.copy_in(parameter_module + ".weight", weight)
            return

        linear.resolve_quant(True)
        linear.register_parameter("weight", None)
        shard_dims = (
            dict.fromkeys(("weight", "weight_scale", "weight_offset"), shard_dim) if shard_dim is not None else None
        )
        load_w8a8_dynamic_projection(
            loader,
            checkpoint_module,
            parameter_module + "._w8a8",
            shard_dims,
            require_weight_and_scale=True,
            fill_missing_offset=True,
            description=f"DeepSeek-V4 DSpark {checkpoint_module}",
        )
        linear.process_weights_after_loading()

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        loader = W8A8WeightLoader(
            self,
            state_dicts,
            self.cfg.tp_size,
            self.cfg.tp_rank,
            src_prefixes=("", "model."),
        )
        layer_prefixes = [f"mtp.{layer_id}." for layer_id in range(self.cfg.n_layers)]
        for layer_id, prefix in enumerate(layer_prefixes):
            if not (loader.has(prefix + "attn.wq_a.weight") or loader.has(prefix + "self_attn.wq_a.weight")):
                raise KeyError(f"DeepSeek-V4 DSpark layer {layer_id} weights not found")

        first_prefix = layer_prefixes[0]
        last_prefix = layer_prefixes[-1]
        embed_key = _find_checkpoint_key(
            loader,
            (
                first_prefix + "embed.weight",
                first_prefix + "emb.tok_emb.weight",
                "embed.weight",
                "embed_tokens.weight",
            ),
        )
        norm_key = _require_checkpoint_key(
            loader,
            (last_prefix + "norm.weight", "norm.weight", "final_layernorm.weight"),
            "DeepSeek-V4 DSpark final norm",
        )
        head_key = _find_checkpoint_key(
            loader,
            (last_prefix + "head.weight", "head.weight", "lm_head.weight"),
        )
        if head_key is None and self.cfg.draft_vocab_size != self.cfg.vocab_size:
            raise KeyError("DeepSeek-V4 DSpark with a reduced vocabulary requires an output head")
        main_proj_key = first_prefix + "main_proj.weight"
        quant_keys = (main_proj_key,) if head_key is None else (main_proj_key, head_key)
        for key in quant_keys:
            weight = loader.get_tensor(key)
            if not weight.is_floating_point() and not loader.has(key.removesuffix(".weight") + ".weight_scale"):
                raise KeyError(f"DeepSeek-V4 DSpark quantized {key} requires weight_scale")
        embed = loader.get_tensor(embed_key) if embed_key is not None else None
        required = {
            "model.norm.weight": norm_key,
            "model.main_norm.weight": first_prefix + "main_norm.weight",
            "model.hc_head_fn": last_prefix + "hc_head_fn",
            "model.hc_head_base": last_prefix + "hc_head_base",
            "model.hc_head_scale": last_prefix + "hc_head_scale",
            "markov_head.markov_w1.weight": last_prefix + "markov_head.markov_w1.weight",
            "markov_head.markov_w2.weight": last_prefix + "markov_head.markov_w2.weight",
        }
        tensors = {name: loader.get_tensor(source) for name, source in required.items()}

        for layer_id, checkpoint_prefix in enumerate(layer_prefixes):
            self._load_dsv4_decoder_layer(loader, checkpoint_prefix, layer_id)

        self._load_quant_aware_linear(loader, main_proj_key, "model.main_proj")
        if embed is None:
            self.model.add_module("embed_tokens", None)
        else:
            loader.copy_in("model.embed_tokens.weight", loader.shard(embed, dim=1))
        for name, tensor in tensors.items():
            loader.copy_in(name, tensor)
        if head_key is None:
            self.add_module("lm_head", None)
        else:
            self._load_quant_aware_linear(loader, head_key, "lm_head")
