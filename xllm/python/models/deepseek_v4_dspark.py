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
from typing import TYPE_CHECKING, Any, cast

import torch
from transformers import DeepseekV4Config, PretrainedConfig

from xllm.python import distributed
from xllm.python.attention.csa_attention import scatter_by_slot
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.qlinear import QLinear
from xllm.python.layers.rotary_embedding import expand_half_rope_cos_sin
from xllm.python.model_config import ModelRuntime, ParallelConfig, model_args
from xllm.python.model_executor.forward_context import LayerSynchronizer
from xllm.python.model_loader import StateDictLike, W8A8WeightLoader
from xllm.python.model_loader.module_loaders import load_w8a8_dynamic_projection
from xllm.python.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    _require_checkpoint_key,
    deepseek_v4_kwargs,
    deepseek_v4_runtime,
)
from xllm.python.models.dspark import DSparkForCausalLMBase

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models.deepseek_v4 import DeepseekV4DecoderLayer


def deepseek_v4_dspark_config(config: dict[str, Any], parallel: ParallelConfig) -> PretrainedConfig:
    target_layers = config.get("dspark_target_layer_ids")
    if target_layers is not None:
        depth = len(target_layers)
    else:
        draft_layers = config.get("n_layers", 0) if config.get("model_type") == "deepseek_v4_dspark" else 0
        depth = int(config.get("dspark_num_layers", draft_layers))
    if depth <= 0:
        raise ValueError("DeepSeek-V4 DSpark requires at least one draft layer")
    values = deepseek_v4_kwargs(config)
    values.update(
        model_type="deepseek_v4_dspark",
        num_hidden_layers=depth,
        num_hash_layers=0,
        causal=False,
        layer_types=["sliding_attention"] * depth,
        mlp_layer_types=None,
        markov_rank=int(config.get("markov_rank", config.get("dspark_markov_rank", 0))),
        draft_vocab_size=int(config.get("draft_vocab_size", values.get("vocab_size", DeepseekV4Config.vocab_size))),
    )
    cfg = DeepseekV4Config(**values)
    cfg.compress_ratios = [1] * depth
    if cfg.markov_rank <= 0:
        raise ValueError("DeepSeek-V4 DSpark requires dspark_markov_rank > 0")
    if cfg.draft_vocab_size <= 0 or cfg.draft_vocab_size % parallel.tp_size:
        raise ValueError("draft_vocab_size must be positive and divisible by tp_size")
    return cfg


class _DSparkQuantAwareLinear(QLinear):
    """FP or dynamic-W8A8 linear; the fp weight is dropped when quantized."""

    def resolve_quant(self, has_quant_tensors: bool) -> None:
        super().resolve_quant(has_quant_tensors)
        if self.use_w8a8:
            self.register_parameter("weight", None)


class DeepseekV4DSparkModel(DeepseekV4Model):
    """DeepSeek-V4 decoder layers with shared target-context projection."""

    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__(cfg, runtime, device)
        self.main_proj = _DSparkQuantAwareLinear(
            cfg.hidden_size * cfg.num_hidden_layers,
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


class DeepseekV4DSparkForCausalLM(
    DeepseekV4ForCausalLM,
    DSparkForCausalLMBase,
):
    """DeepSeek-V4 DSpark draft calculator driven by the C++ worker."""

    _fill_missing_attention_offsets = True

    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        config = model_args(config)
        self.runtime = deepseek_v4_runtime(config, parallel_config)
        cfg = deepseek_v4_dspark_config(config, self.runtime.parallel)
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
        self.model = DeepseekV4DSparkModel(cfg, self.runtime, device)
        self.lm_head = _DSparkQuantAwareLinear(
            cfg.hidden_size,
            cfg.draft_vocab_size // self.runtime.parallel.tp_size,
            dtype=dtype,
            device=device,
            kind="dynamic",
        )

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        logits = super().compute_logits(hidden, selected_idxes)
        if self.runtime.parallel.tp_size > 1:
            logits = distributed.tp_all_gather(logits, dim=-1, world_size=self.runtime.parallel.tp_size)
        return logits

    def _load_quant_aware_linear(
        self,
        loader: W8A8WeightLoader,
        weight_key: str,
        parameter_module: str,
    ) -> None:
        linear = cast("_DSparkQuantAwareLinear", self.get_submodule(parameter_module))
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
            self.runtime.parallel.tp_size,
            self.runtime.parallel.tp_rank,
            src_prefixes=("", "model."),
        )
        layer_prefixes = [f"mtp.{layer_id}." for layer_id in range(self.cfg.num_hidden_layers)]
        for layer_id, prefix in enumerate(layer_prefixes):
            if not (loader.has(prefix + "attn.wq_a.weight") or loader.has(prefix + "self_attn.wq_a.weight")):
                raise KeyError(f"DeepSeek-V4 DSpark layer {layer_id} weights not found")

        first_prefix = layer_prefixes[0]
        last_prefix = layer_prefixes[-1]
        embed_key = _require_checkpoint_key(
            loader,
            (
                first_prefix + "embed.weight",
                first_prefix + "emb.tok_emb.weight",
                "embed.weight",
                "embed_tokens.weight",
            ),
            "DeepSeek-V4 DSpark embedding weight",
        )
        norm_key = _require_checkpoint_key(
            loader,
            (last_prefix + "norm.weight", "norm.weight", "final_layernorm.weight"),
            "DeepSeek-V4 DSpark final norm",
        )
        head_key = _require_checkpoint_key(
            loader,
            (last_prefix + "head.weight", "head.weight", "lm_head.weight"),
            "DeepSeek-V4 DSpark output head",
        )
        main_proj_key = first_prefix + "main_proj.weight"
        for key in (main_proj_key, head_key):
            weight = loader.get_tensor(key)
            if not weight.is_floating_point() and not loader.has(key.removesuffix(".weight") + ".weight_scale"):
                raise KeyError(f"DeepSeek-V4 DSpark quantized {key} requires weight_scale")
        embed = loader.get_tensor(embed_key)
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
        loader.copy_in("model.embed_tokens.weight", loader.shard(embed, dim=1))
        for name, tensor in tensors.items():
            loader.copy_in(name, tensor)
        self._load_quant_aware_linear(loader, head_key, "lm_head")
