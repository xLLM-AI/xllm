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
from functools import partial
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
    _find_checkpoint_prefix,
    _require_checkpoint_key,
    _require_tensor,
)
from xllm.python.models.dspark import DSparkForCausalLMBase

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models.deepseek_v4 import DeepseekV4DecoderLayer


class _DSparkQuantAwareLinear(QLinear):
    """FP or dynamic-W8A8 linear; the fp weight is dropped when quantized."""

    def resolve_quant(self, has_quant_tensors: bool) -> None:
        super().resolve_quant(has_quant_tensors)
        if self.use_w8a8:
            self.register_parameter("weight", None)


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
        config.model_type = "deepseek_v4_dspark"
        config.n_hash_layers = 0
        config.compress_ratios = [1] * config.n_layers
        config.draft_vocab_size = int(d.get("draft_vocab_size", config.vocab_size))
        config.markov_rank = int(d.get("markov_rank", d.get("dspark_markov_rank", 0)))
        if config.n_layers <= 0:
            raise ValueError("DeepSeek-V4 DSpark requires at least one draft layer")
        if config.markov_rank <= 0:
            raise ValueError("DeepSeek-V4 DSpark requires dspark_markov_rank > 0")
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
        self.main_proj = _DSparkQuantAwareLinear(
            cfg.hidden_size * cfg.n_layers,
            cfg.hidden_size,
            dtype=dtype,
            device=device,
            # Checkpoint quantized projections are dynamic-W8A8 (per-output
            # weight_scale + dynamic activation quantization).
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

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        cfg = DeepseekV4DSparkConfig.from_dict(config, parallel_config)
        if cfg.draft_vocab_size <= 0 or cfg.draft_vocab_size % cfg.tp_size:
            raise ValueError("draft_vocab_size must be positive and divisible by tp_size")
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
        self.lm_head = _DSparkQuantAwareLinear(
            cfg.hidden_size,
            cfg.draft_vocab_size // cfg.tp_size,
            dtype=dtype,
            device=device,
            kind="dynamic",
        )

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        logits = super().compute_logits(hidden, selected_idxes)
        if self.cfg.tp_size > 1:
            logits = distributed.tp_all_gather(logits, dim=-1, world_size=self.cfg.tp_size)
        return logits

    @staticmethod
    def _load_quant_aware_linear(
        loader: W8A8WeightLoader,
        checkpoint_module: str,
        parameter_module: str,
        linear: _DSparkQuantAwareLinear,
        *,
        shard_dim: int | None = None,
    ) -> None:
        weight = _require_tensor(
            loader,
            checkpoint_module + ".weight",
            f"DeepSeek-V4 DSpark {checkpoint_module} weight",
        )
        if not loader.has(checkpoint_module + ".weight_scale"):
            if not weight.is_floating_point():
                raise KeyError(f"DeepSeek-V4 DSpark quantized {checkpoint_module}.weight requires weight_scale")
            linear.resolve_quant(False)
            if shard_dim is not None:
                weight = loader.shard(weight, dim=shard_dim)
            loader.copy_in(parameter_module + ".weight", weight)
            return

        linear.resolve_quant(True)
        # Same key policy as the shared dynamic-W8A8 projection loader; the
        # resolved _w8a8 submodule registers weight/weight_scale/weight_offset
        # under parameter_module + "._w8a8.*" for copy_in.
        shard_dims = (
            None
            if shard_dim is None
            else {
                "weight": shard_dim,
                "weight_scale": shard_dim,
                "weight_offset": shard_dim,
            }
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
        layer_prefixes: list[str] = []
        for layer_id in range(self.cfg.n_layers):
            checkpoint_prefix = _find_checkpoint_prefix(
                loader,
                (f"mtp.{layer_id}.",),
                ("attn.wq_a.weight", "self_attn.wq_a.weight"),
            )
            if checkpoint_prefix is None:
                raise KeyError(f"DeepSeek-V4 DSpark layer {layer_id} weights not found")
            layer_prefixes.append(checkpoint_prefix)
            self._load_dsv4_decoder_layer(
                loader,
                checkpoint_prefix,
                f"model.layers.{layer_id}.",
                layer_id,
                description="DeepSeek-V4 DSpark",
                w8a8_loader=partial(
                    load_w8a8_dynamic_projection,
                    loader,
                    require_weight_and_scale=True,
                    fill_missing_offset=True,
                    description="DeepSeek-V4 DSpark",
                ),
            )

        first_prefix = layer_prefixes[0]
        last_prefix = layer_prefixes[-1]
        main_proj_key = _require_checkpoint_key(
            loader,
            (first_prefix + "main_proj.weight",),
            "DeepSeek-V4 DSpark main projection",
        )
        self._load_quant_aware_linear(
            loader,
            main_proj_key.removesuffix(".weight"),
            "model.main_proj",
            self.model.main_proj,
        )
        loader.copy_in(
            "model.main_norm.weight",
            _require_tensor(
                loader,
                first_prefix + "main_norm.weight",
                "DeepSeek-V4 DSpark main norm",
            ),
        )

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
        loader.copy_in(
            "model.embed_tokens.weight",
            loader.shard(loader.get_tensor(embed_key), dim=1),
        )
        norm_key = _require_checkpoint_key(
            loader,
            (last_prefix + "norm.weight", "norm.weight", "final_layernorm.weight"),
            "DeepSeek-V4 DSpark final norm",
        )
        loader.copy_in("model.norm.weight", loader.get_tensor(norm_key))
        for name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            loader.copy_in(
                "model." + name,
                _require_tensor(loader, last_prefix + name, f"DeepSeek-V4 DSpark {name}"),
            )

        for name in ("markov_w1.weight", "markov_w2.weight"):
            loader.copy_in(
                "markov_head." + name,
                _require_tensor(
                    loader,
                    last_prefix + "markov_head." + name,
                    f"DeepSeek-V4 DSpark Markov {name}",
                ),
            )

        head_key = _require_checkpoint_key(
            loader,
            (last_prefix + "head.weight", "head.weight", "lm_head.weight"),
            "DeepSeek-V4 DSpark output head",
        )
        self._load_quant_aware_linear(
            loader,
            head_key.removesuffix(".weight"),
            "lm_head",
            self.lm_head,
            shard_dim=0,
        )
