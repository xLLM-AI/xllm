# Copyright 2025-2026 The xLLM Authors.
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

"""Qwen3.5 hybrid-attention causal LM for the Python executor."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
from transformers import PretrainedConfig, Qwen3_5MoeTextConfig, Qwen3_5TextConfig

from xllm.python import distributed
from xllm.python.layers import ColumnParallelLinear, HiddenParallelEmbedding
from xllm.python.layers.flash_comm1 import FlashComm1MetadataBuilder, get_flash_comm1_context
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding
from xllm.python.layers.qwen3_5.decoder_layer import Qwen3_5DecoderLayer, get_qwen3_5_decoder_layer_class
from xllm.python.model_config import ModelRuntime, model_args, model_kwargs
from xllm.python.model_executor.forward_context import ExecutionMetadataBuilder, record_layer_event
from xllm.python.model_loader import (
    ScopedWeightLoader,
    StateDictLike,
    load_causal_lm_weights,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import PyModelBase, pick_config_value


def is_qwen3_5_moe(config: dict[str, Any]) -> bool:
    return config.get("model_type") in ("qwen3_5_moe", "qwen3_5_moe_text") or bool(
        pick_config_value(config, "num_experts", "n_routed_experts", default=0)
    )


def qwen3_5_config(config: dict[str, Any]) -> PretrainedConfig:
    moe = is_qwen3_5_moe(config)
    cls = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    values = model_kwargs(
        cls,
        config,
        max_position_embeddings=262144,
        attn_output_gate=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        norm_topk_prob=True,
    )
    layers = values.get("num_hidden_layers", cls.num_hidden_layers)
    if values.get("layer_types") and len(values["layer_types"]) != layers:
        raise ValueError("layer_types must contain one entry per hidden layer")
    if not values.get("layer_types") and config.get("full_attention_interval"):
        values["full_attention_interval"] = config["full_attention_interval"]
    if moe:
        values["intermediate_size"] = config.get("intermediate_size", 0)
        if config.get("n_routed_experts") is not None:
            values.setdefault("num_experts", config["n_routed_experts"])
    else:
        values["num_experts"] = 0
    if "head_dim" not in values and values.get("num_attention_heads"):
        values["head_dim"] = values.get("hidden_size", cls.hidden_size) // values["num_attention_heads"]
    rope = values["rope_parameters"]
    rope.setdefault("rope_theta", 1e7)
    for key in ("rope_theta", "partial_rotary_factor", "mrope_section", "mrope_interleaved"):
        name = f"rope_scaling_{key}" if key.startswith("mrope_") else key
        if config.get(name) is not None:
            rope[key] = config[name]
    return cls(**values)


def validate_qwen3_5_config(cfg: PretrainedConfig, runtime: ModelRuntime) -> None:
    parallel = runtime.parallel
    if runtime.flashcomm1_min_prefill_tokens < 0:
        raise ValueError("flashcomm1_min_prefill_tokens must be nonnegative")
    if (
        runtime.enable_flashcomm1
        and runtime.enable_mmrs_fusion
        and runtime.mmrs_comm_mode not in ("aiv", "ai_cpu", "none", "")
    ):
        raise ValueError("mmrs_comm_mode must be aiv, ai_cpu, or none")
    if (
        cfg.hidden_size <= 0
        or cfg.num_attention_heads <= 0
        or cfg.num_key_value_heads <= 0
        or cfg.num_hidden_layers <= 0
    ):
        raise ValueError("invalid Qwen3.5 model dimensions")
    if min(parallel.tp_size, parallel.dp_size, parallel.moe_tp_size, parallel.ep_size) <= 0:
        raise ValueError("parallel sizes must be positive")
    if parallel.tp_size * parallel.dp_size != parallel.world_size:
        raise ValueError("world_size must equal tp_size * dp_size")
    if parallel.moe_tp_size * parallel.ep_size != parallel.world_size:
        raise ValueError("world_size must equal moe_tp_size * ep_size")
    if not 0 <= parallel.dp_rank < parallel.dp_size:
        raise ValueError("dp_rank must be in [0, dp_size)")
    if not 0 <= parallel.tp_rank < parallel.tp_size:
        raise ValueError("tp_rank must be in [0, tp_size)")
    if not 0 <= parallel.moe_tp_rank < parallel.moe_tp_size:
        raise ValueError("moe_tp_rank must be in [0, moe_tp_size)")
    if not 0 <= parallel.ep_rank < parallel.ep_size:
        raise ValueError("ep_rank must be in [0, ep_size)")
    for name, count in (
        ("hidden size", cfg.hidden_size),
        ("attention heads", cfg.num_attention_heads),
        ("linear key heads", cfg.linear_num_key_heads),
        ("linear value heads", cfg.linear_num_value_heads),
        ("dense intermediate size", cfg.intermediate_size),
        ("vocabulary size", cfg.vocab_size),
    ):
        if count % parallel.tp_size:
            raise ValueError(f"{name} must be divisible by tp_size")
    if cfg.num_key_value_heads >= parallel.tp_size:
        if cfg.num_key_value_heads % parallel.tp_size:
            raise ValueError("KV heads must be divisible by tp_size when KV heads are sharded")
    elif parallel.tp_size % cfg.num_key_value_heads:
        raise ValueError("tp_size must be divisible by KV heads when KV heads are replicated")
    if cfg.decoder_sparse_step <= 0:
        raise ValueError("decoder_sparse_step must be positive")
    if cfg.num_experts:
        if cfg.num_experts_per_tok <= 0:
            raise ValueError("num_experts_per_tok must be positive for MoE")
        if cfg.num_experts % parallel.ep_size:
            raise ValueError("num_experts must be divisible by ep_size")
        if cfg.moe_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size must be positive for MoE")
        if cfg.moe_intermediate_size % parallel.moe_tp_size:
            raise ValueError("moe_intermediate_size must be divisible by moe_tp_size")
        if cfg.shared_expert_intermediate_size <= 0:
            raise ValueError("shared_expert_intermediate_size must be positive for Qwen3.5 MoE")
        if cfg.shared_expert_intermediate_size % parallel.tp_size:
            raise ValueError("shared_expert_intermediate_size must be divisible by tp_size")
    if runtime.enable_mega_moe:
        if cfg.num_experts <= 0 or parallel.tp_size <= 1 or parallel.dp_size <= 1:
            raise ValueError("MegaMoe token ownership requires MoE, TP > 1 and DP > 1")
        if parallel.moe_tp_size != 1 or parallel.ep_size != parallel.world_size:
            raise ValueError("MegaMoe token ownership requires MoE-TP = 1 and EP = world_size")
        if runtime.mega_moe_context is None:
            raise ValueError("MegaMoe token ownership requires a communication context")
        if runtime.mega_moe_ccl_buffer_size <= 0 or runtime.mega_moe_num_max_tokens_per_rank <= 0:
            raise ValueError("MegaMoe token ownership requires positive communication capacities")


class Qwen3_5Model(nn.Module):
    supports_layerwise_kv_load = True

    def __init__(self, cfg: PretrainedConfig, runtime: ModelRuntime, device: torch.device) -> None:
        super().__init__()
        parallel = runtime.parallel
        if device.type in ("npu", "privateuseone"):
            builders: list[ExecutionMetadataBuilder] = []
            if runtime.enable_flashcomm1 and cfg.num_experts == 0 and parallel.tp_size > 1:
                builders.append(
                    FlashComm1MetadataBuilder(
                        parallel.tp_size,
                        parallel.tp_rank,
                        runtime.flashcomm1_min_prefill_tokens,
                        enable_mmrs_fusion=runtime.enable_mmrs_fusion,
                        mmrs_comm_mode=runtime.mmrs_comm_mode,
                    )
                )
            if "linear_attention" in cfg.layer_types:
                from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import Qwen3_5GdnMetadataBuilder

                if cfg.dtype != torch.bfloat16:
                    raise NotImplementedError("Qwen3.5 MegaGdn supports BF16 model weights only")
                builders.append(Qwen3_5GdnMetadataBuilder(cfg, runtime))
            if runtime.enable_mega_moe:
                from xllm.python.layers.npu.mega_moe_metadata_builder import TokenOwnerMegaMoeMetadataBuilder

                builders.append(TokenOwnerMegaMoeMetadataBuilder(cfg, runtime))
            dcp_group = distributed.dcp_group(device)
            if dcp_group is not None and dcp_group.size() > 1:
                from xllm.python.attention.dense_dcp_metadata_builder import DenseDcpMetadataBuilder

                builders.append(DenseDcpMetadataBuilder(dcp_group.size(), dcp_group.rank()))
            if builders:
                self.execution_metadata_builders = tuple(builders)
        if cfg.hidden_size % parallel.tp_size:
            raise ValueError("hidden_size must be divisible by tp_size")
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // parallel.tp_size,
            parallel.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        rotary_dim = int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"])
        self.rotary = PartialRotaryEmbedding(
            cfg.head_dim,
            rotary_dim,
            cfg.max_position_embeddings,
            cfg.rope_parameters["rope_theta"],
            cfg.dtype,
            device,
            mrope_section=cfg.rope_parameters.get("mrope_section", []),
            mrope_interleaved=cfg.rope_parameters.get("mrope_interleaved", False),
        )
        decoder_layer_cls = get_qwen3_5_decoder_layer_class(device)
        self.layers = cast(
            Sequence[Qwen3_5DecoderLayer],
            nn.ModuleList(
                decoder_layer_cls(cfg, runtime, i, device, self.rotary) for i in range(cfg.num_hidden_layers)
            ),
        )
        self._use_fused_mrope = any(
            layer.layer_type == "full_attention" and layer.self_attn.use_fused_qkv for layer in self.layers
        )
        self.norm = decoder_layer_cls.normalization_cls(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            dtype=cfg.dtype,
            device=device,
        )
        self.aux_hidden_capture = AuxHiddenCapture(runtime.layers_to_capture)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mrope_cos_sin = self.rotary.build_mrope_cos_sin(positions) if self._use_fused_mrope else None
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        flash_comm1 = get_flash_comm1_context()
        if flash_comm1 is not None:
            hidden = flash_comm1.shard(hidden)
        residual: torch.Tensor | None = None
        aux_hidden_buffer = self.aux_hidden_capture.create_buffer(hidden)
        for layer_id, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions, mrope_cos_sin)
            self.aux_hidden_capture.capture_layer(layer_id, hidden, residual, aux_hidden_buffer)
            record_layer_event(layer_id)
        hidden, _ = self.norm(hidden, residual)
        if flash_comm1 is not None:
            hidden = flash_comm1.gather(hidden)
            if aux_hidden_buffer is not None:
                aux_hidden_buffer = flash_comm1.gather(aux_hidden_buffer)
        return self.aux_hidden_capture.finalize(hidden, aux_hidden_buffer)


class Qwen3_5ForCausalLM(PyModelBase):
    model_cls: type[Qwen3_5Model] = Qwen3_5Model
    model: Qwen3_5Model
    lm_head: ColumnParallelLinear

    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        super().__init__()
        config = model_args(config)
        self.runtime = ModelRuntime.from_args(config, parallel_config)
        self.cfg = qwen3_5_config(config)
        validate_qwen3_5_config(self.cfg, self.runtime)
        self.model = self.model_cls(self.cfg, self.runtime, device)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.runtime.parallel.tp_size,
            self.runtime.parallel.tp_size,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        all_weights = ScopedWeightLoader(
            state_dicts,
            src_prefixes=("model.language_model.", "model.", ""),
        )
        context = self.runtime.parallel
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            all_weights,
            context,
            tie_word_embeddings=self.cfg.tie_word_embeddings,
            embed_fallback=True,
        )
