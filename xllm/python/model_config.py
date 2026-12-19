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

"""Convert native model arguments once, before constructing graph layers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Any

import torch
from transformers import PretrainedConfig

from xllm.python.model_loader.parallel_load_context import ParallelLoadContext


@dataclass(frozen=True, slots=True)
class ParallelConfig(ParallelLoadContext):
    """The rank-local groups supplied by PyCausalLM, including weight sharding."""

    tp_rank: int = 0
    tp_size: int = 1
    cp_rank: int = 0
    cp_size: int = 1
    world_size: int = 1
    layerwise_split_size: int = 1
    layerwise_split_rank: int = 0
    expert_parallel_degree: int = 0
    enable_attn_dp_weight_sharding: bool = False

    @classmethod
    def from_args(cls, config: dict[str, Any], parallel_config: dict[str, Any]) -> ParallelConfig:
        groups = _declared_fields(cls, parallel_config)
        tp = groups.get("tp_size", 1)
        cp = groups.get("cp_size", 1)
        world = groups.setdefault("world_size", tp * cp * groups.get("dp_size", 1))
        ep = groups.get("ep_size", 1)
        # The native bridge supplies explicit groups. Standalone graphs can omit
        # them and use the same DP / CP / TP rank ordering.
        rank = (groups.get("dp_rank", 0) * cp + groups.get("cp_rank", 0)) * tp + groups.get("tp_rank", 0)
        moe_tp = groups.setdefault("moe_tp_size", world // ep if 0 < ep <= world else 1)
        groups.setdefault("moe_tp_rank", rank % moe_tp if moe_tp > 0 else 0)
        groups["enable_attn_dp_weight_sharding"] = config.get("enable_attn_dp_weight_sharding", False)
        return cls(**groups)


@dataclass(frozen=True, slots=True)
class ModelRuntime:
    """Execution options and live resources that must stay out of HF configs."""

    parallel: ParallelConfig = ParallelConfig()
    layers_to_capture: tuple[int, ...] = ()
    num_speculative_tokens: int = 0
    enable_dsa_multi_stream: bool = False
    enable_mlapo: bool = True
    enable_eplb: bool = False
    enable_fused_mc2: bool = False
    eplv2_sequence_parallel: bool = True
    eplv2_shared_overlap: bool = True
    eplv2_comm_mode: str = "auto"
    eplv2_mc2_max_tokens_per_rank: int = 512
    enable_mega_moe: bool = False
    mega_moe_context: torch.Tensor | None = None
    mega_moe_ccl_buffer_size: int = 0
    mega_moe_num_max_tokens_per_rank: int = 0
    enable_flashcomm1: bool = False
    flashcomm1_min_prefill_tokens: int = 8192
    enable_mmrs_fusion: bool = False
    mmrs_comm_mode: str = "aiv"
    mc2_comm_name: str = ""
    requires_kpool_tail_cache: bool | None = None

    @classmethod
    def from_args(cls, config: dict[str, Any], parallel_config: dict[str, Any]) -> ModelRuntime:
        parallel = ParallelConfig.from_args(config, parallel_config)
        options = _declared_fields(cls, config)
        options["parallel"] = parallel
        options["layers_to_capture"] = tuple(config.get("layers_to_capture") or ())
        options["mc2_comm_name"] = config.get("v41_mc2_comm_name", "")
        if parallel.expert_parallel_degree == 2:
            options.setdefault("eplv2_comm_mode", os.getenv("XLLM_EPLV2_COMM_MODE", "auto"))
            if "eplv2_mc2_max_tokens_per_rank" not in options:
                options["eplv2_mc2_max_tokens_per_rank"] = int(os.getenv("XLLM_EPLV2_MC2_MAX_TOKENS", "512"))
        return cls(**options)


def _declared_fields(cls: type, values: dict[str, Any]) -> dict[str, Any]:
    return {f.name: values[f.name] for f in fields(cls) if values.get(f.name) is not None}


def resolve_dtype(config: Mapping[str, object]) -> torch.dtype:
    dtype = config.get("dtype") or config.get("torch_dtype") or torch.bfloat16
    if isinstance(dtype, torch.dtype):
        return dtype
    resolved = getattr(torch, str(dtype), None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unknown dtype: {dtype!r}")
    return resolved


def model_args(config: dict[str, Any] | PretrainedConfig) -> dict[str, Any]:
    """The engine's effective dimensions take precedence over nested checkpoint fields."""
    if isinstance(config, PretrainedConfig):
        config = config.to_dict()
    text = config.get("text_config")
    if not isinstance(text, dict):
        return config
    args = {**text, **{key: val for key, val in config.items() if key != "text_config" and val is not None}}
    if config.get("torch_dtype") is not None and config.get("dtype") is None:
        args["dtype"] = config["torch_dtype"]
    return args


def model_kwargs(cls: type[PretrainedConfig], config: dict[str, Any], **defaults: Any) -> dict[str, Any]:
    # ModelArgs also carries defaults and aliases for unrelated architectures.
    # Forward HF model fields plus only the extra options selected by this model.
    values = _declared_fields(cls, config)
    for key, default in defaults.items():
        values[key] = config[key] if config.get(key) is not None else default
    for alias, name in (
        ("n_layers", "num_hidden_layers"),
        ("n_heads", "num_attention_heads"),
        ("n_kv_heads", "num_key_value_heads"),
    ):
        if config.get(alias) is not None:
            values[name] = config[alias]
    values["dtype"] = resolve_dtype(config)
    if hasattr(cls, "rope_parameters"):
        # The native rope_scaling can be an integer. HF normalizes mappings in place.
        rope = config.get("rope_scaling")
        if not isinstance(rope, dict) or not rope:
            rope = config.get("rope_parameters")
        values["rope_parameters"] = deepcopy(rope) if isinstance(rope, dict) else {}
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        if key in values:
            values[key] = list(values[key]) or None
    return values


def gqa_kwargs(cls: type[PretrainedConfig], config: dict[str, Any], **defaults: Any) -> dict[str, Any]:
    values = model_kwargs(cls, config, **defaults)
    heads = values.get("num_attention_heads", cls.num_attention_heads)
    values.setdefault("num_key_value_heads", heads)
    if "head_dim" not in values:
        values["head_dim"] = config.get("head_dim") or values.get("hidden_size", cls.hidden_size) // heads
    values.setdefault("attention_bias", config.get("attention_bias") or False)
    values.setdefault("sliding_window", config.get("sliding_window") or 0)
    if hasattr(cls, "use_sliding_window"):
        values["use_sliding_window"] = bool(values["sliding_window"])
    values["rope_parameters"].setdefault("rope_theta", config.get("rope_theta") or 1e6)
    return values


def vision_kwargs(cls: type[PretrainedConfig], config: dict[str, Any]) -> dict[str, Any]:
    """Read mm_* overrides separately so text dimensions never overwrite ViT fields."""
    aliases = {
        "depth": "mm_num_hidden_layers",
        "num_heads": "mm_num_attention_heads",
        "in_channels": "mm_num_channels",
        "out_hidden_size": "mm_projection_dim",
        "rms_norm_eps": "mm_layer_norm_eps",
    }
    vision = config.get("vision_config")
    if vision is None:
        vision = {} if "mm_hidden_size" in config else config
    values: dict[str, Any] = {}
    for field in fields(cls):
        key = field.name
        value = config.get(aliases.get(key, f"mm_{key}"))
        if value in (None, -1, ""):
            value = vision.get(key)
        if value not in (None, -1, ""):
            values[key] = value
    values["dtype"] = resolve_dtype({**vision, **config})
    return values


def is_qwen_moe_layer(cfg: PretrainedConfig, layer_id: int) -> bool:
    """Qwen3 and Qwen3.5 use one-based sparse steps and zero-based dense exclusions."""
    return (
        cfg.num_experts > 0
        and cfg.decoder_sparse_step > 0
        and (layer_id + 1) % cfg.decoder_sparse_step == 0
        and layer_id not in cfg.mlp_only_layers
    )
