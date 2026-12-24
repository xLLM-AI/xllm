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

"""Kimi K3 text model configuration for the Python executor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from xllm.python.models.base import PyModelBase, pick_config_value


@dataclass(frozen=True)
class KimiK3Config:
    """Attention parameters from the same ModelArgs used to plan the KV cache."""

    dtype: torch.dtype
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    layer_types: tuple[str, ...]
    q_lora_rank: int
    kv_lora_rank: int
    head_dim: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_nope: bool
    mla_use_output_gate: bool
    kda_num_heads: int
    kda_head_dim: int
    short_conv_kernel_size: int
    gate_lower_bound: float
    use_full_rank_gate: bool
    mamba_ssm_dtype: str
    tp_size: int
    tp_rank: int

    @classmethod
    def from_dict(cls, config: dict[str, Any], parallel_config: dict[str, Any]) -> KimiK3Config:
        # The loader has already converted K3's one-based lists. An interval
        # would drop the second of the two consecutive Full layers at the end.
        layer_types = tuple(config.get("layer_types") or ())
        if not layer_types or len(layer_types) != config["n_layers"]:
            raise ValueError("Kimi K3 requires one layer_types entry per hidden layer")
        if any(kind not in ("full_attention", "linear_attention") for kind in layer_types):
            raise ValueError("Kimi K3 layer_types must contain only full_attention or linear_attention")

        return cls(
            dtype=PyModelBase.resolve_dtype(config),
            hidden_size=config["hidden_size"],
            n_heads=config["n_heads"],
            n_kv_heads=pick_config_value(config, "n_kv_heads", default=config["n_heads"]),
            layer_types=layer_types,
            q_lora_rank=config["q_lora_rank"],
            kv_lora_rank=config["kv_lora_rank"],
            head_dim=config["head_dim"],
            qk_nope_head_dim=config["qk_nope_head_dim"],
            qk_rope_head_dim=config["qk_rope_head_dim"],
            v_head_dim=config["v_head_dim"],
            mla_use_nope=config["mla_use_nope"],
            mla_use_output_gate=config["attn_output_gate"],
            kda_num_heads=config["linear_num_key_heads"],
            kda_head_dim=config["linear_key_head_dim"],
            short_conv_kernel_size=config["linear_conv_kernel_dim"],
            gate_lower_bound=config["linear_lower_bound"],
            use_full_rank_gate=config["linear_use_full_rank_gate"],
            mamba_ssm_dtype=config["mamba_ssm_dtype"],
            tp_size=parallel_config.get("tp_size", 1),
            tp_rank=parallel_config.get("tp_rank", 0),
        )

    @property
    def n_layers(self) -> int:
        return len(self.layer_types)

    def is_kda(self, layer_id: int) -> bool:
        return self.layer_types[layer_id] == "linear_attention"
