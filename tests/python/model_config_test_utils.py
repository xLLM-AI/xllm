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

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


class StateDict:
    def __init__(self, tensors: dict[str, "torch.Tensor"]) -> None:
        self._tensors = tensors

    def has(self, name: str) -> bool:
        return name in self._tensors

    def get_tensor(self, name: str) -> "torch.Tensor":
        return self._tensors[name]


def split_parallel_config(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    model_config = config.copy()
    parallel_config = {
        key: model_config.pop(key)
        for key in config
        if key.startswith(("tp_", "dp_", "cp_", "ep_", "moe_tp_", "layerwise_split_"))
        or key in {"world_size", "kv_split_size", "expert_parallel_degree"}
    }
    return model_config, parallel_config


def qwen3_draft_config(**overrides: object) -> dict[str, Any]:
    return {
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "intermediate_size": 8,
        "rope_theta": 10000.0,
        "max_position_embeddings": 16,
        "vocab_size": 8,
        "dtype": "float32",
        **overrides,
    }
