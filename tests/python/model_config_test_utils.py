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

from collections.abc import Callable
from typing import Any

from transformers import PretrainedConfig

from xllm.python.model_config import ModelRuntime, model_args


def split_parallel_config(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    model_config = config.copy()
    parallel_config = {
        key: model_config.pop(key)
        for key in config
        if key.startswith(("tp_", "dp_", "cp_", "ep_", "moe_tp_", "layerwise_split_"))
        or key in {"world_size", "kv_split_size", "expert_parallel_degree"}
    }
    return model_config, parallel_config


def make_model_config(
    factory: Callable[[dict[str, Any]], PretrainedConfig],
    config: dict[str, Any],
    parallel_config: dict[str, Any] | None = None,
) -> tuple[PretrainedConfig, ModelRuntime]:
    if parallel_config is None:
        config, parallel_config = split_parallel_config(config)
    args = model_args(config)
    return factory(args), ModelRuntime.from_args(args, parallel_config)
