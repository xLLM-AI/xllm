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

from __future__ import annotations

from importlib import import_module
from typing import Any

# Keyed the way resolve_dit_model_type reports a model: by the checkpoint
# _class_name when the C++ registry knows it, by the model id otherwise.
_PIPELINES: dict[str, tuple[str, str]] = {
    "MiniMaxH3ModularPipeline": ("xllm.python.dit.pipelines.minimax_h3", "MiniMaxH3Pipeline"),
    "WanImageToVideoPipeline": ("xllm.python.dit.pipelines.wan_i2v", "WanI2VPipeline"),
    "flux": ("xllm.python.dit.pipelines.flux", "FluxT2IPipeline"),
    "fluxfill": ("xllm.python.dit.pipelines.flux_fill", "FluxFillInpaintPipeline"),
    "flux_control": ("xllm.python.dit.pipelines.flux_control", "FluxControlT2IPipeline"),
}


def get_pipeline_class(model_type: str) -> type[Any]:
    if model_type not in _PIPELINES:
        raise ValueError(f"Unsupported Python DiT pipeline: {model_type}")
    module_name, class_name = _PIPELINES[model_type]
    return getattr(import_module(module_name), class_name)
