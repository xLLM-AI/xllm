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
    "FluxPipeline": ("xllm_omni.python.dit.pipelines.flux", "FluxT2IPipeline"),
    "FluxFillPipeline": ("xllm_omni.python.dit.pipelines.flux", "FluxFillInpaintPipeline"),
    "FluxControlPipeline": ("xllm_omni.python.dit.pipelines.flux", "FluxControlT2IPipeline"),
    "Flux3DistilledModularPipeline": ("xllm_omni.python.dit.pipelines.flux3", "Flux3T2IPipeline"),
    "MiniMaxH3ImagePipeline": ("xllm_omni.python.dit.pipelines.minimax_h3_image", "MiniMaxH3ImagePipeline"),
    "MiniMaxH3ModularPipeline": ("xllm_omni.python.dit.pipelines.minimax_h3", "MiniMaxH3Pipeline"),
    "QwenImageEditPipeline": ("xllm_omni.python.dit.pipelines.qwen_image_edit", "QwenImageEditPipeline"),
    "QwenImageEditPlusPipeline": ("xllm_omni.python.dit.pipelines.qwen_image_edit", "QwenImageEditPlusPipeline"),
    "WanImageToVideoPipeline": ("xllm_omni.python.dit.pipelines.wan_i2v", "WanI2VPipeline"),
    "Flux2Pipeline": ("xllm_omni.python.dit.pipelines.flux2", "Flux2T2IPipeline"),
    "Flux2KleinPipeline": ("xllm_omni.python.dit.pipelines.flux2", "Flux2KleinT2IPipeline"),
}


def is_registered_pipeline(model_type: str) -> bool:
    return model_type in _PIPELINES


def get_pipeline_class(model_type: str) -> type[Any]:
    if not is_registered_pipeline(model_type):
        raise ValueError(f"Unsupported Python DiT pipeline: {model_type}")
    module_name, class_name = _PIPELINES[model_type]
    return getattr(import_module(module_name), class_name)
