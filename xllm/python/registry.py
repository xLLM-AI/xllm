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

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import NamedTuple

import torch.nn as nn

from xllm.python.model_platform_support import MODEL_PLATFORM_SUPPORT
from xllm.python.platform import current_platform

_ModelPath = tuple[str, str]


class _ModelRegistration(NamedTuple):
    path: _ModelPath
    multimodal_path: _ModelPath | None = None


_REGISTRY: dict[str, _ModelRegistration] = {}

GLM5_NEXT_TARGET_FAMILY = ("glm5_next", "glm5_3_flash", "glm5_next_text")


def register_model(
    *names: str,
) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Register a model class for callers that already imported its module."""

    def deco(cls: type[nn.Module]) -> type[nn.Module]:
        registration = _ModelRegistration((cls.__module__, cls.__name__))
        for name in names:
            _REGISTRY[name] = registration
        return cls

    return deco


def _register_model_path(
    module_name: str,
    class_name: str,
    *names: str,
    multimodal_path: _ModelPath | None = None,
) -> None:
    registration = _ModelRegistration((module_name, class_name), multimodal_path)
    for name in names:
        _REGISTRY[name] = registration


def get_model_class(name: str, *, backend: str = "llm") -> type[nn.Module]:
    if name not in _REGISTRY:
        raise KeyError(f"model '{name}' not registered; available: {sorted(_REGISTRY)}")

    registration = _REGISTRY[name]
    module_name, class_name = (
        registration.multimodal_path if backend == "vlm" and registration.multimodal_path else registration.path
    )
    implementation = module_name.rsplit(".", 1)[-1]
    platform = current_platform.device_type()
    support = MODEL_PLATFORM_SUPPORT.get(implementation, {})
    if not support.get(platform, False):
        supported_platforms = sorted(name for name, enabled in support.items() if enabled)
        raise NotImplementedError(
            f"Python model '{name}' (implementation '{implementation}') is not "
            f"supported on platform '{platform}'; supported platforms: "
            f"{supported_platforms}"
        )

    model_cls = getattr(import_module(module_name), class_name)
    return model_cls


def _register_builtin_models() -> None:
    _register_model_path(
        "xllm.python.models.glm5_dspark",
        "Glm5DSparkForCausalLM",
        "Glm5DSparkForCausalLM",
        "glm5_dspark",
    )
    _register_model_path(
        "xllm.python.models.qwen3",
        "Qwen3ForCausalLM",
        "Qwen3ForCausalLM",
        "qwen3",
    )
    _register_model_path(
        "xllm.python.models.qwen3_moe",
        "Qwen3MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "qwen3_moe",
    )
    _register_model_path(
        "xllm.python.models.minimax_m3",
        "MiniMaxM3ForCausalLM",
        "minimax_m3_vl",
    )
    _register_model_path(
        "xllm.python.models.minimax_m3_dspark",
        "MiniMaxM3DSparkForCausalLM",
        "DSparkMiniMaxDraftModel",
        "minimax_m3_dspark",
    )
    _register_model_path(
        "xllm.python.models.qwen3_5",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForCausalLM",
        "qwen3_5_text",
        "Qwen3_5MoeForCausalLM",
        "qwen3_5_moe_text",
    )
    _register_model_path(
        "xllm.python.models.qwen3_5_mtp",
        "Qwen3_5MtpForCausalLM",
        "Qwen3_5MtpForCausalLM",
        "qwen3_5_mtp",
    )
    _register_model_path(
        "xllm.python.models.qwen3_5_vl",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "qwen3_5",
        "qwen3_5_moe",
    )
    _register_model_path(
        "xllm.python.models.qwen3_dspark",
        "Qwen3DSparkForCausalLM",
        "DSparkDraftModel",
        "Qwen3DSparkModel",
    )
    _register_model_path(
        "xllm.python.models.qwen3_dflash",
        "DFlashQwen3ForCausalLM",
        "DFlashDraftModel",
        "DFlashQwen3Model",
    )
    _register_model_path(
        "xllm.python.models.qwen3_dflash2",
        "DFlash2Qwen3ForCausalLM",
        "DFlash2DraftModel",
        "DFlash2Qwen3Model",
    )
    _register_model_path(
        "xllm.python.models.qwen3_vl",
        "Qwen3VLForConditionalGeneration",
        "qwen3_vl",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v32",
        "DeepseekV3ForCausalLM",
        "deepseek_v32",
    )
    _register_model_path(
        "xllm.python.models.glm5_2",
        "Glm52ForCausalLM",
        "GlmMoeDsaForCausalLM",
        "glm_moe_dsa",
    )
    _register_model_path(
        "xllm.python.models.glm5_2_mtp",
        "Glm52MtpForCausalLM",
        "GlmMoeDsaMtpForCausalLM",
        "glm_moe_dsa_mtp",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v4",
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForCausalLM",
        "deepseek_v4",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v41",
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForCausalLM",
        "deepseek_v41",
    )

    _register_model_path(
        "xllm.python.models.deepseek_v41_dspark",
        "DeepseekV41DSparkForCausalLM",
        "DeepseekV41DSparkForCausalLM",
        "deepseek_v41_dspark",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v4_dspark",
        "DeepseekV4DSparkForCausalLM",
        "DeepseekV4DSparkForCausalLM",
        "deepseek_v4_dspark",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v32_mtp",
        "DeepseekV32MtpForCausalLM",
        "deepseek_v32_mtp",
    )
    _register_model_path(
        "xllm.python.models.deepseek_v4_mtp",
        "DeepseekV4MtpForCausalLM",
        "DeepseekV4MtpForCausalLM",
        "deepseek_v4_mtp",
    )
    _register_model_path(
        "xllm.python.models.glm5_4",
        "Glm54ForCausalLM",
        "glm5_4",
        "Glm54ForCausalLM",
        "glm_loop",
        "glm_loop_text",
        "GlmLoopForCausalLM",
    )
    _register_model_path(
        "xllm.python.models.glm5_4_mtp",
        "Glm54MtpForCausalLM",
        "glm5_4_mtp",
        "Glm54MtpForCausalLM",
        "glm_loop_mtp",
        "GlmLoopMtpForCausalLM",
    )
    _register_model_path(
        "xllm.python.models.glm5_next",
        "Glm5NextForCausalLM",
        *GLM5_NEXT_TARGET_FAMILY,
        multimodal_path=("xllm.python.models.glm5_next_vl", "Glm5NextVLModel"),
    )
    _register_model_path(
        "xllm.python.models.glm5_next_vl",
        "Glm5NextVLModel",
        "glm5_next_vl",
    )
    _register_model_path(
        "xllm.python.models.glm5_next_mtp",
        "Glm5NextMtpForCausalLM",
        "glm5_next_mtp",
    )
    _register_model_path(
        "xllm.python.models.deepseek_ocr",
        "DeepseekOCRForCausalLM",
        "deepseek_ocr",
        "deepseek_vl_v2",
        "DeepseekOCRForCausalLM",
    )


_register_builtin_models()
