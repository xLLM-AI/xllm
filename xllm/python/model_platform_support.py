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

"""Python model support declared by implementation and platform."""

MODEL_PLATFORM_SUPPORT: dict[str, dict[str, bool]] = {
    "glm5_dspark": {"cuda": False, "npu": True},
    "qwen3": {"cuda": True, "npu": True},
    "qwen3_moe": {"cuda": False, "npu": True},
    "minimax_m3": {"cuda": False, "npu": True},
    "minimax_m3_dspark": {"cuda": False, "npu": True},
    "qwen3_5": {"cuda": True, "npu": True},
    "qwen3_5_mtp": {"cuda": False, "npu": True},
    "qwen3_5_vl": {"cuda": False, "npu": True},
    "qwen3_dflash": {"cuda": False, "npu": True},
    "qwen3_dflash2": {"cuda": False, "npu": True},
    "qwen3_dspark": {"cuda": False, "npu": True},
    "qwen3_vl": {"cuda": False, "npu": True},
    "deepseek_v32": {"cuda": False, "npu": True},
    "deepseek_v4": {"cuda": False, "npu": True},
    "deepseek_v4_mtp": {"cuda": False, "npu": True},
    "deepseek_v4_dspark": {"cuda": False, "npu": True},
    "deepseek_v41": {"cuda": False, "npu": True},
    "deepseek_v41_dspark": {"cuda": False, "npu": True},
    "glm5_2": {"cuda": False, "npu": True},
    "glm5_2_mtp": {"cuda": False, "npu": True},
    "glm5_4": {"cuda": False, "npu": True},
    "glm5_4_mtp": {"cuda": False, "npu": True},
    "glm_loop_mtp": {"cuda": False, "npu": True},
    "glm_loop": {"cuda": False, "npu": True},
    "kimi_k31": {"cuda": False, "npu": True},
    "kimi_k3": {"cuda": False, "npu": True},
    "glm5_next": {"cuda": False, "npu": True},
    "glm5_next_vl": {"cuda": False, "npu": True},
    "glm5_next_mtp": {"cuda": False, "npu": True},
    "deepseek_v32_mtp": {"cuda": False, "npu": True},
    "deepseek_ocr": {"cuda": False, "npu": True},
}


def is_deepseek_v4_model(model_type: str) -> bool:
    return model_type in ("deepseek_v4", "deepseek_v41", "deepseek_v41_dspark", "deepseek_v4_dspark", "deepseek_v4_mtp")
