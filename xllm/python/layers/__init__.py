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

"""Reusable and backend-owned layers for Python model execution.

Simple layers use the active :mod:`python.kernels` package directly. Complex
models whose native fusion boundaries differ by device keep their lowering in
``layers/<device>/`` and select it once when the model is constructed.
"""

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "Attention": "attention",
    "DFlash2GroupedConv": "dflash2_grouped_conv",
    "FusedMoE": "fused_moe",
    "GatedMLP": "gated_mlp",
    "RMSNorm": "layernorm",
    "GemmaRMSNorm": "layernorm",
    "RotaryEmbedding": "rotary_embedding",
    "apply_rotary_half": "rotary_embedding",
    "gather_half_rope_cos_sin": "rotary_embedding",
    "ColumnParallelLinear": "linear",
    "RowParallelLinear": "linear",
    "HiddenParallelEmbedding": "embedding",
}


def __getattr__(name: str) -> Any:
    # DiT imports individual layers and initializes only its selected kernels.
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORT_MODULES)
