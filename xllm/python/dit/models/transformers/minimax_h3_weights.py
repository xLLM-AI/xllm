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

from collections.abc import Mapping
from typing import NamedTuple


class MiniMaxH3Projection(NamedTuple):
    path: str
    row: bool = False
    packed: bool = False


MINIMAX_H3_BLOCK_PROJECTIONS = (
    MiniMaxH3Projection("attn.to_q"),
    MiniMaxH3Projection("attn.to_k"),
    MiniMaxH3Projection("attn.to_v"),
    MiniMaxH3Projection("attn.to_out.0", row=True),
    MiniMaxH3Projection("ff.net.0.proj", packed=True),
    MiniMaxH3Projection("ff.net.2", row=True),
)


def minimax_h3_w8a8_weight_names(num_layers: int) -> frozenset[str]:
    return frozenset(
        f"transformer_blocks.{index}.{projection.path}.weight"
        for index in range(num_layers)
        for projection in MINIMAX_H3_BLOCK_PROJECTIONS
    )


def minimax_h3_w8a8_tensor_names(quant_method: str, descriptions: Mapping[str, str]) -> frozenset[str]:
    if quant_method and quant_method != "ascend_int8":
        raise ValueError(f"Unsupported MiniMax-H3 checkpoint quantization: {quant_method}")
    weights: set[str] = set()
    companions: set[str] = set()
    for name, description in descriptions.items():
        method = description.lower()
        if method == "float":
            continue
        if method != "w8a8_dynamic":
            raise ValueError(f"Unsupported MiniMax-H3 quantization for {name}: {description}")
        if name.endswith(".weight"):
            weights.add(name)
        elif name.endswith((".weight_scale", ".weight_offset")):
            companions.add(name)
        else:
            raise ValueError(f"Unsupported MiniMax-H3 W8A8 tensor: {name}")
    if quant_method and not weights:
        raise ValueError("No W8A8_DYNAMIC weights declared for MiniMax-H3 transformer")
    for name in sorted(companions):
        weight, _, _ = name.rpartition("_")
        if weight not in weights:
            raise ValueError(f"MiniMax-H3 W8A8 tensor {name} requires a W8A8_DYNAMIC declaration for {weight}")
    # A declared offset is required on disk even if its tensor dtype is floating point.
    offsets = {f"{name}_offset" for name in weights if f"{name}_offset" in descriptions}
    return frozenset(weights | offsets)
