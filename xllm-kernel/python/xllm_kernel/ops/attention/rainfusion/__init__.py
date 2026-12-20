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

"""Wan MindIE-SD attention and MiniMax-H3 Ref2VA RainFusion kernels.

The ``_tilelang`` modules are the frozen A3 DSL kernels compiled by the isolated
Python TileLang subprocess and loaded from the package cache. ``plan`` and
``records`` expose the proven capacity, geometry and reorder-record semantics
for tests and model-side request preparation.
"""

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

RAINFUSION_SELECTOR_OPERATION = Operation(
    OpContract("minimax_h3_rainfusion_selector", 1, ("workspace",), False, "rf_v2_bf16_block_selection"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.rainfusion.tilelang",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.tilelang.minimax_h3_rainfusion_selector",),
        ),
    ),
    include_by_default=False,
)
RAINFUSION_ATTENTION_OPERATION = Operation(
    OpContract("minimax_h3_rainfusion_attention", 1, ("workspace", "output"), False, "rf_v2_bf16_block_attention"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.rainfusion.tilelang",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.tilelang.minimax_h3_rainfusion_attention",),
        ),
    ),
    include_by_default=False,
)
WAN_RAINFUSION_OPERATION = Operation(
    OpContract("wan_rainfusion_attention", 1, (), False, "wan_video_self_attention"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.rainfusion.mindiesd",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "mindiesd"),
            implementations=("npu.mindiesd.wan_rainfusion_attention",),
        ),
    ),
    include_by_default=False,
)
OPERATIONS = (RAINFUSION_SELECTOR_OPERATION, RAINFUSION_ATTENTION_OPERATION, WAN_RAINFUSION_OPERATION)
