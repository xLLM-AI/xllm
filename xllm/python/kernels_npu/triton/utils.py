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

"""CANN Triton helpers shared by NPU kernels."""

from __future__ import annotations

import torch
import triton

_VECTOR_CORES: dict[torch.device, int] = {}


def get_vectorcore_num(device: torch.device) -> int:
    cores = _VECTOR_CORES.get(device)
    if cores is None:
        if device.type not in ("npu", "privateuseone"):
            raise RuntimeError("Expected an NPU tensor")
        props = triton.runtime.driver.active.utils.get_device_properties(device.index)
        cores = int(props.get("num_vectorcore", -1))
        if cores > 0:
            _VECTOR_CORES[device] = cores
    return cores
