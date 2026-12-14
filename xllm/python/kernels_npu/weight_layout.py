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

"""Post-load weight preparation for NPU Qwen3.5 BF16 projections."""

from __future__ import annotations

import torch


def prepare_bf16_weight_nz(weight: torch.Tensor) -> torch.Tensor:
    """Pack a BF16 matrix unless it is already packed or has a unit dimension."""
    if weight.dtype != torch.bfloat16 or min(weight.shape[-2:]) <= 1:
        return weight
    import torch_npu
    from xllm_kernel.ops.gemm import pack_fractal_nz

    if torch_npu.get_npu_format(weight) == torch_npu.Format.FRACTAL_NZ:
        return weight
    torch.npu.config.allow_internal_format = True
    return pack_fractal_nz(weight)
