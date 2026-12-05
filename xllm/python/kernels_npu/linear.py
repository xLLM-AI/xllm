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

"""NPU matmul kernels and weight preparation for linear layers."""

from __future__ import annotations

import torch
import torch_npu
from xllm_kernel.ops.gemm import grouped_matmul

_FRACTAL_NZ_FORMAT = 29


def grouped_linear(hidden: torch.Tensor, weights: list[torch.Tensor]) -> list[torch.Tensor]:
    """Project a shared input into separate contiguous outputs in one launch.

    The input has shape ``[tokens, in_features]``. Weights are transpose
    views in ``[in_features, out_features]`` order.
    Keeping the outputs separate avoids splitting and copying a concatenated
    projection before consumers that require contiguous tensors.
    """
    # Normalize a strided input once rather than once per grouped operand.
    hidden = hidden.contiguous()
    return grouped_matmul([hidden] * len(weights), weights, split_item=0, group_type=-1)


def prepare_row_parallel_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Lay out a row-parallel weight for the NPU matmul kernels.

    The matmul kernels read ``[K, N]`` in the fractal-NZ format, so the
    checkpoint layout is transposed and cast. A weight still on the host is
    returned untouched: the format cast needs device memory and runs after the
    weight is moved. When internal layouts are disabled, retain a contiguous
    ND copy instead.

    Args:
        weight: Row-parallel weight of shape ``[N, K]``.

    Returns:
        The weight and whether it was transposed to ``[K, N]``.
    """
    if weight.device.type == "cpu":
        return weight, False
    transposed = weight.transpose(0, 1).contiguous()
    if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"enable":
        # With private layouts disabled, the legacy cast produces an ND copy.
        # Keep that layout without initializing GE/TBE for a disabled format.
        return transposed.clone(), True
    return torch_npu.npu_format_cast(transposed, _FRACTAL_NZ_FORMAT), True


def prepare_quant_weight(
    weight: torch.Tensor,
) -> torch.Tensor:
    """Pack an INT8 ``[out, in]`` weight for quantized matmul.

    ``torch_npu.npu_quant_matmul`` reads the right-hand operand as ``[K, N]``
    and benefits substantially from the NPU Fractal-NZ layout. Quantized Python
    linear layers use the same layout as the checkpoint before this helper is
    called, so keep the transpose and format conversion together here.  The
    CPU branch is intentionally a plain transpose for unit tests and weight
    loading without an initialized NPU.
    """
    transposed = weight.transpose(0, 1).contiguous()
    if weight.device.type == "cpu":
        return transposed
    return torch_npu.npu_format_cast(transposed, _FRACTAL_NZ_FORMAT)


__all__ = [
    "grouped_linear",
    "prepare_row_parallel_weight",
    "prepare_quant_weight",
]
