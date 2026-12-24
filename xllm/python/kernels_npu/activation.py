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

"""NPU activation kernels."""

from __future__ import annotations

import torch
import torch_npu
from xllm_kernel.ops.activation import silu_and_mul

_DEQUANT_SWIGLU_QUANT = torch_npu.npu_dequant_swiglu_quant


def clipped_swiglu(value: torch.Tensor, limit: float) -> torch.Tensor:
    return torch_npu.npu_clipped_swiglu(
        value.float(),
        dim=-1,
        alpha=1.0,
        limit=limit,
        bias=0.0,
        interleaved=False,
    )


@torch.library.custom_op("xllm_python::fused_sigmoid_mul", mutates_args=())
def fused_sigmoid_mul(input: torch.Tensor, gate: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    shape = (gate.size(0), gate.size(1) * gate.size(2)) if input.ndim == 2 and gate.ndim == 3 else gate.shape
    if input.ndim not in (2, 3) or input.shape != shape or input.size(-1) == 0:
        raise RuntimeError("Sigmoid gate must match the input token and channel dimensions")
    if input.dtype != gate.dtype or input.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise RuntimeError("Sigmoid gate requires matching BF16, FP16 or FP32 tensors")
    if input.device != gate.device or input.device.type not in ("npu", "privateuseone"):
        raise RuntimeError("Sigmoid gate inputs must be on the same NPU")
    from .triton.fused_sigmoid_mul import fused_sigmoid_mul as triton_fused_sigmoid_mul

    with torch.npu.device(input.device):
        # Triton consumes ND storage; contiguous() alone does not unpack NZ.
        if torch_npu.get_npu_format(input) != torch_npu.Format.ND:
            input = torch_npu.npu_format_cast(input, torch_npu.Format.ND)
        if torch_npu.get_npu_format(gate) != torch_npu.Format.ND:
            gate = torch_npu.npu_format_cast(gate, torch_npu.Format.ND)
        return triton_fused_sigmoid_mul(input, gate, scale)


def dequant_swiglu_quant(
    value: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize INT32 Gate-Up output, apply SwiGLU, and requantize."""
    return _DEQUANT_SWIGLU_QUANT(
        value,
        weight_scale=weight_scale,
        activation_scale=activation_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        activate_left=True,
        quant_mode=1,
        swiglu_mode=0,
        clamp_limit=7.0,
    )


__all__ = [
    "fused_sigmoid_mul",
    "silu_and_mul",
    "clipped_swiglu",
    "dequant_swiglu_quant",
]
