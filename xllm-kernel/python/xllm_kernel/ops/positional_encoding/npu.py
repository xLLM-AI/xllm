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

"""NPU rotary-embedding kernels."""

from __future__ import annotations

import torch

from xllm_kernel.ops.positional_encoding import inplace_partial_rotary_mul as _partial_rotary_mul


def has_fused_qk_rotary(head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
    return device.type == "npu" and dtype in (torch.float16, torch.bfloat16, torch.float32) and head_dim in (64, 128)


def inplace_partial_rotary_mul(
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    start: int,
    end: int,
) -> None:
    """Apply interleaved RoPE to one slice of ``value`` in place."""
    if value.dim() == 2:
        value_4d = value.unsqueeze(1).unsqueeze(1)
    elif value.dim() == 3:
        value_4d = value.unsqueeze(1)
    else:
        raise ValueError("inplace_partial_rotary_mul expects a 2D or 3D tensor")
    _partial_rotary_mul(value_4d, cosine, sine, start, end)


def npu_inplace_partial_rotary_mul(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_start_dim: int,
) -> torch.Tensor:
    """Rotate the slice starting at `rope_start_dim` using per-token RoPE rows."""
    x4d = x.unsqueeze(2)
    cos4d = cos.view(cos.size(0), 1, 1, cos.size(1))
    sin4d = sin.view(sin.size(0), 1, 1, sin.size(1))
    _partial_rotary_mul(x4d, cos4d, sin4d, rope_start_dim, rope_start_dim + cos.size(1))
    return x


def interleaved_rotary_mul(
    states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply interleaved RoPE to BSND states in FP32 before the attention cast."""
    cosine, sine = rotary
    rotated = torch.ops.npu.npu_rotary_mul(states.float(), cosine, sine, rotary_mode="interleave")
    return rotated.to(output_dtype or states.dtype)
