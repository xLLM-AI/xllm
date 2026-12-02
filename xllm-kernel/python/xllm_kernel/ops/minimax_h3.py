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


"""Ascend Triton kernels for the BF16 MiniMax-H3 transformer block."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _round_to_bf16(values: tl.tensor) -> tl.tensor:
    return values.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _residual_kernel(
    hidden: tl.tensor,
    output: tl.tensor,
    squares: tl.tensor,
    indices: tl.tensor,
    gate: tl.tensor,
    branch: tl.tensor,
    hidden_stride: tl.tensor,
    gate_stride: tl.tensor,
    branch_stride: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(hidden + token * hidden_stride + column, valid, 0).to(tl.float32)
    if gate is not None:
        index = tl.load(indices + token)
        gates = tl.load(gate + index * gate_stride + column, valid, 0).to(tl.float32)
        branches = tl.load(branch + token * branch_stride + column, valid, 0).to(tl.float32)
        values = _round_to_bf16(values + _round_to_bf16(gates * branches))
        tl.store(output + token * width + column, values, valid)
    if squares is not None:
        tl.store(squares + token * width + column, values * values, valid)


@triton.jit
def _adaln_kernel(
    hidden: tl.tensor,
    output: tl.tensor,
    indices: tl.tensor,
    shift: tl.tensor,
    scale: tl.tensor,
    weight: tl.tensor,
    inverse_rms: tl.tensor,
    hidden_stride: tl.tensor,
    shift_stride: tl.tensor,
    scale_stride: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, block_size)
    valid = column < width
    index = tl.load(indices + token)
    values = tl.load(hidden + token * hidden_stride + column, valid, 0).to(tl.float32)
    weights = tl.load(weight + column, valid, 0).to(tl.float32)
    shifts = tl.load(shift + index * shift_stride + column, valid, 0).to(tl.float32)
    scales = tl.load(scale + index * scale_stride + column, valid, 0).to(tl.float32)
    normalized = _round_to_bf16((values * tl.load(inverse_rms + token)) * weights)
    result = _round_to_bf16(normalized * _round_to_bf16(1.0 + scales)) + shifts
    tl.store(output + token * width + column, result, valid)


@triton.jit
def _rotary_kernel(
    states: tl.tensor,
    cosine: tl.tensor,
    sine: tl.tensor,
    output: tl.tensor,
    token_stride: tl.tensor,
    head_stride: tl.tensor,
    cosine_stride: tl.tensor,
    sine_stride: tl.tensor,
    heads: tl.constexpr,
    head_size: tl.constexpr,
    rotary_half: tl.constexpr,
    block_heads: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, block_heads)[:, None]
    column = tl.arange(0, head_size)[None, :]
    offsets = token * token_stride + head * head_stride + column
    values = tl.load(states + offsets, head < heads, 0).to(tl.float32)
    rotary_column = tl.arange(0, rotary_half)[None, :]
    cosine_offset = token * cosine_stride + rotary_column
    sine_offset = token * sine_stride + rotary_column
    cosine_first = tl.load(cosine + cosine_offset).to(tl.float32)
    cosine_second = tl.load(cosine + cosine_offset + rotary_half).to(tl.float32)
    sine_first = tl.load(sine + sine_offset).to(tl.float32)
    sine_second = tl.load(sine + sine_offset + rotary_half).to(tl.float32)
    first = extract_slice(values, offsets=(0, 0), sizes=(block_heads, rotary_half), strides=(1, 1))
    second = extract_slice(values, offsets=(0, rotary_half), sizes=(block_heads, rotary_half), strides=(1, 1))
    rotated_first = _round_to_bf16(first * cosine_first) + _round_to_bf16(-second * sine_first)
    rotated_second = _round_to_bf16(second * cosine_second) + _round_to_bf16(first * sine_second)
    values = insert_slice(values, rotated_first, offsets=(0, 0), sizes=(block_heads, rotary_half), strides=(1, 1))
    values = insert_slice(
        values, rotated_second, offsets=(0, rotary_half), sizes=(block_heads, rotary_half), strides=(1, 1)
    )
    tl.store(output + token * heads * head_size + head * head_size + column, values, head < heads)


@triton.jit
def _swiglu_kernel(
    projected: tl.tensor,
    output: tl.tensor,
    projected_stride: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    # A packed projection can span more than 2**31 elements on long clips.
    token = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, block_size)
    valid = column < width
    offsets = token * projected_stride + column
    up = tl.load(projected + offsets, valid, 0).to(tl.float32)
    gate = tl.load(projected + offsets + width, valid, 0).to(tl.float32)
    activated = _round_to_bf16(gate / (1.0 + tl.exp(-gate)))
    tl.store(output + token * width + column, up * activated, valid)


def _residual_and_squares(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    *,
    gate: torch.Tensor | None,
    branch: torch.Tensor | None,
    squares: torch.Tensor | None,
) -> torch.Tensor:
    _, tokens, width = hidden.shape
    residual = hidden.new_empty(hidden.shape) if gate is not None else hidden
    _residual_kernel[(tokens,)](
        hidden,
        residual,
        squares,
        indices,
        gate,
        branch,
        hidden.stride(1),
        gate.stride(0) if gate is not None else 0,
        branch.stride(1) if branch is not None else 0,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return residual


def indexed_adaln(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    gate: torch.Tensor | None = None,
    branch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the optional gated update, then normalize and modulate its result."""
    _, tokens, width = hidden.shape
    squares = torch.empty((tokens, width), dtype=torch.float32, device=hidden.device)
    residual = _residual_and_squares(hidden, indices, gate=gate, branch=branch, squares=squares)
    # Use the same CANN FP32 mean and BF16 cast boundaries as eager RMSNorm.
    inverse_rms = squares.mean(dim=-1).add_(eps).rsqrt_()
    del squares
    modulated = residual.new_empty(residual.shape)
    _adaln_kernel[(tokens,)](
        residual,
        modulated,
        indices,
        shift,
        scale,
        weight,
        inverse_rms,
        residual.stride(1),
        shift.stride(0),
        scale.stride(0),
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return residual, modulated


def indexed_gated_residual(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
) -> torch.Tensor:
    return _residual_and_squares(hidden, indices, gate=gate, branch=branch, squares=None)


def rms_norm_rotary(
    projected: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rotary: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Normalize width-128 heads and rotate the leading 96 channels."""
    cosine, sine = rotary
    states, _ = torch.ops.npu.npu_rms_norm(projected[0], weight, epsilon=eps)
    tokens, heads, head_size = states.shape
    output = states.new_empty(states.shape)
    _rotary_kernel[(tokens,)](
        states,
        cosine,
        sine,
        output,
        states.stride(0),
        states.stride(1),
        cosine.stride(0),
        sine.stride(0),
        heads,
        head_size,
        cosine.size(-1) // 2,
        triton.next_power_of_2(heads),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output.unsqueeze(0)


def swiglu(projected: torch.Tensor) -> torch.Tensor:
    """Activate a projection packed in MiniMax-H3's up, gate order."""
    _, tokens, packed_width = projected.shape
    width = packed_width // 2
    output = projected.new_empty((1, tokens, width))
    _swiglu_kernel[(tokens,)](
        projected,
        output,
        projected.stride(1),
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
