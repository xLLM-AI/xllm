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

"""Triton half-style partial rotation for BF16 NPU heads."""

import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _round_to_bf16(values: tl.tensor) -> tl.tensor:
    return values.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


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
