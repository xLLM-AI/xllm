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

"""Fused SiTU and row-wise symmetric INT8 quantization on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _situ_quant(
    x, y, scales, stride, width: tl.constexpr, beta: tl.constexpr, linear_beta: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, block)
    offsets = row * stride + cols
    gate = tl.load(x + offsets, cols < width, 0.0).to(tl.float32)
    up = tl.load(x + offsets + width, cols < width, 0.0).to(tl.float32)
    gate = beta * (2.0 * tl.sigmoid(2.0 * gate / beta) - 1.0) * tl.sigmoid(gate)
    if linear_beta > 0:
        up = linear_beta * (2.0 * tl.sigmoid(2.0 * up / linear_beta) - 1.0)
    values = gate * up
    peak = tl.max(tl.abs(values), axis=0)
    scale = tl.where(peak == 0.0, 1.0, peak / 127.0)
    # FP32 addition at 2**23 rounds the magnitude to the nearest even integer.
    scaled = values / scale
    magnitude = (tl.abs(scaled) + 8388608.0) - 8388608.0
    codes = tl.where(scaled < 0.0, -magnitude, magnitude)
    tl.store(y + row * width + cols, codes.to(tl.int8), cols < width)
    tl.store(scales + row, scale)


def situ_quant(x: torch.Tensor, beta: float, linear_beta: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume packed [gate, up] BF16 activations from expert grouped matmul."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.device.type != "npu" or x.stride(1) != 1:
        raise ValueError("SiTU quantization requires channel-contiguous BF16 NPU rows")
    rows, packed = x.shape
    if packed % 2 or not 0 < packed <= 8192 or beta <= 0 or (linear_beta is not None and linear_beta <= 0):
        raise ValueError("Invalid SiTU activation width or clipping parameters")
    width = packed // 2
    output = x.new_empty((rows, width), dtype=torch.int8)
    scales = x.new_empty((rows,), dtype=torch.float32)
    if rows:
        _situ_quant[(rows,)](
            x, output, scales, x.stride(0), width, beta, linear_beta or 0.0, triton.next_power_of_2(width)
        )
    return output, scales
