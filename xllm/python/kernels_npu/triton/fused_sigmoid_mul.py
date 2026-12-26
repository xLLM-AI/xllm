# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2025 sgl-project
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Upstream implementation revision: 6fba476a4c4387fdbb4aec09f0619415b9495f0d.

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num

_ELEM_BLOCK_SIZE = 2048


@triton.jit
def _fused_sigmoid_mul_kernel(
    x_ptr: tl.tensor,
    gate_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n_elements: int,
    SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE

    for offset in tl.range(block_start, n_elements, num_programs * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask).to(tl.float32)
        g = tl.load(gate_ptr + idx, mask=mask).to(tl.float32)
        out = x * (tl.sigmoid(g) * SCALE)
        tl.store(out_ptr + idx, out.to(x_ptr.dtype.element_ty), mask=mask)


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor, scale: float) -> torch.Tensor:
    n = x.numel()
    if n == 0:
        return x.new_empty(x.shape)

    cores = get_vectorcore_num(x.device)
    if cores <= 0:
        raise RuntimeError("Failed to detect NPU vector core count")
    num_blocks = min(triton.cdiv(n, _ELEM_BLOCK_SIZE), cores)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)

    _fused_sigmoid_mul_kernel[(num_blocks,)](
        x.contiguous(),
        gate.contiguous(),
        out,
        n,
        SCALE=scale,
        BLOCK_SIZE=_ELEM_BLOCK_SIZE,
    )
    return out
