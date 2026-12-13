# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan 14B Q/K RMSNorm with the Ascend 910B FP32 reduction order."""

from functools import cache

import torch
import triton
import triton.language as tl


@cache
def supports_wan_rms_norm_5120(device: torch.device) -> bool:
    from torch_npu.npu.utils import get_cann_version

    return torch.npu.get_device_name(device).startswith("Ascend910B") and get_cann_version("OPP").startswith("9.3.")


@triton.jit
def _wan_rms_norm_5120_kernel(
    hidden: tl.tensor,
    weight: tl.tensor,
    output: tl.tensor,
    eps: tl.tensor,
    tokens: tl.tensor,
    rows: tl.constexpr,
) -> None:
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    column = tl.arange(0, 2048)
    offset = row[:, None] * 5120 + column[None, :]
    live = row[:, None] < tokens
    first = tl.load(hidden + offset, live, 0).to(tl.float32)
    second = tl.load(hidden + offset + 2048, live, 0).to(tl.float32)
    tail = tl.load(hidden + offset + 4096, live & (column[None, :] < 1024), 0).to(tl.float32)

    # CANN folds 2048 columns at a time, then reduces 32 groups of 64.
    # A single sum over the padded row changes FP32 rounding at BF16 ties.
    squares = (first * first + second * second) + tail * tail
    lanes = tl.sum(tl.reshape(squares, (rows, 32, 64)), axis=1)
    mean = tl.sum(lanes, axis=1) * (1.0 / 5120)
    # Keep rsqrt vectorized. The 910B scalar instruction rounds differently.
    inverse_rms = tl.rsqrt(mean + eps)
    for i in tl.static_range(3):
        index = column + i * 2048
        weights = tl.load(weight + index, index < 5120, 0).to(tl.float32)
        normalized = (first, second, tail)[i] * inverse_rms[:, None]
        weighted = (normalized * weights[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(output + offset + i * 2048, weighted, live & (index[None, :] < 5120))


def wan_rms_norm_5120(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    tokens = hidden.size(1)
    rows = 4
    output = torch.empty_like(hidden)
    _wan_rms_norm_5120_kernel[(triton.cdiv(tokens, rows),)](
        hidden, weight, output, eps, tokens, rows, num_warps=8, enable_fp_fusion=False
    )
    return output
