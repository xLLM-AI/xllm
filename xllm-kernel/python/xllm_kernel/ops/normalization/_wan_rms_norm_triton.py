# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan RMSNorm fusion preserving the eager NPU statistics and rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _squares_kernel(
    hidden: tl.tensor,
    squares: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(hidden + token * width + column, valid, 0).to(tl.float32)
    tl.store(squares + token * width + column, values * values, valid)


@triton.jit
def _normalize_kernel(
    hidden: tl.tensor,
    weight: tl.tensor,
    inverse_rms: tl.tensor,
    output: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(hidden + token * width + column, valid, 0).to(tl.float32)
    weights = tl.load(weight + column, valid, 0).to(tl.float32)
    normalized = values * tl.load(inverse_rms + token)
    weighted = (normalized * weights).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(output + token * width + column, weighted, valid)


def wan_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if (
        hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or hidden.shape[0] != 1
        or hidden.numel() == 0
        or not hidden.is_contiguous()
    ):
        raise ValueError("Wan RMSNorm requires nonempty contiguous BF16 NPU [1, tokens, width]")
    _, tokens, width = hidden.shape
    if (
        weight.device != hidden.device
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or weight.shape != (width,)
        or not weight.is_contiguous()
    ):
        raise ValueError("Wan RMSNorm weight must be contiguous BF16 or FP32 [width] on the input device")
    squares = torch.empty_like(hidden, dtype=torch.float32)
    block_size = triton.next_power_of_2(width)
    _squares_kernel[(tokens,)](hidden, squares, width, block_size, num_warps=8, enable_fp_fusion=False)
    # Fused RMSNorm's different rstd changes BF16 ties and the sampling trajectory.
    # Keep the exact eager reduction shape and FP32 add/rsqrt boundaries.
    inverse_rms = torch.rsqrt(squares.mean(dim=-1, keepdim=True) + eps)
    del squares
    output = torch.empty_like(hidden)
    _normalize_kernel[(tokens,)](
        hidden, weight, inverse_rms, output, width, block_size, num_warps=8, enable_fp_fusion=False
    )
    return output
