# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan FP32 LayerNorm with BF16 output and optional fused reduction."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization._triton._validation import _validate_hidden, _validate_modulation


@triton.jit
def _modulation_kernel(
    inputs: tl.tensor,
    output: tl.tensor,
    scale: tl.tensor,
    shift: tl.tensor,
    scale_batch_stride: tl.tensor,
    shift_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
    eps: tl.constexpr,
    affine: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    batch = tl.program_id(1)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(inputs + (batch * tokens + token) * width + column, valid, 0).to(tl.float32)
    if eps is not None:
        mean = tl.sum(values, axis=0) / width
        centered = tl.where(valid, values - mean, 0.0)
        variance = tl.sum(centered * centered, axis=0) / width
        values = centered * tl.rsqrt(variance + eps)
    scales = tl.load(scale + batch * scale_batch_stride + column, valid, 0)
    shifts = tl.load(shift + batch * shift_batch_stride + column, valid, 0)
    result = values * scales + shifts if affine else values * (1.0 + scales) + shifts
    tl.store(
        output + (batch * tokens + token) * width + column,
        result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        valid,
    )


def _layer_norm(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float, *, fused: bool
) -> torch.Tensor:
    _validate_hidden(hidden)
    batch, tokens, width = hidden.shape
    # Cross-attention uses static affine parameters rather than timestep modulation.
    affine = fused and scale.ndim == 1
    if affine:
        scale = scale.view(1, 1, width).expand(batch, 1, width)
        shift = shift.view(1, 1, width).expand(batch, 1, width)
    _validate_modulation(hidden, scale)
    _validate_modulation(hidden, shift)
    # The opt-in fused reduction can cross BF16 rounding midpoints compared with CANN.
    inputs = hidden.contiguous() if fused else torch.nn.functional.layer_norm(hidden.float(), (width,), eps=eps)
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    _modulation_kernel[(tokens, batch)](
        inputs,
        output,
        scale,
        shift,
        scale.stride(0),
        shift.stride(0),
        tokens,
        width,
        triton.next_power_of_2(width),
        eps if fused else None,
        affine,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output


def wan_fused_layer_norm(hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    return _layer_norm(hidden, scale, shift, eps, fused=True)


def wan_layer_norm_modulation(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    return _layer_norm(hidden, scale, shift, eps, fused=False)
