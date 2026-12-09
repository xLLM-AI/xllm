# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan LayerNorm modulation and gated residual with FP32 arithmetic."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization import WAN_GATED_RESIDUAL_CONTRACT, WAN_LAYER_NORM_MODULATION_CONTRACT
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


@triton.jit
def _layer_norm_modulation_kernel(
    hidden: tl.tensor,
    output: tl.tensor,
    scale: tl.tensor,
    shift: tl.tensor,
    hidden_batch_stride: tl.tensor,
    hidden_token_stride: tl.tensor,
    scale_batch_stride: tl.tensor,
    shift_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    eps: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    batch = tl.program_id(1)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(hidden + batch * hidden_batch_stride + token * hidden_token_stride + column, valid, 0).to(
        tl.float32
    )
    mean = tl.sum(values, 0) / width
    centered = tl.where(valid, values - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / width
    normalized = centered * tl.rsqrt(variance + eps)
    scales = tl.load(scale + batch * scale_batch_stride + column, valid, 0)
    shifts = tl.load(shift + batch * shift_batch_stride + column, valid, 0)
    result = normalized * (1.0 + scales) + shifts
    tl.store(
        output + (batch * tokens + token) * width + column,
        result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        valid,
    )


@triton.jit
def _gated_residual_kernel(
    hidden: tl.tensor,
    branch: tl.tensor,
    gate: tl.tensor,
    output: tl.tensor,
    hidden_batch_stride: tl.tensor,
    hidden_token_stride: tl.tensor,
    branch_batch_stride: tl.tensor,
    branch_token_stride: tl.tensor,
    gate_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    batch = tl.program_id(1)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(hidden + batch * hidden_batch_stride + token * hidden_token_stride + column, valid, 0).to(
        tl.float32
    )
    branches = tl.load(branch + batch * branch_batch_stride + token * branch_token_stride + column, valid, 0).to(
        tl.float32
    )
    gates = tl.load(gate + batch * gate_batch_stride + column, valid, 0)
    result = values + branches * gates
    tl.store(
        output + (batch * tokens + token) * width + column,
        result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        valid,
    )


def _validate_hidden(hidden: torch.Tensor) -> None:
    if (
        hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or hidden.numel() == 0
        or hidden.stride(-1) != 1
    ):
        raise ValueError("Wan fusion requires nonempty BF16 NPU [batch, tokens, width] with a unit last stride")


def _validate_modulation(hidden: torch.Tensor, modulation: torch.Tensor) -> None:
    if (
        modulation.shape != (hidden.shape[0], 1, hidden.shape[2])
        or modulation.dtype != torch.float32
        or modulation.device != hidden.device
        or modulation.stride(-1) != 1
    ):
        raise ValueError("Wan modulation must be FP32 [batch, 1, width] on the same NPU with a unit last stride")


@register_kernel(
    name="npu.triton.wan_layer_norm_modulation",
    platform=PlatformEnum.NPU,
    execution_modes=("eager",),
    input_domain="BF16 NPU BSH, non-affine LayerNorm, FP32 B1H scale/shift; unit last strides.",
    solution="triton",
    variant="jit",
    binding="python",
    contract=WAN_LAYER_NORM_MODULATION_CONTRACT,
)
def wan_layer_norm_modulation(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    _validate_hidden(hidden)
    _validate_modulation(hidden, scale)
    _validate_modulation(hidden, shift)
    batch, tokens, width = hidden.shape
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    _layer_norm_modulation_kernel[(tokens, batch)](
        hidden,
        output,
        scale,
        shift,
        hidden.stride(0),
        hidden.stride(1),
        scale.stride(0),
        shift.stride(0),
        tokens,
        width,
        eps,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output


@register_kernel(
    name="npu.triton.wan_gated_residual",
    platform=PlatformEnum.NPU,
    execution_modes=("eager",),
    input_domain="BF16 NPU BSH hidden/branch and FP32 B1H gate; unit last strides.",
    solution="triton",
    variant="jit",
    binding="python",
    contract=WAN_GATED_RESIDUAL_CONTRACT,
)
def wan_gated_residual(hidden: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _validate_hidden(hidden)
    _validate_modulation(hidden, gate)
    if (
        branch.shape != hidden.shape
        or branch.dtype != hidden.dtype
        or branch.device != hidden.device
        or branch.stride(-1) != 1
    ):
        raise ValueError("Wan residual branch must match the hidden shape, dtype, device and unit last stride")
    batch, tokens, width = hidden.shape
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    _gated_residual_kernel[(tokens, batch)](
        hidden,
        branch,
        gate,
        output,
        hidden.stride(0),
        hidden.stride(1),
        branch.stride(0),
        branch.stride(1),
        gate.stride(0),
        tokens,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
