# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan gated residual with separate FP32 multiply and add rounding."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization import WAN_GATED_RESIDUAL_CONTRACT
from xllm_kernel.ops.normalization._triton._validation import _validate_hidden, _validate_modulation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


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
