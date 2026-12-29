# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""SDK-free activation contracts and startup-bound public APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

CONTRACT = OpContract("silu_and_mul", 1, (), False, "fp32_swiglu_cast")
OPERATION = Operation(
    CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.activation.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.silu_and_mul.torch_npu",),
        ),
    ),
)

SWIGLU_CONTRACT = OpContract("swiglu", 1, (), False, "up_gate_bf16_silu_then_mul")
SWIGLU_OPERATION = Operation(
    SWIGLU_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.activation.triton",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.swiglu",),
        ),
    ),
    include_by_default=False,
)


def _torch_swiglu(name: str, numerical_mode: str) -> Operation:
    return Operation(
        OpContract(name, 1, (), False, numerical_mode),
        (
            BackendModule(
                module="xllm_kernel.ops.activation.torch",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.torch.{name}",),
            ),
        ),
        include_by_default=False,
    )


CLIPPED_SWIGLU = _torch_swiglu("clipped_swiglu", "fp32_clipped_swiglu")
CLIPPED_SWIGLU_WITH_BIAS = _torch_swiglu("clipped_swiglu_with_bias", "input_dtype_clipped_swiglu_with_bias")
SWIGLU_W4A8 = _torch_swiglu("swiglu_w4a8", "fp32_clipped_swiglu_bf16_cast")

FUSED_SIGMOID_MUL = Operation(
    OpContract("fused_sigmoid_mul", 1, (), False, "fp32_sigmoid_mul_cast"),
    (
        BackendModule(
            module="xllm_kernel.ops.activation.triton",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.fused_sigmoid_mul",),
        ),
    ),
    include_by_default=False,
)

OPERATIONS = (OPERATION, SWIGLU_OPERATION, CLIPPED_SWIGLU, CLIPPED_SWIGLU_WITH_BIAS, SWIGLU_W4A8, FUSED_SIGMOID_MUL)


def silu_and_mul(value: torch.Tensor) -> torch.Tensor:
    """Execute the startup binding without selection or retry."""
    return OPERATION.get_prepared().function(value)


def swiglu(projected: torch.Tensor) -> torch.Tensor:
    """Return up * BF16(SiLU(gate)) for a BF16 NPU projection.

    The input is [1, tokens, 2 * width], packed as (up, gate) along its
    unit-stride last dimension. The output is fresh BF16 [1, tokens, width].
    """
    return SWIGLU_OPERATION.get_prepared().function(projected)


def clipped_swiglu(value: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply SwiGLU to a gate/up projection with FP32 clipping."""
    return CLIPPED_SWIGLU.get_prepared().function(value, limit)


def clipped_swiglu_with_bias(value: torch.Tensor, *, alpha: float, limit: float, bias: float) -> torch.Tensor:
    """Apply clipped SwiGLU with a bias on the up channels, preserving the input dtype."""
    return CLIPPED_SWIGLU_WITH_BIAS.get_prepared().function(value, alpha=alpha, limit=limit, bias=bias)


def swiglu_w4a8(value: torch.Tensor, limit: float) -> torch.Tensor:
    """Compute SwiGLU in FP32 and return BF16 for W4A8 expert quantization."""
    return SWIGLU_W4A8.get_prepared().function(value, limit)


def fused_sigmoid_mul(input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Multiply flattened input by per-element or per-head sigmoid gates."""
    return FUSED_SIGMOID_MUL.get_prepared().function(input, gate)


def dequant_swiglu_quant(
    value: torch.Tensor, weight_scale: torch.Tensor, activation_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the activation variant with the mode-0 SwiGLU contract."""
    from xllm_kernel.ops.moe import dequant_swiglu_quant as dequantize

    return dequantize(value, weight_scale, activation_scale, swiglu_mode=0, clamp_limit=7.0)
