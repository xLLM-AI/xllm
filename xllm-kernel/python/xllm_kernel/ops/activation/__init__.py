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

OPERATIONS = (OPERATION, SWIGLU_OPERATION)


def silu_and_mul(value: torch.Tensor) -> torch.Tensor:
    """Execute the startup binding without selection or retry."""
    return OPERATION.get_prepared().function(value)


def swiglu(projected: torch.Tensor) -> torch.Tensor:
    """Return up * BF16(SiLU(gate)) for a BF16 NPU projection.

    The input is [1, tokens, 2 * width], packed as (up, gate) along its
    unit-stride last dimension. The output is fresh BF16 [1, tokens, width].
    """
    return SWIGLU_OPERATION.get_prepared().function(projected)
