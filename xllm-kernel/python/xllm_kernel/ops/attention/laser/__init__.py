# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Dense non-causal attention for BNSD inputs."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.ops.attention import configure_mindiesd_ops
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

OPERATION = Operation(
    OpContract("laser_attention", 1, (), False, "dense_attention"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.laser.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.laser_attention",),
        ),
        BackendModule(
            module="xllm_kernel.ops.attention.laser.mindiesd",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "mindiesd"),
            implementations=("npu.mindiesd.laser_attention",),
        ),
    ),
)
OPERATIONS = (OPERATION,)


def configure_npu_laser_ops() -> None:
    selection = os.environ.get("XLLM_KERNEL_OVERRIDE_LASER_ATTENTION")
    if selection and selection not in ("mindiesd", "npu.mindiesd.laser_attention"):
        return

    configure_mindiesd_ops(required=bool(selection))


def laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply scaled attention in the input dtype, using Laser for long self-attention."""
    return OPERATION.get_prepared().function(query, key, value, scale)
