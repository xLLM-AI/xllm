# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Dense non-causal attention for BNSD inputs."""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import distributions
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

_MINDIESD_LASER = "npu.mindiesd.laser_attention"

OPERATION = Operation(
    OpContract("laser_attention", 1, (), False, "dense_attention"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.laser.mindiesd",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "mindiesd"),
            implementations=(_MINDIESD_LASER,),
        ),
    ),
    include_by_default=False,
)
OPERATIONS = (OPERATION,)


def laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply scaled attention in the input dtype, using Laser for long self-attention."""
    return OPERATION.get_prepared().function(query, key, value, scale)


def supports_wan_laser_packing(device: torch.device) -> bool:
    """Check MindIE-SD's base LASER operator before selecting optional packing."""
    import torch

    if torch.npu.get_device_name(device) != "Ascend910B2":
        return False
    # Both the SDK and the fused path use LA for long sequences on 910B2.
    if not hasattr(torch.ops.mindiesd, "la"):
        raise RuntimeError(
            "Wan LASER on Ascend910B2 requires torch.ops.mindiesd.la. "
            "Check the MindIE-SD plugin registration or disable LASER attention."
        )
    sdk = next(distributions(name="mindiesd"), None)
    return sdk is not None and sdk.version == "3.3.4" and any(distributions(name="triton-ascend"))


def wan_laser_attention(
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]:
    """Bind Wan input packing only for the prepared backend and validated SDK ABI."""
    prepared = OPERATION.get_prepared()
    if prepared.spec.name != _MINDIESD_LASER or not supports_wan_laser_packing(device):
        return prepared.function

    from .mindiesd import packed_laser_attention

    return packed_laser_attention
