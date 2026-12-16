# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Dense non-causal attention for BNSD inputs."""

from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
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


def configure_npu_laser_ops(*, rainfusion: bool = False) -> None:
    selection = os.environ.get("XLLM_KERNEL_OVERRIDE_LASER_ATTENTION")
    if not rainfusion and selection and selection not in ("mindiesd", "npu.mindiesd.laser_attention"):
        return

    mindiesd_import = find_spec("mindiesd")
    if mindiesd_import is None or mindiesd_import.origin is None:
        if selection or rainfusion:
            raise ModuleNotFoundError("The selected DiT attention implementation requires mindiesd")
        return

    vendors = Path(mindiesd_import.origin).resolve().parent / "ops" / "vendors"
    paths = [str(vendors / name) for name in ("customize_transformer", "aie_ascendc", "customize")]
    paths.extend(filter(None, os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)))
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(paths))


def laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply scaled attention in the input dtype, using Laser for long self-attention."""
    return OPERATION.get_prepared().function(query, key, value, scale)
