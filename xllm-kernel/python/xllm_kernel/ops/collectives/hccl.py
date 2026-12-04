# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind current-stream collectives backed by the native HCCL extension."""

import torch

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.collectives import OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation in OPERATIONS[:3]:
    name = operation.contract.operation
    register_kernel(
        name=f"npu.hccl.{name}",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Contiguous NPU storage and a borrowed HCCL communicator.",
        solution="hccl",
        binding="hccl",
        contract=operation.contract,
    )(getattr(torch.ops.xllm_kernel, f"npu_{name}").default)
