# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind current-stream collectives backed by the native HCCL extension."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    from xllm_kernel import _npu_binding  # noqa: F401
    from xllm_kernel.ops.collectives import HCCL_BINDINGS

    for operation in HCCL_BINDINGS:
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
