# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind static and dynamic CANN quantization operators."""

import torch

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.quantization import OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation in OPERATIONS:
    if not any(backend.platform == PlatformEnum.NPU and backend.module == __name__ for backend in operation.backends):
        continue
    contract = operation.contract
    packet = getattr(torch.ops.xllm_kernel, contract.operation)
    if contract.operation == "dynamic_quant":
        packet = getattr(torch.ops.xllm_ops, contract.operation, packet)
    register_kernel(
        name=f"npu.aclnn.{contract.operation}",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="NPU quantization with INT8 or INT4 packing and optional scales.",
        solution="aclnn",
        binding="aclnn",
        contract=contract,
    )(packet.default)
