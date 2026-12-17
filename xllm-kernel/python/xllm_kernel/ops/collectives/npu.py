# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind TorchNPU fused matmul collectives."""

import torch_npu

from xllm_kernel.ops.collectives import OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

_SYMBOLS = ("npu_mm_reduce_scatter_base", "npu_mm_all_reduce_base", "npu_all_gather_base_mm")

for operation, symbol in zip(OPERATIONS[3:], _SYMBOLS, strict=True):
    function = getattr(torch_npu, symbol, None)
    if function is not None:
        register_kernel(
            name=f"npu.torch.{operation.contract.operation}",
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="ND FP16/BF16 or scaled INT8 operands and an HCCL communicator name.",
            solution="torch",
            binding="torch_npu",
            contract=operation.contract,
        )(function)
