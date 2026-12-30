# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind the sliding-window sparse MLA operators on supported CANN versions."""

from xllm_kernel.ops.attention.dsv4 import SWA_OPERATIONS, supports_sparse_flash_mla_swa
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu() and supports_sparse_flash_mla_swa():
    import torch

    for operation in SWA_OPERATIONS:
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="Sparse MLA decode with a right-aligned paged sliding window.",
            solution="aclnn",
            binding="aclnn",
            contract=operation.contract,
        )(getattr(torch.ops.xllm_kernel, operation.contract.operation).default)
