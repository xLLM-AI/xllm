# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the external CANN MegaMoE operator."""

import cann_ops_transformer

from xllm_kernel.ops.moe.mega import CANN_BINDINGS, CANN_OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation, (_, function_name, _) in zip(CANN_OPERATIONS, CANN_BINDINGS, strict=True):
    function = getattr(cann_ops_transformer, function_name, None)
    if callable(function):
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="Expert-parallel MegaMoE with a symmetric buffer context and mutable top-k IDs.",
            solution="ops_transformer",
            binding="aclnn",
            contract=operation.contract,
        )(function)
