# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the CANN pooled-key indexer."""

import cann_ops_transformer

from xllm_kernel.ops.attention.dsa.indexer import CANN_BINDINGS, CANN_OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation, (_, function_name, _) in zip(CANN_OPERATIONS, CANN_BINDINGS, strict=True):
    function = getattr(cann_ops_transformer, function_name, None)
    if callable(function):
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="Paged pooled keys with per-sequence lengths, block tables and NPU queries.",
            solution="ops_transformer",
            binding="aclnn",
            contract=operation.contract,
        )(function)
