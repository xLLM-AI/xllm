# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the sparse MLA and prolog operators available in CANN."""

import cann_ops_transformer

from xllm_kernel.ops.attention.mla import CANN_BINDINGS, CANN_OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation, (_, function_name, _) in zip(CANN_OPERATIONS, CANN_BINDINGS, strict=True):
    function = getattr(cann_ops_transformer, function_name, None)
    if callable(function):
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="CANN sparse attention, MLA execution metadata and in-place KV cache projection.",
            solution="ops_transformer",
            binding="aclnn",
            contract=operation.contract,
        )(function)
