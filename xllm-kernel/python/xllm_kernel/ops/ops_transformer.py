# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register available external CANN operators for sparse indexing, MLA and MoE."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import cann_ops_transformer

    from xllm_kernel.ops.attention import mla
    from xllm_kernel.ops.attention.dsa import indexer
    from xllm_kernel.ops.moe import mega

    # CANN releases can ship a subset of these symbols.
    for group in (indexer, mla, mega):
        for operation, (_, function_name, _) in zip(group.CANN_OPERATIONS, group.CANN_BINDINGS, strict=True):
            function = getattr(cann_ops_transformer, function_name, None)
            if not callable(function):
                continue
            register_kernel(
                name=operation.implementations[0],
                platform=PlatformEnum.NPU,
                execution_modes=("eager", "aclgraph"),
                input_domain="The installed cann_ops_transformer package's tensor layouts, dtypes and target SoCs.",
                solution="ops_transformer",
                binding="aclnn",
                contract=operation.contract,
            )(function)
