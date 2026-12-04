# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the external CANN operators for this kernel family."""

import cann_ops_transformer

from xllm_kernel.ops.attention.dsa.indexer import CANN_BINDINGS, CANN_OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

_missing = [name for _, name, _ in CANN_BINDINGS if not hasattr(cann_ops_transformer, name)]
if _missing:
    raise ImportError(
        f"Installed cann_ops_transformer is missing required operators: {', '.join(_missing)}. "
        "Use the CANN 9.3 environment supplied by the Ascend images."
    )

for operation, (_, function_name, _) in zip(CANN_OPERATIONS, CANN_BINDINGS, strict=True):
    register_kernel(
        name=operation.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="The installed cann_ops_transformer package's tensor layouts, dtypes and target SoCs.",
        solution="ops_transformer",
        binding="aclnn",
        contract=operation.contract,
    )(getattr(cann_ops_transformer, function_name))
