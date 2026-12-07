# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the Ascend Triton entry points for engram."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    from xllm_kernel.ops.engram import TRITON_OPERATIONS
    from xllm_kernel.ops.engram._triton.deepseek_v41_engram import (
        engram_gate,
        hash_rows,
        lookup_int8,
        prepare_unit_query_hash,
        write_unit_query_history,
    )

    for operation, implementation in zip(
        TRITON_OPERATIONS,
        (
            prepare_unit_query_hash,
            write_unit_query_history,
            hash_rows,
            lookup_int8,
            engram_gate,
        ),
        strict=True,
    ):
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain=operation.contract.numerical_mode,
            solution="triton",
            binding="python",
            contract=operation.contract,
        )(implementation)
