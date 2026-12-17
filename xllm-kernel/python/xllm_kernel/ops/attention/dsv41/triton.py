# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Register the Ascend Triton entry points for dsv41."""

from xllm_kernel.ops.attention.dsv41 import TRITON_OPERATIONS
from xllm_kernel.ops.attention.dsv41._triton.csa2_decode import (
    c2_metadata,
    rope_coefficients,
    store_cache_pair,
    target_slots,
)
from xllm_kernel.ops.attention.dsv41._triton.packed_projection import split_packed_projection
from xllm_kernel.ops.attention.dsv41._triton.prefill_swa import pack_prefill_swa
from xllm_kernel.ops.attention.dsv41._triton.private_swa import pack_private_swa, private_swa_metadata
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation, implementation in zip(
    TRITON_OPERATIONS,
    (
        private_swa_metadata,
        pack_private_swa,
        split_packed_projection,
        pack_prefill_swa,
        target_slots,
        c2_metadata,
        store_cache_pair,
        rope_coefficients,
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
