# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Triton implementation of compact key pooling on NPU."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    from xllm_kernel.ops.attention.dsa.indexer import KPOOL
    from xllm_kernel.ops.attention.dsa.indexer._triton.kpool_compress import update_compact_kpool_fast

    register_kernel(
        name=KPOOL.implementations[0],
        contract=KPOOL.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Per-request compact KPool blocks and per-sequence tail slots.",
        solution="triton",
        binding="python",
    )(update_compact_kpool_fast)
