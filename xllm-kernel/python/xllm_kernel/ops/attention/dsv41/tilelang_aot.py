# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind precompiled V4.1 kernels without importing the TileLang compiler."""

import torch

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.attention.dsv41 import OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

for operation, domain in zip(
    OPERATIONS,
    (
        "Partial BF16 rotary embedding, token-major rows with head dimension 128 or 512.",
        "Rotate BF16 KV rows and write each valid slot into the SWA cache.",
        "Normalize and rotate BF16 index keys with head dimension 128.",
        "Quantize 32 or 64 BF16 index query heads to INT8 with per-head FP16 scales.",
        "Pool two C2 members and normalize each 512-element BF16 row.",
        "Pool current and previous C2 members selected by decode row indices.",
    ),
    strict=True,
):
    register_kernel(
        name=operation.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain=domain,
        solution="tilelang",
        binding="aot",
        contract=operation.contract,
    )(getattr(torch.ops.xllm_kernel, operation.contract.operation).default)
