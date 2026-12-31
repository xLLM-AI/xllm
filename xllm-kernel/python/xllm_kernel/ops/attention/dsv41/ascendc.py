# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the package-owned Ascend A3 candidate indexer."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu() and current_platform.get_ascend_soc_generation(resolve_ambiguous=True) == "a3":
    import torch

    from xllm_kernel import _ascendc_opp  # noqa: F401
    from xllm_kernel.ops.attention.dsv41 import ASCENDC_OPERATIONS

    torch.ops.xllm_kernel.prepare_ascendc_v41_indexer()

    for operation, domain in zip(
        ASCENDC_OPERATIONS,
        (
            "Device query offsets, committed compressed lengths and optional residual lengths on Ascend A3.",
            "Device-side candidate counts and committed lengths for sparse QLI on Ascend A3.",
            "Paged INT8 index keys with candidate block IDs and per-row valid block counts on Ascend A3.",
        ),
        strict=True,
    ):
        name = operation.contract.operation
        register_kernel(
            name=operation.implementations[0],
            platform=PlatformEnum.NPU,
            execution_modes=("aclgraph", "eager"),
            input_domain=domain,
            solution="ascendc",
            binding="aclnn",
            contract=operation.contract,
        )(getattr(torch.ops.xllm_kernel, name).default)
