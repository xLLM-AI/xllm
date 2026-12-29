# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare MLA projections and quantized GEMM for Ascend NPUs."""

from xllm_kernel.ops.gemm import (
    MATMUL_EIN_SUM_CONTRACT,
    MATMUL_EIN_SUM_OUT_CONTRACT,
    QUANT_MATMUL_OUT_CONTRACT,
)
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    from xllm_kernel import _ascendc_opp  # noqa: F401

    torch.ops.xllm_kernel.prepare_matmul_ein_sum()
    for _contract in (MATMUL_EIN_SUM_CONTRACT, MATMUL_EIN_SUM_OUT_CONTRACT):
        register_kernel(
            name="npu.ascendc." + _contract.operation,
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="BF16 ND [T,H,D] with contiguous features, contiguous [H,D,O] weight and disjoint contiguous out.",
            solution="ascendc",
            binding="aclnn",
            contract=_contract,
        )(getattr(torch.ops.xllm_kernel, _contract.operation).default)

    torch.ops.xllm_kernel.prepare_quant_matmul_out()
    register_kernel(
        name="npu.ascendc.quant_matmul_out",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="CANN quantized matmul with a caller-owned contiguous output.",
        solution="ascendc",
        binding="aclnn",
        contract=QUANT_MATMUL_OUT_CONTRACT,
    )(torch.ops.xllm_kernel.quant_matmul_out.default)
