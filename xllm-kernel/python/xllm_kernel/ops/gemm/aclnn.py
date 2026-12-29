# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""ACLNN quantized GEMM and grouped products using caller-owned storage."""

from __future__ import annotations

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch_npu

    from xllm_kernel import _npu_binding  # noqa: F401
    from xllm_kernel.ops.gemm import GROUPED_MATMUL_OUT_CONTRACT, QUANT_MATMUL_CONTRACT, has_grouped_matmul_out

    if has_grouped_matmul_out():
        register_kernel(
            name="npu.aclnn.grouped_matmul_out",
            platform=PlatformEnum.NPU,
            execution_modes=("eager", "aclgraph"),
            input_domain="Quantized grouped GEMM into caller-owned contiguous NPU storage.",
            solution="aclnn",
            binding="aclnn",
            contract=GROUPED_MATMUL_OUT_CONTRACT,
        )(torch.ops.xllm_kernel.grouped_matmul_out.default)

    _native_quant_matmul = getattr(torch.ops.xllm_ops, "quant_matmul", None)
    _quant_matmul_out = torch.ops.xllm_kernel.quant_matmul_out.default

    @register_kernel(
        name="npu.aclnn.quant_matmul",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="CANN quantized GEMM with optional physically transposed weight.",
        solution="aclnn",
        binding="aclnn",
        contract=QUANT_MATMUL_CONTRACT,
    )
    def quant_matmul(
        x1: torch.Tensor,
        x2: torch.Tensor,
        transpose2: bool,
        scale: torch.Tensor,
        offset: torch.Tensor | None,
        pertoken_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        output_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        if not transpose2:
            return torch_npu.npu_quant_matmul(
                x1,
                x2,
                scale,
                offset=offset,
                pertoken_scale=pertoken_scale,
                bias=bias,
                output_dtype=output_dtype,
            )
        if _native_quant_matmul is not None:
            return _native_quant_matmul.default(x1, x2, transpose2, scale, offset, pertoken_scale, bias, output_dtype)
        output = x1.new_empty((*x1.shape[:-1], x2.shape[0]), dtype=output_dtype or torch.int8)
        return _quant_matmul_out(x1, x2, transpose2, scale, offset, pertoken_scale, bias, output_dtype, output)
