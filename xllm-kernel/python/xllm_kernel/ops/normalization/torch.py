# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Torch normalization implementations registered at module import."""

from __future__ import annotations

from xllm_kernel.ops.normalization import (
    FUSED_ADD_RMS_NORM_CONTRACT,
    FUSED_ADD_RMS_NORM_DYNAMIC_QUANT,
    GEMMA_RMS_NORM_CONTRACT,
    LAYER_NORM_CONTRACT,
    RMS_NORM_CONTRACT,
    TP_ADD_RMS_NORM,
)
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch_npu

    _rms_norm = torch_npu.npu_rms_norm
    _npu_add_rms_norm = torch_npu.npu_add_rms_norm

    @register_kernel(
        name="npu.torch.fused_add_rms_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Functional add + RMSNorm returning (normalized,sum); neither input is mutated.",
        solution="torch",
        binding="torch_npu",
        priority=20,
        contract=FUSED_ADD_RMS_NORM_CONTRACT,
    )
    def fused_add_rms_norm(
        value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output, _, summed = _npu_add_rms_norm(value, residual, weight, eps)
        return output, summed

    @register_kernel(
        name="npu.torch.layer_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Contiguous NPU tensors; see operation module for the exact signature.",
        solution="torch",
        binding="torch_npu",
        priority=10,
        contract=LAYER_NORM_CONTRACT,
    )
    def layer_norm(value: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.nn.functional.layer_norm(value, (value.shape[-1],), weight, bias, eps)

    @register_kernel(
        name="npu.torch.rms_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="torch_npu RMSNorm tensor domain",
        solution="torch",
        binding="torch_npu",
        priority=20,
        contract=RMS_NORM_CONTRACT,
    )
    def rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return _rms_norm(value, weight, epsilon=eps)[0]

    @register_kernel(
        name="npu.torch.gemma_rms_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="TorchNPU Gemma RMSNorm with additive gamma.",
        solution="torch",
        binding="torch_npu",
        contract=GEMMA_RMS_NORM_CONTRACT,
    )
    def gemma_rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return torch_npu.npu_gemma_rms_norm(value, weight, eps)[0]

    @register_kernel(
        name=FUSED_ADD_RMS_NORM_DYNAMIC_QUANT.implementations[0],
        contract=FUSED_ADD_RMS_NORM_DYNAMIC_QUANT.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Residual add with per-token quantization and updated residual.",
        solution="torch",
        binding="torch_npu",
    )
    def fused_add_rms_norm_dynamic_quant(
        value: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Add residual, apply RMSNorm, and dynamically quantize the result."""
        outputs = torch_npu.npu_add_rms_norm_dynamic_quant(
            value,
            residual,
            weight,
            epsilon=eps,
            output_mask=[True, False],
        )
        return outputs[0], outputs[3], outputs[2]

    @register_kernel(
        name=TP_ADD_RMS_NORM.implementations[0],
        contract=TP_ADD_RMS_NORM.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="TP partials and a [rows, width] residual.",
        solution="torch",
        binding="python",
    )
    def tp_add_rms_norm(
        partials: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce TP partials and normalize with the same FP32 reduction in eager and graph mode."""
        rows, width = residual.shape
        if rows == 0:
            return torch.empty_like(residual), torch.empty_like(residual)
        total = partials.reshape(-1, rows, width).sum(dim=0, dtype=torch.float32)
        updated = residual + total.to(residual.dtype)
        values = updated.float()
        if width == 6144 and rows >= 16:
            # Reproduce the 16-row A5 reduction in one batch. Each group
            # covers 18 vectors of 64 floats. Six groups cover 6144 columns.
            padded = torch.nn.functional.pad(values.square(), (0, 768))
            squares = padded.view(rows, 6, 18, 64).sum(2).sum(1)
        else:
            padded_width = max(64, 1 << (width - 1).bit_length())
            padded = torch.nn.functional.pad(values, (0, padded_width - width))
            squares = (padded * padded).view(rows, -1, 64).sum(1)
        square_sum = squares.sum(-1, keepdim=True)
        inv = torch.rsqrt(square_sum * (1.0 / width) + eps)
        return (values * inv * weight.float()).to(updated.dtype), updated
