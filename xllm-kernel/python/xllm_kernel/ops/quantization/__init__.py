# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Static and dynamic quantization contracts and startup-bound APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch


def _operation(name: str) -> Operation:
    return Operation(
        OpContract(name, 1, (), False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.quantization.npu",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.aclnn.{name}",),
            ),
        ),
    )


QUANTIZE_PER_TENSOR_OPERATION = _operation("quantize_per_tensor")
DYNAMIC_QUANT_OPERATION = _operation("dynamic_quant")
QUANTIZE_QUERY_FP8_CONTRACT = OpContract("quantize_query_fp8", 1, (), False, "static_fp8_e4m3")
QUANTIZE_QUERY_FP8_OPERATION = Operation(
    QUANTIZE_QUERY_FP8_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.quantization._triton.query_quantization",
            platform=PlatformEnum.CUDA,
            requires=("torch", "triton"),
            implementations=("cuda.triton.quantize_query_fp8",),
        ),
    ),
    include_by_default=False,
)
MXFP_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, (), False, "mxfp8_e4m3_ue8m0"),
        (
            BackendModule(
                module="xllm_kernel.ops.quantization.torch",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.torch.{name}",),
            ),
        ),
        include_by_default=False,
    )
    for name in ("dynamic_mx_quant", "quant_matmul_mx", "swiglu_mx_quant", "grouped_matmul_mx")
)
_DYNAMIC_MX_QUANT, _QUANT_MATMUL_MX, _SWIGLU_MX_QUANT, _GROUPED_MATMUL_MX = MXFP_OPERATIONS
OPERATIONS = (QUANTIZE_PER_TENSOR_OPERATION, DYNAMIC_QUANT_OPERATION, QUANTIZE_QUERY_FP8_OPERATION, *MXFP_OPERATIONS)


def quantize_per_tensor(
    value: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    dtype: torch.dtype,
    axis: int,
) -> torch.Tensor:
    """Quantize using explicit scale and zero point along the given axis.

    QInt8, QUInt8 and QInt32 use plain INT8, UINT8 and INT32 storage.
    QUInt4x2 packs eight values per INT32 word along the last dimension.
    """
    return QUANTIZE_PER_TENSOR_OPERATION.get_prepared().function(value, scales, zero_points, dtype, axis)


def dynamic_quant(
    value: torch.Tensor,
    smooth_scales: torch.Tensor | None = None,
    group_index: torch.Tensor | None = None,
    dst_type: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return quantized values and one FP32 scale per row.

    The default output is INT8. QUInt4x2 packs eight values per INT32 word.
    Optional smooth scales and group boundaries are passed to the quantizer.
    """
    return DYNAMIC_QUANT_OPERATION.get_prepared().function(value, smooth_scales, group_index, dst_type)


def quantize_query_fp8(query: torch.Tensor, scale: float) -> torch.Tensor:
    """Return a fresh contiguous E4M3FN tensor with the same [T,H,D] shape.

    Strided BF16/FP16 input is divided in FP32 by a fixed positive scale and
    clamped to [-448, 448] before the cast. Empty inputs retain their shape.
    """
    return QUANTIZE_QUERY_FP8_OPERATION.get_prepared().function(query, scale)


def dynamic_mx_quant(value: torch.Tensor, *, scale_alg: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 activations and grouped UE8M0 scale bytes."""
    return _DYNAMIC_MX_QUANT.get_prepared().function(value, scale_alg=scale_alg)


def quant_matmul_mx(
    x_quant: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    x_scale: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Multiply MXFP8 activations and weights, defaulting to BF16 output."""
    return _QUANT_MATMUL_MX.get_prepared().function(x_quant, weight, scale, x_scale, output_dtype)


def has_mxfp8() -> bool:
    """Check the scale dtype required by the A5 MXFP8 matmuls."""
    import torch_npu

    return getattr(torch_npu, "float8_e8m0fnu", None) is not None


def swiglu_mx_quant(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SwiGLU activations as E4M3 codes and packed UE8M0 scale bytes."""
    return _SWIGLU_MX_QUANT.get_prepared().function(gate_up)


def grouped_matmul_mx(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    groups: torch.Tensor,
    activation_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply expert groups with cumulative boundaries and optional prequantized inputs."""
    if activation_scale is None:
        x, activation_scale = dynamic_mx_quant(x)
    return _GROUPED_MATMUL_MX.get_prepared().function(x, weight, scale, groups, activation_scale)
