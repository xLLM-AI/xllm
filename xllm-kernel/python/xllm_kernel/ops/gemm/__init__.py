# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""SDK-free matrix product contracts and startup-bound public APIs."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

MATMUL_EIN_SUM_CONTRACT = OpContract("matmul_ein_sum", 1, (), False, "bf16_matmul")
MATMUL_EIN_SUM_OUT_CONTRACT = OpContract("matmul_ein_sum_out", 1, ("out",), True, "bf16_matmul")
QUANT_MATMUL_OUT_CONTRACT = OpContract("quant_matmul_out", 1, ("out",), True, "quant_matmul")
QUANT_MATMUL_CONTRACT = OpContract("quant_matmul", 1, (), False, "quant_matmul")
GROUPED_MATMUL_CONTRACT = OpContract("grouped_matmul", 1, (), False, "grouped_matmul")
GROUPED_MATMUL_OUT_CONTRACT = OpContract("grouped_matmul_out", 1, ("output",), True, "grouped_matmul")
PACK_FRACTAL_NZ_CONTRACT = OpContract("pack_fractal_nz", 1, (), False, "pack_fractal_nz")
ROW_PARALLEL_WEIGHT_CONTRACT = OpContract("prepare_row_parallel_weight", 1, (), True, "row_parallel_weight_layout")


def _operation(contract: OpContract, solution: str) -> Operation:
    return Operation(
        contract,
        (
            BackendModule(
                module=f"xllm_kernel.ops.gemm.{solution}",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.{solution}.{contract.operation}",),
            ),
        ),
    )


MATMUL_EIN_SUM_OPERATION = _operation(MATMUL_EIN_SUM_CONTRACT, "ascendc")
MATMUL_EIN_SUM_OUT_OPERATION = _operation(MATMUL_EIN_SUM_OUT_CONTRACT, "ascendc")
QUANT_MATMUL_OUT_OPERATION = _operation(QUANT_MATMUL_OUT_CONTRACT, "ascendc")
QUANT_MATMUL_OPERATION = _operation(QUANT_MATMUL_CONTRACT, "aclnn")
GROUPED_MATMUL_OPERATION = _operation(GROUPED_MATMUL_CONTRACT, "torch")
GROUPED_MATMUL_OUT_OPERATION = _operation(GROUPED_MATMUL_OUT_CONTRACT, "aclnn")
PACK_FRACTAL_NZ_OPERATION = _operation(PACK_FRACTAL_NZ_CONTRACT, "torch")
ROW_PARALLEL_WEIGHT_OPERATION = _operation(ROW_PARALLEL_WEIGHT_CONTRACT, "torch")
OPERATIONS = (
    MATMUL_EIN_SUM_OPERATION,
    MATMUL_EIN_SUM_OUT_OPERATION,
    QUANT_MATMUL_OPERATION,
    QUANT_MATMUL_OUT_OPERATION,
    GROUPED_MATMUL_OPERATION,
    GROUPED_MATMUL_OUT_OPERATION,
    PACK_FRACTAL_NZ_OPERATION,
    ROW_PARALLEL_WEIGHT_OPERATION,
)

__all__ = [
    *(op.contract.operation for op in OPERATIONS),
    "grouped_linear",
    "prepare_quant_weight",
]


@cache
def has_grouped_matmul_out() -> bool:
    """Return whether CANN provides the grouped out kernel on this host."""
    import torch

    from xllm_kernel import _npu_binding  # noqa: F401

    return bool(torch.ops.xllm_kernel.has_grouped_matmul_out())


def matmul_ein_sum(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Contract BF16 NPU [T,H,D] and [H,D,O] into fresh contiguous [T,H,O].

    Dimensions must be nonempty, operands must share a device, and weight must
    be contiguous. Both operands use ND/base format. The kernel reads split
    and narrow views directly when features are contiguous and the head and
    token strides keep rows in order without overlap.
    """
    return MATMUL_EIN_SUM_OPERATION.get_prepared().function(x, weight)


def matmul_ein_sum_out(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Write the same contraction into out and return that exact tensor.

    Out is contiguous ND/base-format BF16 [T,H,O] on the operands' NPU and must
    not overlap either operand. Input and weight remain unchanged; every out
    element is overwritten. Its address stays fixed across capture and replay.
    """
    return MATMUL_EIN_SUM_OUT_OPERATION.get_prepared().function(x, weight, out)


def quant_matmul_out(
    input: torch.Tensor,
    weight: torch.Tensor,
    transpose2: bool,
    scale: torch.Tensor,
    offset: torch.Tensor | None,
    pertoken_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write the quantized product into out and return the same tensor."""
    return QUANT_MATMUL_OUT_OPERATION.get_prepared().function(
        input, weight, transpose2, scale, offset, pertoken_scale, bias, output_dtype, out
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
    """Return a quantized product with weight stored as [N, K] when transpose2 is true."""
    return QUANT_MATMUL_OPERATION.get_prepared().function(
        x1, x2, transpose2, scale, offset, pertoken_scale, bias, output_dtype
    )


def grouped_matmul(
    x: list[torch.Tensor],
    weight: list[torch.Tensor],
    *,
    bias: list[torch.Tensor] | None = None,
    scale: list[torch.Tensor] | None = None,
    per_token_scale: list[torch.Tensor] | None = None,
    split_item: int,
    group_type: int,
    group_list_type: int = 0,
    group_list: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> list[torch.Tensor]:
    """Return TorchNPU grouped products with optional bias and quantization scales."""
    return GROUPED_MATMUL_OPERATION.get_prepared().function(
        x=x,
        weight=weight,
        bias=bias,
        scale=scale,
        per_token_scale=per_token_scale,
        split_item=split_item,
        group_type=group_type,
        group_list_type=group_list_type,
        group_list=group_list,
        output_dtype=output_dtype,
    )


def grouped_matmul_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    per_token_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    split_item: int,
    group_type: int,
    group_list_type: int,
    output: torch.Tensor,
) -> torch.Tensor:
    """Write an [M, K] by [E, K, N] grouped product into contiguous output and return it."""
    return GROUPED_MATMUL_OUT_OPERATION.get_prepared().function(
        x, weight, scale, per_token_scale, group_list, split_item, group_type, group_list_type, output
    )


def pack_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
    """Return weight in fractal-NZ storage with the bytes npu_format_cast writes.

    Weight is an int8, fp16 or bf16 matmul weight in ND storage; its trailing
    two dimensions are padded to the fractal block. Tensor ops and a storage
    copy do the packing, which works in a process that has loaded TileLang.
    With internal formats disabled the base-format tensor is returned.
    """
    return PACK_FRACTAL_NZ_OPERATION.get_prepared().function(weight)


def grouped_linear(hidden: torch.Tensor, weights: list[torch.Tensor]) -> list[torch.Tensor]:
    """Project a shared input into separate contiguous outputs in one launch.

    The input has shape ``[tokens, in_features]``. Weights are transpose
    views in ``[in_features, out_features]`` order.
    Keeping the outputs separate avoids splitting and copying a concatenated
    projection before consumers that require contiguous tensors.
    """
    # Normalize a strided input once rather than once per grouped operand.
    hidden = hidden.contiguous()
    return grouped_matmul([hidden] * len(weights), weights, split_item=0, group_type=-1)


def prepare_row_parallel_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Lay out a row-parallel weight for the NPU matmul kernels.

    The matmul kernels read ``[K, N]`` in the fractal-NZ format, so the
    checkpoint layout is transposed and cast when private formats are enabled.
    Host weights and runtimes without private formats keep the checkpoint
    layout for the ordinary linear path.

    Args:
        weight: Row-parallel weight of shape ``[N, K]``.

    Returns:
        The weight and whether it was transposed to ``[K, N]``.
    """
    if weight.device.type == "cpu":
        return weight, False
    return ROW_PARALLEL_WEIGHT_OPERATION.get_prepared().function(weight)


def prepare_quant_weight(
    weight: torch.Tensor,
) -> torch.Tensor:
    """Pack an INT8 ``[out, in]`` weight for quantized matmul.

    ``torch_npu.npu_quant_matmul`` reads the right-hand operand as ``[K, N]``
    and benefits substantially from the NPU Fractal-NZ layout. Quantized Python
    linear layers use the same layout as the checkpoint before this helper is
    called, so keep the transpose and format conversion together here.  The
    CPU branch is intentionally a plain transpose for unit tests and weight
    loading without an initialized NPU.
    """
    transposed = weight.transpose(0, 1).contiguous()
    if weight.device.type == "cpu":
        return transposed
    return pack_fractal_nz(transposed)
