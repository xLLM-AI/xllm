# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Pack and merge attention results for decode context parallelism."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, (output,), True, mode),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dcp.triton",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "triton"),
                implementations=(f"npu.triton.{name}",),
            ),
        ),
        include_by_default=False,
    )
    for name, output, mode in (
        ("pack_dcp_output_lse", "send", "lossless_fp32_lse_pack"),
        ("fused_dcp_lse_combine", "output", "fp32_lse_merge"),
    )
)
PACK, COMBINE = OPERATIONS


def _lse_pack_dim(output_dtype: torch.dtype) -> int:
    import torch

    if output_dtype in (torch.bfloat16, torch.float16):
        return 4
    if output_dtype == torch.float32:
        return 1
    raise TypeError(f"DCP packed A2A supports bfloat16, float16, or float32 output, got {output_dtype}.")


def packed_send_shape(output: torch.Tensor, dcp_size: int) -> tuple[int, int, int, int]:
    tokens, heads, dim = output.shape
    if dcp_size <= 0 or heads % dcp_size:
        raise ValueError(f"DCP size {dcp_size} must divide {heads} heads")
    return dcp_size, heads // dcp_size, tokens, dim + _lse_pack_dim(output.dtype)


def pack_dcp_output_lse(
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    send: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack strided attention output and FP32 LSE into one HCCL payload."""
    return PACK.get_prepared().function(output, softmax_lse, dcp_size, send)


def fused_dcp_lse_combine(
    recv: torch.Tensor,
    output: torch.Tensor | None = None,
    *,
    local_output: torch.Tensor | None = None,
    local_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge all partitions and an optional local attention contribution."""
    return COMBINE.get_prepared().function(recv, output, local_output=local_output, local_lse=local_lse)
