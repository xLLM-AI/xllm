# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Collectives using a caller-owned communicator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module=f"xllm_kernel.ops.collectives.{'hccl' if provider == 'hccl' else 'npu'}",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.{provider}.{name}",),
            ),
        ),
        include_by_default=name not in {"matmul_all_reduce", "all_gather_matmul"},
    )
    for name, mutates, provider in (
        ("all_reduce", ("x",), "hccl"),
        ("all_gather", ("output",), "hccl"),
        ("reduce_scatter", ("output",), "hccl"),
        ("matmul_reduce_scatter", (), "torch"),
        ("matmul_all_reduce", (), "torch"),
        ("all_gather_matmul", (), "torch"),
    )
)
_ALL_REDUCE, _ALL_GATHER, _REDUCE_SCATTER, _MATMUL_REDUCE_SCATTER, _MATMUL_ALL_REDUCE, _ALL_GATHER_MATMUL = OPERATIONS
HCCL_OPERATIONS = tuple(operation.contract.operation for operation in OPERATIONS[:3])


def all_reduce(x: torch.Tensor, comm: int) -> None:
    """Sum in place on the current stream."""
    _ALL_REDUCE.get_prepared().function(x, comm)


def all_gather(input: torch.Tensor, output: torch.Tensor, comm: int) -> None:
    """Gather equal blocks into caller-owned storage in rank order on the current stream."""
    _ALL_GATHER.get_prepared().function(input, output, comm)


def reduce_scatter(input: torch.Tensor, output: torch.Tensor, comm: int) -> None:
    """Sum rank-ordered blocks and scatter into caller-owned storage on the current stream."""
    _REDUCE_SCATTER.get_prepared().function(input, output, comm)


def has_matmul_reduce_scatter() -> bool:
    """Return whether TorchNPU exposes the fused matmul and reduce scatter."""
    import torch_npu

    return hasattr(torch_npu, "npu_mm_reduce_scatter_base")


def has_matmul_all_reduce() -> bool:
    """Return whether TorchNPU exposes the fused matmul and all-reduce."""
    import torch_npu

    return hasattr(torch_npu, "npu_mm_all_reduce_base")


def matmul_all_reduce(input: torch.Tensor, weight: torch.Tensor, hcom: str) -> torch.Tensor:
    """Fuse matmul and SUM all-reduce with a caller-owned communicator."""
    return _MATMUL_ALL_REDUCE.get_prepared().function(input, weight, hcom)


def matmul_reduce_scatter(
    input: torch.Tensor, weight: torch.Tensor, hcom: str, world_size: int, comm_mode: str | None
) -> torch.Tensor:
    """Fuse matmul and SUM reduce scatter, preserving a transposed ND weight view."""
    return _MATMUL_REDUCE_SCATTER.get_prepared().function(
        input, weight, hcom, world_size, reduce_op="sum", comm_mode=comm_mode
    )


def has_all_gather_matmul() -> bool:
    """Return whether TorchNPU exposes fused token gathering and projection."""
    import torch_npu

    return hasattr(torch_npu, "npu_all_gather_base_mm")


def all_gather_matmul(input: torch.Tensor, weight: torch.Tensor, hcom: str, world_size: int) -> torch.Tensor:
    """Gather equal token shards in rank order and project without returning the gathered input."""
    output, _ = _ALL_GATHER_MATMUL.get_prepared().function(input, weight, hcom, world_size, gather_output=False)
    return output


def has_w8a8_matmul_collectives() -> bool:
    """Older TorchNPU builds expose the BF16 ops without scale arguments."""
    import torch

    required = {"x1_scale", "x2_scale", "output_dtype", "comm_mode"}
    for name in ("npu_all_gather_base_mm", "npu_mm_reduce_scatter_base"):
        op = getattr(torch.ops.npu, name, None)
        if op is None or not required.issubset(arg.name for arg in op.default._schema.arguments):
            return False
    return True


def w8a8_matmul_collective(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    hcom: str,
    world_size: int,
    *,
    gather: bool,
) -> torch.Tensor:
    """Gather tokens before projection or sum and scatter projected rows using AIV."""
    import torch

    options = dict(
        x1_scale=input_scale.view(-1, 1),
        x2_scale=weight_scale.view(1, -1),
        comm_mode="aiv",
        output_dtype=torch.bfloat16,
    )
    if gather:
        output, _ = _ALL_GATHER_MATMUL.get_prepared().function(
            input, weight, hcom, world_size, gather_output=True, **options
        )
        return output
    return _MATMUL_REDUCE_SCATTER.get_prepared().function(input, weight, hcom, world_size, **options)
