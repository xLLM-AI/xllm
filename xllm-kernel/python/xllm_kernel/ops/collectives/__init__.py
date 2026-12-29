# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Collectives using a caller-owned communicator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch
    from torch.distributed import ProcessGroup

OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module=f"xllm_kernel.ops.collectives.{provider}",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.{provider}.{name}",),
            ),
        ),
        include_by_default=name not in {"matmul_all_reduce", "all_gather_matmul", "all_to_all_single"},
    )
    for name, mutates, provider in (
        ("all_reduce", ("x",), "hccl"),
        ("all_gather", ("output",), "hccl"),
        ("reduce_scatter", ("output",), "hccl"),
        ("matmul_reduce_scatter", (), "torch"),
        ("matmul_all_reduce", (), "torch"),
        ("all_gather_matmul", (), "torch"),
        ("all_to_all_single", ("output",), "torch"),
    )
)
(
    _ALL_REDUCE,
    _ALL_GATHER,
    _REDUCE_SCATTER,
    _MATMUL_REDUCE_SCATTER,
    _MATMUL_ALL_REDUCE,
    _ALL_GATHER_MATMUL,
    ALL_TO_ALL_SINGLE,
) = OPERATIONS
MATMUL_OPERATIONS = (_MATMUL_REDUCE_SCATTER, _MATMUL_ALL_REDUCE, _ALL_GATHER_MATMUL)
HCCL_BINDINGS = (_ALL_REDUCE, _ALL_GATHER, _REDUCE_SCATTER)
HCCL_OPERATIONS = tuple(operation.contract.operation for operation in HCCL_BINDINGS)


def all_reduce(x: torch.Tensor, comm: int) -> None:
    """Sum in place on the current stream."""
    _ALL_REDUCE.get_prepared().function(x, comm)


def all_gather(input: torch.Tensor, output: torch.Tensor, comm: int) -> None:
    """Gather equal blocks into caller-owned storage in rank order on the current stream."""
    _ALL_GATHER.get_prepared().function(input, output, comm)


def reduce_scatter(input: torch.Tensor, output: torch.Tensor, comm: int) -> None:
    """Sum rank-ordered blocks and scatter into caller-owned storage on the current stream."""
    _REDUCE_SCATTER.get_prepared().function(input, output, comm)


def all_to_all_single_(
    output: torch.Tensor,
    input: torch.Tensor,
    group: ProcessGroup,
    *,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
) -> None:
    """Exchange rows using the caller's process group and output storage."""
    world_size = group.size()
    if (output_split_sizes is None) != (input_split_sizes is None):
        raise ValueError("output_split_sizes and input_split_sizes must be provided together")
    if output.device != input.device or output.dtype != input.dtype:
        raise ValueError("collective buffers must have the same device and dtype")
    if not output.is_contiguous() or not input.is_contiguous():
        raise ValueError("collective buffers must be contiguous")
    if output_split_sizes is None:
        if input.ndim == 0 or output.shape != input.shape or input.shape[0] % world_size:
            raise ValueError(
                f"all-to-all requires equal shapes and a divisible first dimension, "
                f"got input={tuple(input.shape)}, output={tuple(output.shape)}, world_size={world_size}"
            )
    else:
        if input.ndim == 0 or output.ndim != input.ndim or output.shape[1:] != input.shape[1:]:
            raise ValueError(
                f"all-to-all requires matching trailing dimensions, "
                f"got input={tuple(input.shape)}, output={tuple(output.shape)}"
            )
        if len(output_split_sizes) != world_size or len(input_split_sizes) != world_size:
            raise ValueError(
                f"all-to-all split sizes must cover all {world_size} ranks, "
                f"got input={len(input_split_sizes)}, output={len(output_split_sizes)}"
            )
        if any(count < 0 for count in output_split_sizes) or any(count < 0 for count in input_split_sizes):
            raise ValueError("all-to-all split sizes must be non-negative")
        if sum(input_split_sizes) != input.shape[0]:
            raise ValueError(f"input split sizes sum to {sum(input_split_sizes)} but input has {input.shape[0]} rows")
        if sum(output_split_sizes) != output.shape[0]:
            raise ValueError(
                f"output split sizes sum to {sum(output_split_sizes)} but output has {output.shape[0]} rows"
            )

    if input.device.type == "npu":
        exchange = ALL_TO_ALL_SINGLE.get_prepared().function
    else:
        from torch.distributed import all_to_all_single as exchange

    exchange(output, input, group=group, output_split_sizes=output_split_sizes, input_split_sizes=input_split_sizes)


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
