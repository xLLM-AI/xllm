# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Fixed and variable size all-to-all with a caller-owned process group."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


def all_to_all_single_(
    output: torch.Tensor,
    input: torch.Tensor,
    group: ProcessGroup,
    *,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
) -> None:
    """Backend all-to-all exchanging fixed or variable first-dimension rows."""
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
        dist.all_to_all_single(output, input, group=group)
        return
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
        raise ValueError(f"output split sizes sum to {sum(output_split_sizes)} but output has {output.shape[0]} rows")
    if all(input_split_sizes) and all(output_split_sizes) or input.device.type != "npu":
        dist.all_to_all_single(
            output, input, output_split_sizes=output_split_sizes, input_split_sizes=input_split_sizes, group=group
        )
        return
    # The HCCL device unfold implementation rejects an empty offset map, so
    # every zero edge gets one transport-only row that is discarded on receive.
    transport_input = [max(1, count) for count in input_split_sizes]
    if any(count == 0 for count in input_split_sizes):
        pieces = []
        offset = 0
        for count in input_split_sizes:
            pieces.append(input[offset : offset + count] if count else input.new_zeros((1, *input.shape[1:])))
            offset += count
        input = torch.cat(pieces, dim=0)
    if all(output_split_sizes):
        dist.all_to_all_single(
            output, input, output_split_sizes=output_split_sizes, input_split_sizes=transport_input, group=group
        )
        return
    transport_output = [max(1, count) for count in output_split_sizes]
    padded = input.new_empty((sum(transport_output), *input.shape[1:]))
    dist.all_to_all_single(
        padded, input, output_split_sizes=transport_output, input_split_sizes=transport_input, group=group
    )
    valid = []
    offset = 0
    for count in output_split_sizes:
        valid.append(padded[offset : offset + count])
        offset += max(1, count)
    torch.cat(valid, dim=0, out=output)
