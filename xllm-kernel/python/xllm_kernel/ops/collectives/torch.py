# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Torch distributed all-to-all and fused TorchNPU matmul collectives."""

from __future__ import annotations

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch.distributed as dist
    import torch_npu
    from torch.distributed import ProcessGroup

    from xllm_kernel.ops.collectives import ALL_TO_ALL_SINGLE, MATMUL_OPERATIONS

    _SYMBOLS = ("npu_mm_reduce_scatter_base", "npu_mm_all_reduce_base", "npu_all_gather_base_mm")

    for operation, symbol in zip(MATMUL_OPERATIONS, _SYMBOLS, strict=True):
        function = getattr(torch_npu, symbol, None)
        if function is not None:
            register_kernel(
                name=f"npu.torch.{operation.contract.operation}",
                platform=PlatformEnum.NPU,
                execution_modes=("eager", "aclgraph"),
                input_domain="ND FP16/BF16 or scaled INT8 operands and an HCCL communicator name.",
                solution="torch",
                binding="torch_npu",
                contract=operation.contract,
            )(function)

    @register_kernel(
        name=ALL_TO_ALL_SINGLE.implementations[0],
        contract=ALL_TO_ALL_SINGLE.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Contiguous NPU buffers with fixed or variable row counts and a caller-owned process group.",
        solution="torch",
        binding="torch",
    )
    def all_to_all_single_(
        output: torch.Tensor,
        input: torch.Tensor,
        group: ProcessGroup,
        *,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        if input_split_sizes is None or (all(input_split_sizes) and all(output_split_sizes)):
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
