# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""TorchNPU grouped GEMM and weight layout preparation."""

from __future__ import annotations

import math

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch_npu

    from xllm_kernel.ops.gemm import GROUPED_MATMUL_CONTRACT, PACK_FRACTAL_NZ_CONTRACT, ROW_PARALLEL_WEIGHT_CONTRACT

    register_kernel(
        name="npu.torch.grouped_matmul",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="TorchNPU grouped GEMM with tensor group metadata or separate projections.",
        solution="torch",
        binding="torch_npu",
        contract=GROUPED_MATMUL_CONTRACT,
    )(torch.ops.npu.npu_grouped_matmul)

    _FRACTAL_NZ = 29
    # Columns of one fractal block: 32 bytes of the weight's dtype.
    _COLUMN_BLOCK = {torch.int8: 32, torch.float16: 16, torch.bfloat16: 16}

    def _internal_format_enabled() -> bool:
        return torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"

    # npu_format_cast reaches TransData through aclops, which breaks on TileLang's tvm.
    def _pack_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
        *batch, rows, columns = weight.shape
        column_block = _COLUMN_BLOCK[weight.dtype]
        row_padding, column_padding = -rows % 16, -columns % column_block
        # copy_memory_ truncates the physical byte count to signed int32.
        elements = math.prod(batch) * (rows + row_padding) * (columns + column_padding)
        if elements * weight.element_size() > torch.iinfo(torch.int32).max:
            result: torch.Tensor = torch.ops.npu.npu_format_cast(weight, _FRACTAL_NZ)
            return result
        if row_padding or column_padding:
            weight = torch.nn.functional.pad(weight, (0, column_padding, 0, row_padding))
        rank = len(batch)
        blocks = weight.reshape(
            *batch, (rows + row_padding) // 16, 16, (columns + column_padding) // column_block, column_block
        )
        packed = blocks.permute(*range(rank), rank + 2, rank, rank + 1, rank + 3).contiguous()
        output = torch_npu.empty_with_format(
            (*batch, rows, columns), dtype=weight.dtype, device=weight.device, acl_format=_FRACTAL_NZ
        )
        return torch_npu.copy_memory_(output, packed)

    @register_kernel(
        name="npu.torch.pack_fractal_nz",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Matmul weights in ND storage, int8, fp16 or bf16, padded to the fractal block.",
        solution="torch",
        binding="torch_npu",
        contract=PACK_FRACTAL_NZ_CONTRACT,
    )
    def pack_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
        if not _internal_format_enabled():
            return weight
        return _pack_fractal_nz(weight)

    @register_kernel(
        name="npu.torch.prepare_row_parallel_weight",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="A row-parallel checkpoint weight in [out_features, in_features] order.",
        solution="torch",
        binding="torch_npu",
        contract=ROW_PARALLEL_WEIGHT_CONTRACT,
    )
    def prepare_row_parallel_weight(weight: torch.Tensor) -> tuple[torch.Tensor, bool]:
        # Avoid the transpose when the runtime would discard the requested NZ format.
        if not _internal_format_enabled():
            return weight, False
        return _pack_fractal_nz(weight.transpose(0, 1).contiguous()), True
