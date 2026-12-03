# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind allocating and caller-owned NPU grouped products."""

import torch
import torch_npu

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.gemm import (
    GROUPED_MATMUL_CONTRACT,
    GROUPED_MATMUL_OUT_CONTRACT,
    PACK_FRACTAL_NZ_CONTRACT,
)
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

HAS_GROUPED_MATMUL_OUT = torch.ops.xllm_kernel.has_grouped_matmul_out()

register_kernel(
    name="npu.torch.grouped_matmul",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="TorchNPU grouped GEMM with tensor group metadata or separate projections.",
    solution="torch",
    binding="torch_npu",
    contract=GROUPED_MATMUL_CONTRACT,
)(torch.ops.npu.npu_grouped_matmul)

if HAS_GROUPED_MATMUL_OUT:
    register_kernel(
        name="npu.aclnn.grouped_matmul_out",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Quantized grouped GEMM into caller-owned contiguous NPU storage.",
        solution="aclnn",
        binding="aclnn",
        contract=GROUPED_MATMUL_OUT_CONTRACT,
    )(torch.ops.xllm_kernel.grouped_matmul_out.default)


_FRACTAL_NZ = 29
# Columns of one fractal block: 32 bytes of the weight's dtype.
_COLUMN_BLOCK = {torch.int8: 32, torch.float16: 16, torch.bfloat16: 16}


# npu_format_cast reaches TransData through aclops, which breaks on TileLang's tvm.
def _pack_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
    if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"enable":
        return weight
    *batch, rows, columns = weight.shape
    column_block = _COLUMN_BLOCK[weight.dtype]
    row_padding, column_padding = -rows % 16, -columns % column_block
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


register_kernel(
    name="npu.torch.pack_fractal_nz",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Matmul weights in ND storage, int8, fp16 or bf16, padded to the fractal block.",
    solution="torch",
    binding="torch_npu",
    contract=PACK_FRACTAL_NZ_CONTRACT,
)(_pack_fractal_nz)
