# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Sparse attention over KV entries selected by the DSA indexer."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

ASCENDC_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, aliases, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsa.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{name}",),
            ),
        ),
    )
    for name, mutates, aliases in (("sparse_flash_attention_lse", (), False),)
)
(SPARSE_FLASH_ATTENTION_LSE,) = ASCENDC_OPERATIONS

SFA_DCP_REMAP_TOPK = 2048
SFA_DCP_REMAP_MAX_TOKENS = 256
SFA_DCP_REMAP_OUT_CONTRACT = OpContract("sfa_dcp_remap_out", 1, ("out", "idx_scratch"), True, "stable_sparse_remap")
SFA_DCP_REMAP_OUT_OPERATION = Operation(
    SFA_DCP_REMAP_OUT_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.attention.dsa.tilelang",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "tilelang", "triton"),
            implementations=("npu.tilelang.sfa_dcp_remap_out",),
        ),
    ),
)

OPERATIONS = (*ASCENDC_OPERATIONS, SFA_DCP_REMAP_OUT_OPERATION)


def public_modules() -> tuple[ModuleType, ...]:
    from xllm_kernel.ops.attention.dsa import npu

    return (npu,)


def has_sfa_dcp_remap_out() -> bool:
    """Return whether the worker prepared the fused DCP index remap."""
    return SFA_DCP_REMAP_OUT_OPERATION.prepared is not None


def sfa_dcp_remap_out(
    topk_indices: torch.Tensor,
    physical_block_size: int,
    shard_size: int,
    shard_rank: int,
    out: torch.Tensor,
    idx_scratch: torch.Tensor,
) -> torch.Tensor:
    """Compact this rank's local offsets in index order and pad the tail with -1."""
    return SFA_DCP_REMAP_OUT_OPERATION.get_prepared().function(
        topk_indices, physical_block_size, shard_size, shard_rank, out, idx_scratch
    )
