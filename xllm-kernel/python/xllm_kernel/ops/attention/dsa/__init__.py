# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Sparse attention over KV entries selected by the DSA indexer."""

from __future__ import annotations

from sys import maxsize as INT64_MAX
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

SPARSE_FLASH_ATTENTION_LSE = Operation(
    OpContract("sparse_flash_attention_lse", 1, (), False, "sparse_flash_attention_lse"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.dsa.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.sparse_flash_attention_lse",),
        ),
    ),
)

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

OPERATIONS = (SPARSE_FLASH_ATTENTION_LSE, SFA_DCP_REMAP_OUT_OPERATION)


def has_sfa_dcp_remap_out() -> bool:
    """Return whether the worker prepared the fused DCP index remap."""
    return SFA_DCP_REMAP_OUT_OPERATION.prepared is not None


def sparse_flash_attention_lse(
    q: torch.Tensor,
    kv: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor | None,
    actual_seq_lengths_query: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    scale_value: float,
    *,
    is_causal: bool = True,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the packaged RoPE sparse attention and return optional softmax statistics."""
    return SPARSE_FLASH_ATTENTION_LSE.get_prepared().function(
        q,
        kv,
        kv,
        sparse_indices,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
        scale_value,
        1,
        "TND",
        "PA_BSND",
        3 if is_causal else 0,
        INT64_MAX,
        INT64_MAX,
        2,
        return_softmax_lse,
    )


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
