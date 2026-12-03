# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged original and compressed KV attention for DeepSeek V4.1 on Ascend A3."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.ops.attention.dsv41 import _SPARSE_FLASH_MLA, _SPARSE_FLASH_MLA_METADATA

if TYPE_CHECKING:
    import torch


def sparse_flash_mla_metadata(
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    seqused_cmp_kv: torch.Tensor | None,
    cmp_residual_kv: torch.Tensor | None,
    num_heads_q: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    max_seqlen_cmp_kv: int,
    cmp_topk: int,
    cmp_ratio: int,
    window_size: int,
    ori_topk_length: torch.Tensor | None = None,
    ori_topk: int = 0,
) -> torch.Tensor:
    """Generate device tiling from the lengths and optional sparse SWA selection."""
    return _SPARSE_FLASH_MLA_METADATA.get_prepared().function(
        cu_seqlens_q,
        seqused_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        num_heads_q,
        head_dim,
        max_seqlen_q,
        max_seqlen_kv,
        max_seqlen_cmp_kv,
        cmp_topk,
        cmp_ratio,
        window_size,
        ori_topk_length,
        ori_topk,
    )


def sparse_flash_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    cmp_kv: torch.Tensor | None,
    cmp_block_table: torch.Tensor | None,
    cmp_indices: torch.Tensor | None,
    seqused_cmp_kv: torch.Tensor | None,
    cmp_residual_kv: torch.Tensor | None,
    sinks: torch.Tensor | None,
    metadata: torch.Tensor,
    softmax_scale: float,
    cmp_ratio: int,
    window_size: int,
    ori_sparse_indices: torch.Tensor | None = None,
    ori_topk_length: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend over the sliding window and selected compressed KV tokens."""
    return _SPARSE_FLASH_MLA.get_prepared().function(
        q,
        kv,
        block_table,
        cu_seqlens_q,
        seqused_kv,
        cmp_kv,
        cmp_block_table,
        cmp_indices,
        seqused_cmp_kv,
        cmp_residual_kv,
        sinks,
        metadata,
        softmax_scale,
        cmp_ratio,
        window_size,
        ori_sparse_indices,
        ori_topk_length,
    )
