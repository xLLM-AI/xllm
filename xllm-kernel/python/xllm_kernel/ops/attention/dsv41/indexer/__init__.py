# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged INT8 QLI with candidate-block selection and reuse on Ascend A3."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.ops.attention.dsv41 import _INDEXER, _INDEXER_METADATA, _INDEXER_V3, _SPARSE_INDEXER_METADATA

if TYPE_CHECKING:
    import torch


def quant_lightning_indexer_v2_metadata_va(
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    query_heads: int,
    head_dim: int,
    topk: int,
    max_query_len: int,
    max_committed_len: int,
    compression_ratio: int,
) -> torch.Tensor:
    return _INDEXER_METADATA.get_prepared().function(
        query_offsets,
        committed_lengths,
        residual_lengths,
        query_heads,
        head_dim,
        topk,
        max_query_len,
        max_committed_len,
        compression_ratio,
    )


def quant_lightning_indexer_v2_va(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    block_table: torch.Tensor,
    metadata: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    topk: int,
    max_query_len: int,
    compression_ratio: int,
    candidate_mode: int,
    candidate_count: int,
    candidate_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _INDEXER.get_prepared().function(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        query_offsets,
        committed_lengths,
        residual_lengths,
        block_table,
        metadata,
        candidate_blocks,
        topk,
        max_query_len,
        compression_ratio,
        candidate_mode,
        candidate_count,
        candidate_block_size,
    )


def quant_sparse_lightning_indexer_metadata(
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    candidate_lengths: torch.Tensor,
    query_heads: int,
    head_dim: int,
    topk: int,
    max_query_len: int,
    max_committed_len: int,
    compression_ratio: int,
) -> torch.Tensor:
    return _SPARSE_INDEXER_METADATA.get_prepared().function(
        query_offsets,
        committed_lengths,
        residual_lengths,
        candidate_lengths,
        query_heads,
        head_dim,
        topk,
        max_query_len,
        max_committed_len,
        compression_ratio,
    )


def quant_lightning_indexer_v3(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    block_table: torch.Tensor,
    metadata: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_lengths: torch.Tensor | None,
    topk: int,
    max_query_len: int,
    compression_ratio: int,
    candidate_mode: int,
    candidate_count: int,
    candidate_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return selected tokens, source candidate blocks and their device-resident counts."""
    return _INDEXER_V3.get_prepared().function(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        query_offsets,
        committed_lengths,
        residual_lengths,
        block_table,
        metadata,
        candidate_blocks,
        candidate_lengths,
        topk,
        max_query_len,
        compression_ratio,
        candidate_mode,
        candidate_count,
        candidate_block_size,
    )
