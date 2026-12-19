# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared length and tiling inputs for the V4.1 QLI and sparse MLA kernels."""

from __future__ import annotations

import torch

from xllm_kernel.ops.attention import mla
from xllm_kernel.ops.attention.dsv41.indexer import quant_lightning_indexer_v2_metadata_va


def compressed_lengths(lengths: torch.Tensor, ratio: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    if ratio == 1:
        return lengths, None
    return torch.div(lengths, ratio, rounding_mode="floor"), lengths.remainder(ratio)


def prepare_swa_tiling(
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    cache: torch.Tensor,
    num_heads: int,
    max_query_len: int,
    max_kv_len: int,
    window: int,
    *,
    positions: torch.Tensor | None = None,
    history_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    return mla.sparse_swa_mla_metadata(
        offsets,
        lengths,
        None,
        None,
        num_heads,
        cache.size(-1),
        max_query_len,
        max_kv_len,
        0,
        0,
        0,
        window,
        ori_topk_length=history_lengths,
        ori_topk=positions.size(-1) if positions is not None else 0,
    )


def prepare_compressed_decode_tiling(
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int,
    num_heads: int,
    swa_cache: torch.Tensor,
    index_heads: int,
    index_cache: torch.Tensor,
    topk: int,
    window: int,
    swa_table: torch.Tensor,
    index_table: torch.Tensor,
    committed_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Build both tilings for a target with one verification query per row."""
    committed, residual = compressed_lengths(lengths, ratio)
    index_tiling = quant_lightning_indexer_v2_metadata_va(
        offsets,
        committed,
        residual,
        index_heads,
        index_cache.size(-1),
        topk,
        1,
        index_table.size(1) * index_cache.size(1),
        ratio,
    )
    mla_tiling = mla.sparse_swa_mla_metadata(
        offsets,
        lengths,
        committed,
        residual,
        num_heads,
        swa_cache.size(-1),
        1,
        swa_table.size(1) * swa_cache.size(1),
        committed_capacity,
        topk,
        ratio,
        window,
    )
    return committed, residual, index_tiling, mla_tiling
