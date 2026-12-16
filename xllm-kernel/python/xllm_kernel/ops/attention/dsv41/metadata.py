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


def prepare_compressed_decode_tiling(
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int,
    num_heads: int,
    head_dim: int,
    index_heads: int,
    index_head_dim: int,
    topk: int,
    window: int,
    swa_capacity: int,
    index_capacity: int,
    committed_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Build both tilings for a target with one verification query per row."""
    committed, residual = compressed_lengths(lengths, ratio)
    index_tiling = quant_lightning_indexer_v2_metadata_va(
        offsets, committed, residual, index_heads, index_head_dim, topk, 1, index_capacity, ratio
    )
    mla_tiling = mla.sparse_swa_mla_metadata(
        offsets,
        lengths,
        committed,
        residual,
        num_heads,
        head_dim,
        1,
        swa_capacity,
        committed_capacity,
        topk,
        ratio,
        window,
    )
    return committed, residual, index_tiling, mla_tiling
