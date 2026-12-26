# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared length and tiling inputs for the V4.1 QLI and sparse MLA kernels."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch

from xllm_kernel.ops.attention.dsv41 import _INDEXER_METADATA, _INDEXER_V3, _SPARSE_INDEXER_METADATA

if TYPE_CHECKING:
    from collections.abc import Sequence

# quant_lightning_indexer_v2_va_tiling.h caps 64-block multiples at this value.
CANDIDATE_TOPK_BLOCKS_FIX = 2048


class CompressedAttentionMetadata:
    def __init__(
        self, offsets: torch.Tensor, lengths: torch.Tensor, host_offsets: Sequence[int], ratio: int, topk: int
    ) -> None:
        self.offsets = offsets
        self.ratio = ratio
        self.topk = topk
        self.host_offsets = host_offsets if len(host_offsets) > 1 else ()
        self.committed = lengths if ratio == 1 else torch.div(lengths, ratio, rounding_mode="floor")
        self.residual = None if ratio == 1 else lengths.remainder(ratio)
        self._tiling: dict[bool, torch.Tensor] = {}
        self.mla_tiling: torch.Tensor | None = None

    def record_stream(self, stream: torch.Stream) -> None:
        for tensor in (self.committed, self.residual, self.mla_tiling, *self._tiling.values()):
            if tensor is not None:
                tensor.record_stream(stream)

    def indexer_tiling(
        self, heads: int, key: torch.Tensor, table: torch.Tensor, counts: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        cu_q = self.host_offsets
        max_q = cu_q.step if isinstance(cu_q, range) else max((b - a for a, b in pairwise(cu_q)), default=0)
        sparse = counts is not None
        if sparse not in self._tiling:
            op = _SPARSE_INDEXER_METADATA if sparse else _INDEXER_METADATA
            args: tuple[torch.Tensor | None, ...] = (self.offsets, self.committed, self.residual)
            if counts is not None:
                args = (*args, counts)
            capacity = table.size(1) * key.size(1)
            self._tiling[sparse] = op.get_prepared().function(
                *args, heads, key.size(-1), self.topk, max_q, capacity, self.ratio
            )
        return self._tiling[sparse], max_q


def quant_lightning_indexer_v3(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    block_table: torch.Tensor,
    metadata: CompressedAttentionMetadata,
    candidates: tuple[torch.Tensor, torch.Tensor] | None,
    candidate_block_size: int,
    source_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return selected tokens, source candidate blocks and their device-resident counts."""
    candidate_blocks, candidate_lengths = candidates if candidates is not None else (None, None)
    tiling, max_q = metadata.indexer_tiling(query.size(1), key, block_table, candidate_lengths)
    if candidate_blocks is not None:
        candidate_mode, candidate_count = 2, candidate_blocks.size(-1)
    elif source_count is not None:
        candidate_mode, candidate_count = 1, source_count
    else:
        candidate_mode, candidate_count = 3, CANDIDATE_TOPK_BLOCKS_FIX
    result = _INDEXER_V3.get_prepared().function(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        metadata.offsets,
        metadata.committed,
        metadata.residual,
        block_table,
        tiling,
        candidate_blocks,
        candidate_lengths,
        metadata.topk,
        max_q,
        metadata.ratio,
        candidate_mode,
        candidate_count,
        candidate_block_size,
    )
    return cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", result)
