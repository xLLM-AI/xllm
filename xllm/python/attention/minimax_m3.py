# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Kernel adapter for MiniMax-M3 paged sparse attention."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata, LayerCache
    from xllm.python.model_executor.forward_context import ForwardContext


def prepare_minimax_m3_attention(cache: LayerCache, num_q_heads: int, scale: float) -> None:
    """Warm the schedules shared by sparse layers using a bound layer's page layout."""
    from xllm_kernel.ops.attention.msa import prepare_minimax_m3_sparse_attention

    if cache.key is None or cache.value is None or cache.index is None:
        raise ValueError("MiniMax-M3 requires bound K/V and Index K pages")
    prepare_minimax_m3_sparse_attention(cache.key, cache.value, cache.index, num_q_heads, scale)


class _PageBatch(NamedTuple):
    table: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor


def _query_offsets(metadata: AttentionMetadata, device: torch.device, num_requests: int) -> torch.Tensor:
    offsets = metadata.q_cu_seq_lens
    if offsets is None:
        lengths = metadata.q_seq_lens
        if lengths is None:
            raise ValueError("MiniMax-M3 requires query lengths or cumulative query offsets")
        offsets = lengths.to(device=device).cumsum(0, dtype=torch.int32)
    else:
        offsets = offsets.to(device=device, dtype=torch.int32)
    if offsets.numel() == num_requests:
        offsets = torch.cat((offsets.new_zeros(1), offsets))
    if offsets.numel() != num_requests + 1:
        raise ValueError("MiniMax-M3 query offsets must cover all live requests")
    return offsets.contiguous()


def _page_batch(context: ForwardContext, device: torch.device) -> _PageBatch:
    cached = context.layer_shared_cache.get(_PageBatch)
    if isinstance(cached, _PageBatch):
        return cached

    metadata = context.metadata
    table = metadata.block_table
    lengths = metadata.kv_seq_lens
    if table is None or lengths is None:
        raise ValueError("MiniMax-M3 requires paged block tables and KV lengths")
    batch = _PageBatch(
        table.to(device=device, dtype=torch.int32).contiguous(),
        _query_offsets(metadata, device, lengths.numel()),
        lengths.to(device=device, dtype=torch.int32).contiguous(),
    )
    context.layer_shared_cache[_PageBatch] = batch
    return batch


class MiniMaxM3SparseAttention:
    """Share page metadata within a forward. Each layer chooses its own pages."""

    def __init__(self) -> None:
        from xllm_kernel.ops.attention.msa import MINIMAX_M3_SPARSE_ATTENTION

        binding = MINIMAX_M3_SPARSE_ATTENTION.prepared
        if binding is None:
            raise RuntimeError("MiniMax-M3 sparse attention requires Ascend A3 with TileLang enabled")
        self._attention = binding.function

    def forward(
        self,
        query: torch.Tensor,
        index_query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_cache: torch.Tensor,
        context: ForwardContext,
        scale: float,
    ) -> torch.Tensor:
        batch = _page_batch(context, query.device)
        return self._attention(
            query, index_query, key_cache, value_cache, index_cache, batch.table, batch.offsets, batch.lengths, scale
        )
