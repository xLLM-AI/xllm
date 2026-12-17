# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Normalize dense DCP attention inputs and update entry-owned metadata."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from xllm.python.attention.dense_dcp_metadata import DenseDcpMetadata
from xllm.python.attention.kv_shard_layout import KVShardLayout

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata, LayerCache
    from xllm.python.model_executor.input_batch import InputBatch


class DenseDcpMetadataBuilder:
    metadata_type = DenseDcpMetadata

    def __init__(self, dcp_size: int, dcp_rank: int) -> None:
        if dcp_size <= 1 or not 0 <= dcp_rank < dcp_size:
            raise ValueError("Dense DCP requires a valid rank in a group with more than one member")
        self._dcp_size = dcp_size
        self._dcp_rank = dcp_rank
        self._kv_layout: KVShardLayout | None = None

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        page_sizes = {int(cache.key.shape[1]) for cache in layer_caches if cache.key is not None}
        if len(page_sizes) != 1:
            raise RuntimeError("Dense DCP requires full-attention caches with a common page size")
        self._kv_layout = KVShardLayout(page_sizes.pop(), self._dcp_size, self._dcp_rank)

    def build(self, input_batch: InputBatch, metadata: AttentionMetadata) -> DenseDcpMetadata:
        slots = self._local_slots(input_batch, metadata)
        q_cu_seq_lens, local_lengths, empty_rows, merge, exchange = self._attention_inputs(input_batch, metadata)
        block_table = metadata.block_table if local_lengths and (not merge or any(local_lengths)) else None
        if block_table is not None:
            block_table = block_table.to(torch.int32)
        return DenseDcpMetadata(
            local_slot_mapping=slots,
            q_cu_seq_lens=q_cu_seq_lens,
            local_kv_lengths=local_lengths,
            empty_kv_shards=torch.tensor(empty_rows, dtype=torch.bool, device=slots.device).view(-1, 1),
            block_table=block_table,
            merge_current_chunk=merge,
            exchange_context=exchange,
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: AttentionMetadata) -> DenseDcpMetadata:
        source = self._local_slots(input_batch, metadata)
        q_cu_seq_lens = list(metadata.q_cu_seq_lens_host_values)
        capacity = input_batch.num_tokens_after_padding
        return DenseDcpMetadata(
            local_slot_mapping=torch.full((capacity,), -1, dtype=source.dtype, device=source.device),
            q_cu_seq_lens=q_cu_seq_lens,
            local_kv_lengths=[0] * (len(q_cu_seq_lens) - 1),
            empty_kv_shards=torch.ones((capacity, 1), dtype=torch.bool, device=source.device),
            block_table=metadata.block_table,
            merge_current_chunk=q_cu_seq_lens[1] > 1,
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: AttentionMetadata,
    ) -> None:
        if not isinstance(persistent_metadata, DenseDcpMetadata):
            raise TypeError("Dense DCP received invalid persistent metadata")
        target = persistent_metadata.local_slot_mapping
        if target.shape != (input_batch.num_tokens_after_padding,):
            raise RuntimeError("Dense DCP metadata capacity does not match the execution batch")
        source = self._local_slots(input_batch, metadata)
        if target.dtype != source.dtype or target.device != source.device:
            raise RuntimeError("Dense DCP local slot dtype or device changed after graph allocation")
        _, local_lengths, empty_rows, _, _ = self._attention_inputs(input_batch, metadata)
        target[: input_batch.num_tokens].copy_(source)
        target[input_batch.num_tokens :].fill_(-1)
        padding = target.numel() - len(empty_rows)
        if padding:
            local_lengths.extend([0] * (len(persistent_metadata.local_kv_lengths) - len(local_lengths)))
            empty_rows.extend([True] * padding)
        persistent_metadata.local_kv_lengths[:] = local_lengths
        persistent_metadata.empty_kv_shards.copy_(torch.tensor(empty_rows, dtype=torch.bool, device="cpu").view(-1, 1))

    def _attention_inputs(
        self, input_batch: InputBatch, metadata: AttentionMetadata
    ) -> tuple[list[int], list[int], list[bool], bool, bool]:
        if self._kv_layout is None:
            raise RuntimeError("Dense DCP metadata requires bound layer caches")
        num_reqs = len(input_batch.query_start_loc) - 1
        if not num_reqs:
            num_tokens = input_batch.num_tokens
            offsets = metadata.q_cu_seq_lens_host_values
            query_width = offsets[1] if len(offsets) > 1 else 1
            q_cu_seq_lens = list(range(0, num_tokens + 1, query_width))
            global_lengths = [0] * (len(q_cu_seq_lens) - 1)
            merge = query_width > 1
        else:
            q_cu_seq_lens = list(input_batch.query_start_loc)
            values = metadata.kv_seq_lens_host_values
            if values is None or len(values) < num_reqs:
                raise RuntimeError("Dense DCP requires one host KV length per execution sequence")
            merge = metadata.block_table is None or any(b - a > 1 for a, b in pairwise(q_cu_seq_lens))
            if merge:
                global_lengths = [
                    kv - (end - start) for kv, (start, end) in zip(values, pairwise(q_cu_seq_lens), strict=False)
                ]
            else:
                global_lengths = values if len(values) == num_reqs else values[:num_reqs]
            if min(global_lengths) < 0:
                raise RuntimeError("Dense DCP query length exceeds its KV length")

        exchange = not merge or any(global_lengths)
        if not exchange and num_reqs:
            return q_cu_seq_lens, [], [], False, False
        if input_batch.is_padding is None:
            table = metadata.block_table
            if table is None or table.ndim != 2 or table.shape[0] < len(q_cu_seq_lens) - 1:
                raise RuntimeError("Dense DCP cached attention requires a block-table row per execution sequence")
            if table.device != input_batch.input_ids.device or table.dtype not in (torch.int32, torch.int64):
                raise RuntimeError("Dense DCP block table must use an integer dtype on the input device")
        local_lengths = [self._kv_layout.local_token_count(length) for length in global_lengths]
        empty_rows = [
            length == 0
            for length, (start, end) in zip(local_lengths, pairwise(q_cu_seq_lens), strict=True)
            for _ in range(start, end)
        ]
        return q_cu_seq_lens, local_lengths, empty_rows, merge, exchange

    def _local_slots(self, input_batch: InputBatch, metadata: AttentionMetadata) -> torch.Tensor:
        if metadata.kv_split_size != self._dcp_size or metadata.kv_split_rank != self._dcp_rank:
            raise RuntimeError("Dense DCP metadata topology does not match the active process group")
        slots = metadata.local_slot_mapping
        if slots is None:
            raise RuntimeError("Dense DCP requires upstream local slot metadata")
        if slots.shape != (input_batch.num_tokens,):
            raise RuntimeError("Dense DCP local slot metadata must contain one entry per execution token")
        if slots.dtype not in (torch.int32, torch.int64):
            raise TypeError("Dense DCP local slots must use an integer dtype")
        if slots.device != input_batch.input_ids.device:
            raise RuntimeError("Dense DCP local slots must be on the input device")
        return slots
