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

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from xllm.python import kernels
from xllm.python.model_executor.forward_context import (
    EplbRuntimeState,
    ForwardContext,
    LayerSynchronizer,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.base import BaseRunner, ModelExecutionOutput

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionBackend, AttentionMetadata

_CAPTURE_WARMUP_STEPS = 2


def _decode_bucket(batch_size: int) -> int:
    if batch_size <= 1:
        return 1
    if batch_size <= 2:
        return 2
    if batch_size <= 4:
        return 4
    if batch_size <= 8:
        return 8
    return ((batch_size + 15) // 16) * 16


@dataclass(slots=True)
class _StaticAttentionMetadata:
    slot_mapping: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    q_cu_seq_lens: torch.Tensor
    q_cu_seq_lens_host_values: list[int]
    kv_cu_seq_lens: torch.Tensor | None = None
    kv_seq_lens_host: torch.Tensor | None = None
    paged_kv_indptr_host: torch.Tensor | None = None
    paged_kv_last_page_len_host: torch.Tensor | None = None
    is_prefill: bool = False
    is_chunked_prefill: bool = False
    linear_state_indices: torch.Tensor | None = None
    has_initial_state: torch.Tensor | None = None
    dp_execution_token_counts: tuple[int, ...] = ()
    dp_is_decode: tuple[int, ...] = ()


@dataclass(slots=True)
class _DecodeGraphEntry:
    static_input_ids: torch.Tensor
    static_positions: torch.Tensor
    static_metadata: _StaticAttentionMetadata
    kv_seq_lens_delta: torch.Tensor
    host_seq_lens: torch.Tensor
    host_block_counts: torch.Tensor
    graph: torch.cuda.CUDAGraph = field(init=False)
    static_output: ModelExecutionOutput = field(init=False)


class DecodeCudaGraphRunner(BaseRunner):
    def __init__(
        self,
        model: nn.Module,
        attention_backend: AttentionBackend,
        device: torch.device,
        max_batch: int,
        max_model_len: int,
        dp_size: int = 1,
        dp_rank: int = 0,
        num_decode_tokens_per_req: int = 1,
    ) -> None:
        super().__init__(model, attention_backend, device)
        if dp_size <= 0:
            raise ValueError("dp_size must be positive")
        if not 0 <= dp_rank < dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        self.max_batch = max_batch
        self.max_model_len = max_model_len
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.num_decode_tokens_per_req = num_decode_tokens_per_req
        max_local_requests = (max_batch + dp_size - 1) // dp_size
        max_capture_requests = min(_decode_bucket(max_local_requests), max_batch)
        self._capture_request_buckets = tuple(size for size in (1, 2, 4, 8) if size <= max_capture_requests) + tuple(
            range(16, max_capture_requests + 1, 16)
        )
        self._max_capture_requests = self._capture_request_buckets[-1] if self._capture_request_buckets else 0
        self._graphs: dict[tuple[int, int], _DecodeGraphEntry] = {}
        self._paged_kv_indices_buffer: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None
        self._warmed_up = False

    def can_execute(
        self,
        input_ids: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
    ) -> bool:
        return (
            input_embedding is None
            and not metadata.is_prefill
            and not metadata.is_chunked_prefill
            and self._graph_key(input_ids, metadata) in self._graphs
        )

    @torch.inference_mode()
    def warmup(self) -> None:
        if self._warmed_up:
            return

        device = self.device
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        page_size = self.attention_backend.page_size
        for query_width in sorted({1, self.num_decode_tokens_per_req}, reverse=True):
            pages = (query_width + page_size - 1) // page_size
            last_page = (query_width - 1) % page_size + 1
            for num_requests in reversed(self._capture_request_buckets):
                batch_size = num_requests * query_width
                q_cu_seq_lens = torch.arange(0, batch_size + 1, query_width, dtype=torch.int32, device=device)
                metadata = _StaticAttentionMetadata(
                    q_cu_seq_lens=q_cu_seq_lens,
                    q_cu_seq_lens_host_values=list(range(0, batch_size + 1, query_width)),
                    slot_mapping=torch.zeros(batch_size, dtype=torch.int32, device=device),
                    paged_kv_indptr=torch.arange(num_requests + 1, dtype=torch.int32, device=device) * pages,
                    paged_kv_indices=torch.zeros(num_requests * pages, dtype=torch.int32, device=device),
                    paged_kv_last_page_len=torch.full((num_requests,), last_page, dtype=torch.int32, device=device),
                    kv_seq_lens_host=torch.full((num_requests,), query_width, dtype=torch.int32, device="cpu"),
                    kv_cu_seq_lens=q_cu_seq_lens,
                )
                input_ids = torch.zeros(batch_size, dtype=torch.int32, device=device)
                positions = torch.zeros(batch_size, dtype=torch.int32, device=device)
                graph_input_batch = InputBatch(
                    input_ids=input_ids,
                    positions=positions,
                    num_tokens=batch_size,
                    query_start_loc=tuple(range(0, batch_size + 1, query_width)),
                    is_prefilling=(False,) * num_requests,
                    is_padding=torch.zeros(batch_size, dtype=torch.bool, device=device),
                )
                entry = self._allocate_entry(input_ids, metadata)
                self._stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(self._stream):
                    self._fill_entry(entry, input_ids, positions, metadata)
                    self.attention_backend.prepare(entry.static_metadata, graph_mode=True)
                    with forward_context(
                        ForwardContext(
                            self.attention_backend,
                            self.device,
                            entry.static_metadata,
                            self.layer_caches,
                            layer_shared_cache=self._build_execution_contexts(entry.static_metadata, graph_input_batch),
                        )
                    ):
                        self._capture(entry)
                self._graphs[batch_size, num_requests] = entry

        torch.cuda.current_stream().wait_stream(self._stream)
        self._warmed_up = True

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        eplb: EplbRuntimeState | None = None,
        input_batch: InputBatch | None = None,
    ) -> ModelExecutionOutput:
        del input_batch
        batch_size = input_ids.shape[0]
        graph_key = self._graph_key(input_ids, metadata)
        if graph_key is None or graph_key[1] > self._max_capture_requests:
            raise ValueError("decode batch exceeds CUDA graph capacity")
        entry = self._graphs.get(graph_key)
        if entry is None:
            raise RuntimeError("decode CUDA graph bucket was not warmed up")

        if self._stream is None:
            self._stream = torch.cuda.Stream(device=input_ids.device)

        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            self._fill_entry(entry, input_ids, positions, metadata)
            self.attention_backend.prepare(entry.static_metadata, graph_mode=True)
            with forward_context(
                ForwardContext(
                    self.attention_backend,
                    self.device,
                    entry.static_metadata,
                    self.layer_caches,
                )
            ):
                entry.graph.replay()
                output = self._slice_output(entry.static_output, batch_size)

        torch.cuda.current_stream().wait_stream(self._stream)
        return output

    def _graph_key(
        self,
        input_ids: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> tuple[int, int] | None:
        requests = metadata.paged_kv_last_page_len.numel()
        token_count = input_ids.numel()
        offsets = getattr(metadata, "graph_q_cu_seq_lens_host_values", None) or metadata.q_cu_seq_lens_host_values
        query_width = offsets[1] if len(offsets) > 1 else 1
        if (
            query_width <= 0
            or not token_count
            or token_count != requests * query_width
            or (len(offsets) > 1 and len(offsets) != requests + 1)
            or any(offset != i * query_width for i, offset in enumerate(offsets))
        ):
            return None
        if self.dp_size == 1:
            bucket_requests = _decode_bucket(requests)
            return bucket_requests * query_width, bucket_requests

        execution_counts = tuple(metadata.dp_execution_token_counts)
        if len(execution_counts) != self.dp_size:
            raise RuntimeError(
                "DP decode step requires valid dp_execution_token_counts "
                f"(got length {len(execution_counts)}, "
                f"expected {self.dp_size}). All DP ranks must use the same graph shape."
            )
        if any(count <= 0 for count in execution_counts):
            raise RuntimeError(f"DP execution token counts must be positive, got {execution_counts}")
        dp_is_decode = getattr(metadata, "dp_is_decode", None)
        if dp_is_decode is not None and not all(dp_is_decode):
            return None
        if execution_counts[self.dp_rank] != token_count:
            raise RuntimeError(
                "DP execution token count does not match the local input: "
                f"rank={self.dp_rank}, rows={token_count}, "
                f"counts={execution_counts}"
            )
        if any(count % query_width for count in execution_counts):
            return None
        bucket_requests = _decode_bucket(max(execution_counts) // query_width)
        return bucket_requests * query_width, bucket_requests

    def _allocate_entry(self, input_ids: torch.Tensor, metadata: _StaticAttentionMetadata) -> _DecodeGraphEntry:
        device = input_ids.device
        if self._paged_kv_indices_buffer is None:
            page_size = self.attention_backend.page_size
            max_blocks_per_sequence = (self.max_model_len + page_size - 1) // page_size
            self._paged_kv_indices_buffer = torch.zeros(
                self.max_batch * max_blocks_per_sequence,
                dtype=metadata.paged_kv_indices.dtype,
                device=device,
            )

        offsets = metadata.q_cu_seq_lens_host_values
        query_width = offsets[1] - offsets[0]
        padded_requests = metadata.paged_kv_last_page_len.numel()
        padded_batch_size = padded_requests * query_width
        static_metadata = _StaticAttentionMetadata(
            slot_mapping=torch.zeros(
                padded_batch_size,
                dtype=metadata.slot_mapping.dtype,
                device=device,
            ),
            paged_kv_indptr=torch.zeros(
                padded_requests + 1,
                dtype=metadata.paged_kv_indptr.dtype,
                device=device,
            ),
            paged_kv_indices=self._paged_kv_indices_buffer,
            paged_kv_last_page_len=torch.zeros(
                padded_requests,
                dtype=metadata.paged_kv_last_page_len.dtype,
                device=device,
            ),
            kv_cu_seq_lens=torch.zeros(
                padded_requests + 1,
                dtype=torch.int32,
                device=device,
            ),
            q_cu_seq_lens=torch.arange(0, padded_batch_size + 1, query_width, dtype=torch.int32, device=device),
            q_cu_seq_lens_host_values=list(range(0, padded_batch_size + 1, query_width)),
            linear_state_indices=torch.zeros(padded_requests, dtype=torch.int32, device=device),
            dp_execution_token_counts=(padded_batch_size,) * self.dp_size,
            dp_is_decode=(1,) * self.dp_size if self.dp_size > 1 else (),
            paged_kv_indptr_host=torch.zeros(padded_requests + 1, dtype=torch.int32, device="cpu"),
            paged_kv_last_page_len_host=torch.ones(padded_requests, dtype=torch.int32, device="cpu"),
        )
        return _DecodeGraphEntry(
            static_input_ids=torch.zeros_like(input_ids),
            static_positions=torch.zeros(padded_batch_size, dtype=torch.int32, device=device),
            static_metadata=static_metadata,
            kv_seq_lens_delta=torch.empty(padded_requests, dtype=torch.int32, device=device),
            host_seq_lens=torch.empty(padded_requests, dtype=torch.int32, device="cpu"),
            host_block_counts=torch.empty(padded_requests, dtype=torch.int32, device="cpu"),
        )

    def _fill_entry(
        self,
        entry: _DecodeGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata | _StaticAttentionMetadata,
    ) -> None:
        static_metadata = entry.static_metadata
        if metadata.kv_cu_seq_lens is None:
            raise RuntimeError("decode CUDA graph requires device cumulative KV lengths")
        self._fill_host_metadata(entry, metadata)
        num_requests = metadata.paged_kv_last_page_len.numel()
        graph_positions = positions.to(torch.int32).contiguous()
        kernels.update_decode_graph_metadata(
            input_ids,
            graph_positions,
            metadata.slot_mapping,
            metadata.kv_cu_seq_lens,
            metadata.paged_kv_indptr,
            metadata.paged_kv_indices,
            metadata.paged_kv_last_page_len,
            entry.static_input_ids,
            entry.static_positions,
            static_metadata.slot_mapping,
            static_metadata.kv_cu_seq_lens,
            entry.kv_seq_lens_delta,
            static_metadata.paged_kv_indptr,
            static_metadata.paged_kv_indices,
            static_metadata.paged_kv_last_page_len,
        )
        linear_state_indices = getattr(metadata, "linear_state_indices", None)
        if linear_state_indices is not None:
            static_metadata.linear_state_indices[:num_requests].copy_(linear_state_indices)
        static_metadata.linear_state_indices[num_requests:].zero_()

    def _fill_host_metadata(
        self,
        entry: _DecodeGraphEntry,
        metadata: AttentionMetadata | _StaticAttentionMetadata,
    ) -> None:
        batch_size = metadata.paged_kv_last_page_len.numel()
        padded_batch_size = entry.host_seq_lens.numel()
        per_seq_seq_lens = metadata.kv_seq_lens_host
        if per_seq_seq_lens is None or per_seq_seq_lens.numel() != batch_size:
            raise RuntimeError("decode CUDA graph requires per-sequence host KV lengths")

        static_metadata = entry.static_metadata
        page_size = self.attention_backend.page_size
        if page_size == 1:
            # Index 0 stays at the zero from the buffer's construction.
            torch.cumsum(
                per_seq_seq_lens,
                dim=0,
                out=static_metadata.paged_kv_indptr_host[1 : batch_size + 1],
            )
            static_metadata.paged_kv_last_page_len_host.fill_(1)
        else:
            # TODO: Fuse these host metadata updates into one C++ loop to avoid
            # dispatching multiple small CPU tensor operations per decode step.
            entry.host_seq_lens[:batch_size].copy_(per_seq_seq_lens)
            if padded_batch_size > batch_size:
                # Keep padding sequences empty in FlashInfer's host planner
                # metadata. Using seq_len=1 dummy sequences would schedule the
                # padding rows as real decode work and add unnecessary overhead.
                entry.host_seq_lens[batch_size:padded_batch_size].zero_()
            static_metadata.kv_seq_lens_host = entry.host_seq_lens
            torch.add(
                entry.host_seq_lens,
                page_size - 1,
                out=entry.host_block_counts,
            )
            torch.div(
                entry.host_block_counts,
                page_size,
                rounding_mode="floor",
                out=entry.host_block_counts,
            )
            torch.cumsum(
                entry.host_block_counts,
                dim=0,
                out=static_metadata.paged_kv_indptr_host[1:],
            )
            torch.sub(
                entry.host_seq_lens,
                1,
                out=static_metadata.paged_kv_last_page_len_host,
            )
            torch.remainder(
                static_metadata.paged_kv_last_page_len_host,
                page_size,
                out=static_metadata.paged_kv_last_page_len_host,
            )
            torch.add(
                static_metadata.paged_kv_last_page_len_host,
                1,
                out=static_metadata.paged_kv_last_page_len_host,
            )
            if padded_batch_size > batch_size:
                static_metadata.paged_kv_last_page_len_host[batch_size:padded_batch_size].fill_(1)

        if page_size == 1 and padded_batch_size > batch_size:
            static_metadata.paged_kv_indptr_host[batch_size + 1 : padded_batch_size + 1].fill_(
                int(static_metadata.paged_kv_indptr_host[batch_size])
            )

    def _capture(self, entry: _DecodeGraphEntry) -> None:
        for _ in range(_CAPTURE_WARMUP_STEPS):
            self.model(entry.static_input_ids, entry.static_positions)
        entry.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(entry.graph, stream=self._stream):
            entry.static_output = self.model(entry.static_input_ids, entry.static_positions)
