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

from dataclasses import dataclass
from itertools import count
from operator import eq
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from xllm.python import kernels
from xllm.python.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners import base

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionBackend, AttentionMetadata


@dataclass(slots=True)
class _StaticAttentionMetadata:
    slot_mapping: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    q_cu_seq_lens: torch.Tensor
    q_cu_seq_lens_host_values: range
    kv_seq_lens_host: torch.Tensor | None
    paged_kv_indptr_host: torch.Tensor
    paged_kv_last_page_len_host: torch.Tensor
    linear_state_indices: torch.Tensor
    has_initial_state: torch.Tensor | None = None
    dp_execution_token_counts: tuple[int, ...] = ()
    dp_sequence_counts: tuple[int, ...] = ()


@dataclass(slots=True)
class _DecodeGraphEntry:
    static_input_ids: torch.Tensor
    static_positions: torch.Tensor
    static_metadata: _StaticAttentionMetadata
    graph: torch.cuda.CUDAGraph
    static_output: base.ModelExecutionOutput


class DecodeCudaGraphRunner(base.BaseRunner):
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
        if not 0 <= dp_rank < dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if not 0 < num_decode_tokens_per_req <= max_model_len:
            raise ValueError("decode width must be in [1, max_model_len]")
        super().__init__(model, attention_backend, device)
        self.max_model_len = max_model_len
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.num_decode_tokens_per_req = num_decode_tokens_per_req
        max_local_requests = (max_batch + dp_size - 1) // dp_size
        max_capture_requests = min(base.decode_bucket(max_local_requests), max_batch)
        self._capture_request_buckets = tuple(size for size in (1, 2, 4, 8) if size <= max_capture_requests) + tuple(
            range(16, max_capture_requests + 1, 16)
        )
        self._graphs: dict[tuple[int, int], _DecodeGraphEntry] = {}
        self._stream: torch.cuda.Stream | None = None

    @torch.inference_mode()
    def warmup(self) -> None:
        if self._graphs or not self._capture_request_buckets:
            return

        device = self.device
        self._stream = torch.cuda.Stream(device=device)
        page_size = self.attention_backend.page_size
        max_blocks = (self.max_model_len + page_size - 1) // page_size
        indices = torch.zeros(self._capture_request_buckets[-1] * max_blocks, dtype=torch.int32, device=device)
        current_stream = torch.cuda.current_stream(device)
        graphs = {}
        for query_width in sorted({1, self.num_decode_tokens_per_req}, reverse=True):
            pages = (query_width + page_size - 1) // page_size
            last_page = (query_width - 1) % page_size + 1
            for num_requests in reversed(self._capture_request_buckets):
                batch_size = num_requests * query_width
                q_cu_seq_lens = torch.arange(0, batch_size + 1, query_width, dtype=torch.int32, device=device)
                offsets = range(0, batch_size + 1, query_width)
                input_ids = torch.zeros(batch_size, dtype=torch.int32, device=device)
                positions = torch.zeros_like(input_ids)
                metadata = _StaticAttentionMetadata(
                    q_cu_seq_lens=q_cu_seq_lens,
                    q_cu_seq_lens_host_values=offsets,
                    slot_mapping=torch.zeros_like(input_ids),
                    paged_kv_indptr=torch.arange(num_requests + 1, dtype=torch.int32, device=device) * pages,
                    paged_kv_indices=indices,
                    paged_kv_last_page_len=torch.full((num_requests,), last_page, dtype=torch.int32, device=device),
                    kv_seq_lens_host=None
                    if page_size == 1
                    else torch.full((num_requests,), query_width, dtype=torch.int32, device="cpu"),
                    linear_state_indices=torch.zeros(num_requests, dtype=torch.int32, device=device),
                    dp_execution_token_counts=(batch_size,) * self.dp_size,
                    dp_sequence_counts=(num_requests,) * self.dp_size if self.dp_size > 1 else (),
                    paged_kv_indptr_host=torch.arange(num_requests + 1, dtype=torch.int32, device="cpu") * pages,
                    paged_kv_last_page_len_host=torch.full((num_requests,), last_page, dtype=torch.int32, device="cpu"),
                )
                graph_input_batch = None
                if self.execution_metadata_builders:
                    graph_input_batch = InputBatch(
                        input_ids, positions, batch_size, tuple(offsets), torch.zeros_like(input_ids, dtype=torch.bool)
                    )
                self._stream.wait_stream(current_stream)
                with torch.cuda.stream(self._stream):
                    self.attention_backend.prepare(metadata, graph_mode=True)
                    with forward_context(
                        ForwardContext(
                            self.attention_backend,
                            self.device,
                            metadata,
                            self.layer_caches,
                            layer_shared_cache=self._build_execution_contexts(metadata, graph_input_batch),
                        )
                    ):
                        for _ in range(base.CAPTURE_WARMUP_STEPS):
                            self.model(input_ids, positions)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=self._stream):
                            output = self.model(input_ids, positions)
                graphs[batch_size, num_requests] = _DecodeGraphEntry(input_ids, positions, metadata, graph, output)

        current_stream.wait_stream(self._stream)
        self._graphs = graphs

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> base.ModelExecutionOutput | None:
        if (
            self._stream is None
            or input_ids.ndim != 1
            or positions.shape != input_ids.shape
            or getattr(metadata, "has_initial_state", None) is not None
        ):
            return None
        num_requests = metadata.paged_kv_last_page_len.numel()
        token_count = input_ids.numel()
        offsets = metadata.q_cu_seq_lens_host_values
        if not token_count or token_count > num_requests * self.num_decode_tokens_per_req:
            return None
        if len(offsets) == 1:
            offsets = (0, 1)
        if len(offsets) != num_requests + 1 or offsets[0] or offsets[-1] != token_count:
            return None
        query_width = offsets[1]
        if not isinstance(offsets, range) and not all(map(eq, offsets, count(0, query_width))):
            return None
        max_tokens = base.max_decode_tokens(metadata, self.dp_size, self.dp_rank, token_count)
        if max_tokens is None:
            return None
        bucket_requests = base.decode_bucket(max_tokens // query_width)
        entry = self._graphs.get((bucket_requests * query_width, bucket_requests))
        if entry is None:
            return None
        current_stream = torch.cuda.current_stream()
        self._stream.wait_stream(current_stream)
        with torch.cuda.stream(self._stream):
            self._fill_entry(entry, input_ids, positions, metadata)
            self.attention_backend.prepare(entry.static_metadata, graph_mode=True)
            entry.graph.replay()
            output = self._slice_output(entry.static_output, token_count)

        current_stream.wait_stream(self._stream)
        return output

    def _fill_entry(
        self,
        entry: _DecodeGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> None:
        num_requests = metadata.paged_kv_last_page_len.numel()
        static_metadata = entry.static_metadata
        lengths = metadata.kv_seq_lens_host
        if lengths is None or lengths.numel() != num_requests:
            raise RuntimeError("decode CUDA graph requires per-sequence host KV lengths")

        page_size = self.attention_backend.page_size
        indptr = static_metadata.paged_kv_indptr_host
        padded = static_metadata.kv_seq_lens_host
        if padded is None:
            torch.cumsum(lengths, dim=0, out=indptr[1 : num_requests + 1])
            if num_requests + 1 < indptr.numel():
                indptr[num_requests + 1 :].fill_(int(indptr[num_requests]))
        else:
            padded[:num_requests].copy_(lengths)
            has_padding = num_requests < padded.numel()
            if has_padding:
                padded[num_requests:].zero_()
            last_page = static_metadata.paged_kv_last_page_len_host
            torch.add(padded, page_size - 1, out=last_page)
            last_page.div_(page_size, rounding_mode="floor")
            torch.cumsum(last_page, dim=0, out=indptr[1:])
            torch.sub(padded, 1, out=last_page)
            last_page.remainder_(page_size).add_(1)
            if has_padding:
                last_page[num_requests:].fill_(1)

        graph_positions = positions.to(torch.int32).contiguous()
        kernels.update_decode_graph_metadata(
            input_ids,
            graph_positions,
            metadata.slot_mapping,
            metadata.paged_kv_indptr,
            metadata.paged_kv_indices,
            metadata.paged_kv_last_page_len,
            entry.static_input_ids,
            entry.static_positions,
            static_metadata.slot_mapping,
            static_metadata.paged_kv_indptr,
            static_metadata.paged_kv_indices,
            static_metadata.paged_kv_last_page_len,
        )
        linear_state_indices = getattr(metadata, "linear_state_indices", None)
        if linear_state_indices is not None:
            static_metadata.linear_state_indices[:num_requests].copy_(linear_state_indices)
        static_metadata.linear_state_indices[num_requests:].zero_()
