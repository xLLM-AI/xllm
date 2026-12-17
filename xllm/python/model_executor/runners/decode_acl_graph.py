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

"""NPU (Ascend) ACL graph runner for the Python model executor.

Captures and replays decode-step graphs using ``torch.npu.NPUGraph``.
Mirrors the structure of ``decode_cuda_graph.py`` but adds NPU-specific
logic:

* ``torch.npu.graph_task_group_begin/end`` around FIA ``.out`` calls during
  capture.
* ``torch.npu.graph_task_update_begin/end`` to refresh FIA host params after
  replay is queued; captured external events gate each FIA task until its
  current parameters are ready.
* Static ``block_table`` and ``slot_mapping`` tensors so the graph records
  fixed addresses whose *contents* are updated via ``_fill_entry`` each step.
* C++ ACLNN ops (RMSNorm, SiLU, reshape_paged_cache) are used in both eager
  and capture modes — no PyTorch fallbacks needed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import count
from operator import eq
from typing import Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import xllm_kernel

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    LayerCache,
)
from xllm.python.attention.dsa_metadata import DSA_CACHE_SLIDING_WINDOW
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.model_executor.forward_context import (
    AclGraphBufferPool,
    AclGraphExecutionState,
    EplbRuntimeState,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.acl_graph import (
    AclGraphEntry,
    AclGraphRunner,
    StaticGraphAttentionMetadata,
    device_capture_lock,
)
from xllm.python.model_executor.runners.base import ModelExecutionOutput, decode_bucket, max_decode_tokens
from xllm.python.model_executor.runners.kv_capacity import (
    REQUEST_DECODE_WARMUP_CONTEXT_PAGES,
    kv_capacity_bucket,
    kv_capacity_buckets,
)

_GraphKey = tuple[object, ...]


@dataclass(slots=True)
class DecodeAclGraphMetadata:
    """Resolved per-row KV and paging inputs shared within one execution."""

    block_table: torch.Tensor
    kv_seq_lens: torch.Tensor
    kv_seq_lens_host_values: list[int] | None
    token_capacity: int


@dataclass(frozen=True, slots=True)
class DecodeAclGraphPreparation:
    metadata: AttentionMetadata
    padded_batch_size: int
    padded_num_requests: int
    decode_metadata: DecodeAclGraphMetadata | None = None
    page_capacity: int = 0
    input_embedding: torch.Tensor | None = None
    mtp_topk_indices: torch.Tensor | None = None


@dataclass(slots=True)
class _PreparedStep:
    """A slot entry the prepare thread filled for one batch, waiting for its execute."""

    batch_id: int
    entry: AclGraphEntry
    ready: torch.npu.Event


@dataclass(slots=True)
class _GraphSlot:
    """Graph entries and the static storage they read, prepared while the other slot replays."""

    graphs: dict[_GraphKey | int, AclGraphEntry]
    buffers: AclGraphBufferPool
    workspace_pool: list[torch.Tensor]
    released: torch.npu.Event | None = None
    prepared: _PreparedStep | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _same_npu_stream(lhs: object, rhs: object) -> bool:
    """Compare the underlying stream, not just its Python wrapper."""
    if lhs is rhs:
        return True
    lhs_id = getattr(lhs, "npu_stream", None)
    return lhs_id is not None and lhs_id == getattr(rhs, "npu_stream", None)


class DecodeAclGraphRunner(AclGraphRunner):
    def __init__(
        self,
        model: nn.Module,
        attention_backend: AttentionBackend,
        device: torch.device,
        max_batch: int,
        max_model_len: int,
        dp_size: int = 1,
        dp_rank: int = 0,
        num_speculative_tokens: int = 0,
        enable_mega_moe_token_mask: bool = False,
        *,
        enable_graph_mode_decode_no_padding: bool = False,
        kv_capacity_mode: Literal["host", "device", "fixed_device"] | None = None,
        enable_double_buffer: bool = False,
        fixed_dp_graph_layout: bool = False,
    ) -> None:
        if not 0 <= dp_rank < dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if kv_capacity_mode is not None and dp_size != 1:
            raise ValueError("KV-capacity ACL graphs require DP size one")
        super().__init__(model, attention_backend, device)
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.max_batch = max_batch
        self.max_model_len = max_model_len
        self.num_speculative_tokens = num_speculative_tokens
        self._group_infos = getattr(attention_backend, "group_infos", ())
        self._private_swa_window = getattr(attention_backend, "private_swa_window", False)
        self._fixed_dp_graph_layout = self._private_swa_window or fixed_dp_graph_layout
        self._max_capture_tokens: int | None = getattr(model, "graph_capture_token_limit", None)
        self._enable_decode_no_padding = enable_graph_mode_decode_no_padding
        # New exact shapes can arrive while native input preparation copies
        # the next batch on another thread. Only this thread captures the
        # runner's owned static buffers.
        if enable_graph_mode_decode_no_padding:
            self._capture_error_mode = "thread_local"
        self._kv_capacity_mode = kv_capacity_mode
        self._index_history_limit: int | None = None
        self._has_linear_cache = False
        self._checkpoint_stride: int | None = None
        self._sampling_graphs: dict[tuple, AclGraphEntry] = {}
        self._sampling_available: bool | None = None
        self._sampling_vocab = 0
        self._graphs: dict[_GraphKey | int, AclGraphEntry] = {}
        self._slots = [_GraphSlot(self._graphs, AclGraphBufferPool(self.max_batch), [])]
        # The worker's prepare thread fills a second slot during the current replay. Under DP that
        # thread would have to join the graph-key collective, and capacity graphs exist from startup.
        self._double_buffer = enable_double_buffer and dp_size == 1
        if self._double_buffer and kv_capacity_mode is None:
            self._add_prepare_slot()
        self._active_slot = 0
        self._slot_lock = threading.Lock()
        self._startup_batch_shapes: set[tuple[int, int]] = set()
        self._dp_graph_variants: dict[_GraphKey, int] = {}
        self._enable_mega_moe_token_mask = enable_mega_moe_token_mask
        self._update_done_caller_stream: torch.npu.Stream | None = None
        self._taskless_replay_stream: torch.npu.Stream | None = None

    def replay_sampling(
        self, logits: torch.Tensor, previous: torch.Tensor, bias: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor | None:
        num_reqs, steps, vocab = logits.shape
        if not 0 < num_reqs <= 64 or logits.dtype != torch.bfloat16:
            return None
        if self._sampling_available is None:
            try:
                from xllm_kernel.ops.sampling.add_argmax import prepare_add_argmax

                self._sampling_available = prepare_add_argmax(logits)
                self._sampling_vocab = vocab
            except Exception:
                logger.warning("Fused sampling unavailable, using eager sampling", exc_info=True)
                self._sampling_available = False
        if not self._sampling_available or vocab != self._sampling_vocab:
            return None
        bucket = 1 << (num_reqs - 1).bit_length()
        key = (bias, bucket, steps, vocab)
        entry = self._sampling_graphs.get(key)
        if entry is None:
            from xllm_kernel.ops.sampling.add_argmax import add_argmax

            with device_capture_lock(self.device):
                caller = torch.npu.current_stream(self.device)
                self._stream.wait_stream(caller)
                with torch.npu.stream(self._stream):
                    entry = AclGraphEntry()
                    entry.static_tensor_inputs = (logits.new_zeros((bucket, steps, vocab)), previous.new_zeros(bucket))
                    self._capture(
                        entry, lambda e: add_argmax(e.static_tensor_inputs[0], e.static_tensor_inputs[1], bias)
                    )
                caller.wait_stream(self._stream)
            self._sampling_graphs[key] = entry
        scores, anchors = entry.static_tensor_inputs
        scores[:num_reqs].copy_(logits)
        anchors[:num_reqs].copy_(previous)
        entry.graph.replay()
        return cast("torch.Tensor", entry.static_output)[:num_reqs].clone()

    def _add_prepare_slot(self) -> None:
        self._slots.append(_GraphSlot({}, AclGraphBufferPool(self.max_batch), []))
        for slot in self._slots:
            slot.released = torch.npu.Event()

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        super().bind_layer_caches(layer_caches)
        self._max_capture_tokens = getattr(self.model, "graph_capture_token_limit", None)
        # The backend classifies itself as MLA from the caches it is given, so
        # its device-length support is only settled once they are bound.
        if (
            self._kv_capacity_mode in ("device", "fixed_device")
            and not self.attention_backend.supports_device_kv_lengths
        ):
            logger.info(
                "Python decode KV capacity graphs off: backend=%s takes its KV lengths from host",
                type(self.attention_backend).__name__,
            )
            self._kv_capacity_mode = None
            if self._double_buffer:
                self._add_prepare_slot()
        self._index_history_limit = getattr(self.attention_backend, "graph_index_history_max_kv", None)
        self._has_linear_cache = any(
            cache.conv is not None or cache.ssm is not None or cache.kpool_tail is not None for cache in layer_caches
        )
        self._checkpoint_stride = next(
            (
                stride
                for builder in self.execution_metadata_builders
                if (stride := getattr(builder, "decode_graph_checkpoint_stride", None)) is not None
            ),
            None,
        )

    @torch.inference_mode()
    def _capture_kv_write_variants(self, metadata: AttentionMetadata) -> None:
        weight = getattr(self.model, "context_projection_weight", None)
        if weight is None:
            return
        max_rows = (metadata.q_cu_seq_lens.numel() - 1) * (self.num_speculative_tokens + 1)
        missing_rows = [
            1 << power for power in reversed(range((max_rows - 1).bit_length() + 1)) if (1 << power) not in self._graphs
        ]
        if not missing_rows:
            return
        write_context_kv = cast("Callable[..., torch.Tensor]", self.model.write_context_kv)

        def write(entry: AclGraphEntry) -> torch.Tensor:
            return write_context_kv(*entry.static_tensor_inputs, self.layer_caches, None)

        caller_stream = torch.npu.current_stream(self.device)
        stream = self._stream
        stream.wait_stream(caller_stream)
        with torch.npu.stream(stream):
            for rows in missing_rows:
                entry = AclGraphEntry()
                entry.static_tensor_inputs = (
                    torch.zeros((rows, weight.shape[1]), dtype=weight.dtype, device=self.device),
                    torch.zeros(rows, dtype=torch.int32, device=self.device),
                    torch.full((rows,), -1, dtype=torch.int32, device=self.device),
                )
                entry.num_context_tokens = 0
                self._capture(entry, write)
                self._graphs[rows] = entry
                logger.info("Python context KV ACL graph captured: model=%s rows=%d", type(self.model).__name__, rows)
        caller_stream.wait_stream(stream)

    @torch.inference_mode()
    def replay_context_kv(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
    ) -> bool:
        num_tokens = hidden.shape[0]
        context_graph = self._graphs.get(1 << (num_tokens - 1).bit_length())
        if context_graph is None:
            return False
        static_hidden, static_positions, static_slots = context_graph.static_tensor_inputs
        if hidden.shape[1] != static_hidden.shape[1] or hidden.dtype != static_hidden.dtype:
            raise ValueError("context KV graph hidden geometry/dtype changed after warmup")
        static_hidden[:num_tokens].copy_(hidden)
        static_positions[:num_tokens].copy_(positions)
        static_slots[:num_tokens].copy_(slots)
        if num_tokens < context_graph.num_context_tokens:
            static_slots[num_tokens : context_graph.num_context_tokens].fill_(-1)
        context_graph.num_context_tokens = num_tokens
        context_graph.graph.replay()
        return True

    def _initialize_linear_graph_scratch(self) -> None:
        """Initialize graph-owned recurrent state without crossing cache views."""
        shared_layout = getattr(self.attention_backend, "shared_kv_layout", None)
        for cache in self.layer_caches:
            if cache.conv is None and cache.ssm is None:
                continue
            if cache.conv is None or cache.ssm is None:
                raise RuntimeError("linear graph capture requires both Conv and SSM cache views")
            if shared_layout is None:
                if cache.conv.shape[0] <= 0 or cache.ssm.shape[0] % cache.conv.shape[0] != 0:
                    raise RuntimeError("linear SSM cache does not align with state slots")
                stride = cache.ssm.shape[0] // cache.conv.shape[0]
            else:
                stride = shared_layout.checkpoint_stride
                if cache.conv.shape[0] == 0 or cache.ssm.shape[0] < stride:
                    raise RuntimeError("shared KV cache cannot hold graph scratch")
            cache.conv[0].zero_()
            cache.ssm[:stride].zero_()

    def _reject_layout(self, reason: str) -> None:
        if self.dp_size > 1:
            raise RuntimeError(f"DP decode graph layout is incompatible: {reason}")

    def prepare_execution(
        self,
        input_ids: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        is_graph_warmup: bool = False,
    ) -> DecodeAclGraphPreparation | None:
        if input_ids.dim() != 1:
            return None
        batch_size = input_ids.numel()
        if mtp_topk_indices is not None and (mtp_topk_indices.dim() < 2 or mtp_topk_indices.shape[0] != batch_size):
            raise ValueError(
                "MTP top-k indices must have one leading row per decode token "
                f"(got shape={tuple(mtp_topk_indices.shape)}, rows={batch_size})"
            )
        if input_embedding is not None and (input_embedding.ndim != 2 or input_embedding.shape[0] != batch_size):
            return None
        token_only = input_embedding is None and mtp_topk_indices is None
        if self._fixed_dp_graph_layout and not token_only:
            raise ValueError("Fixed DP graphs require token-only decode inputs")
        if is_graph_warmup:
            self._capture_kv_write_variants(metadata)
        backend = self.attention_backend
        if not batch_size or not getattr(backend, "moe_graph_capturable", True):
            return None
        group_infos = self._group_infos
        request_layout = self._private_swa_window or (not group_infos and not getattr(metadata, "is_causal", True))
        full_tables = getattr(backend, "uses_full_kv_graph_tables", False)
        if not token_only and (request_layout or full_tables):
            return None
        offsets = metadata.q_cu_seq_lens_host_values
        block_table = getattr(metadata, "block_table", None)
        if group_infos:
            if self.dp_size > 1:
                replay_counts = getattr(metadata, "decoder_replay_dp_token_counts", ())
                if replay_counts and replay_counts != metadata.raw_dp_execution_token_counts:
                    return None
            elif any(start > 0 for start in getattr(metadata, "decoder_replay_starts", ())):
                return None
            tables = getattr(metadata, "multi_block_tables", ())
            if tables:
                if len(tables) < len(group_infos) or tables[0] is None or tables[0].ndim != 2:
                    return None
                if self._private_swa_window or block_table is None:
                    block_table = tables[0]
            else:
                raw = getattr(metadata, "raw_dp_execution_token_counts", ())
                idle = self._fixed_dp_graph_layout and len(raw) == self.dp_size and raw[self.dp_rank] == 0
                if not idle and len(offsets) > 1:
                    return None
                offsets = (0,)
                block_table = torch.zeros((1, 1), dtype=torch.int32)
        elif block_table is None and not request_layout and (tables := getattr(metadata, "multi_block_tables", ())):
            block_table = tables[0]
        if not offsets or offsets[0]:
            return None
        empty = len(offsets) == 1
        if empty:
            if batch_size > 1 and not (self._private_swa_window or full_tables):
                return None
            offsets = (0, batch_size)
        num_requests = len(offsets) - 1
        if not request_layout and batch_size > num_requests * (self.num_speculative_tokens + 1):
            return None
        if offsets[-1] != batch_size:
            if not request_layout:
                self._reject_layout("decode requires query offsets covering every input token")
            return None
        query_width = offsets[1]
        if not isinstance(offsets, range) and not all(map(eq, offsets, count(0, query_width))):
            self._reject_layout("decode requires uniform request widths")
            return None
        largest_batch = max_decode_tokens(metadata, self.dp_size, self.dp_rank, batch_size)
        if largest_batch is None or largest_batch > self.max_batch:
            return None
        if not request_layout and query_width > 1:
            stride = self._checkpoint_stride
            if stride is None and getattr(backend, "shared_kv_layout", None) is not None:
                return None
            if stride is not None and query_width > stride:
                self._reject_layout("decode request width exceeds the checkpoint stride")
                return None
            if full_tables:
                query_width = 1
        padded_num_requests = largest_batch // query_width
        pad_requests = self.dp_size > 1 if request_layout else not self._enable_decode_no_padding
        if pad_requests:
            padded_num_requests = min(decode_bucket(padded_num_requests), self.max_batch // query_width)
        padded_batch_size = padded_num_requests * query_width
        if self._max_capture_tokens is not None and padded_batch_size > self._max_capture_tokens:
            return None
        if not request_layout:
            if (
                self._kv_capacity_mode is not None
                and not is_graph_warmup
                and (padded_batch_size, padded_num_requests) not in self._startup_batch_shapes
            ):
                return None

            slot_mapping = getattr(metadata, "slot_mapping", None)
            if slot_mapping is not None and slot_mapping.numel():
                if not empty and slot_mapping.shape != input_ids.shape:
                    self._reject_layout("slot_mapping must contain one slot per token")
                    return None
            elif not group_infos and len(getattr(metadata, "new_cache_slots_host_values", None) or ()) != batch_size:
                return None
            if self._has_linear_cache:
                if getattr(metadata, "has_initial_state", None) is not None:
                    return None
                state = getattr(metadata, "linear_state_indices", None)
                if state is not None and state.shape != (num_requests,):
                    return None

        kv_seq_lens = metadata.kv_seq_lens
        if (
            block_table is None
            or block_table.ndim != 2
            or block_table.shape[0] != num_requests
            or kv_seq_lens is None
            or kv_seq_lens.shape != (num_requests,)
        ):
            if not request_layout:
                self._reject_layout("decode requires one block table and KV length per request")
            return None
        host_lengths = None
        if request_layout or (
            not full_tables and (not backend.is_mla or getattr(backend, "requires_host_kv_lengths", False))
        ):
            host_lengths = getattr(metadata, "kv_seq_lens_host_values", None)
            if host_lengths is None or len(host_lengths) != num_requests or min(host_lengths) <= 0:
                if not request_layout:
                    self._reject_layout("decode requires one positive host KV length per request")
                return None
        if request_layout:
            if not block_table.shape[1] or kv_seq_lens.dtype != torch.int32:
                return None
            max_kv_len = max(host_lengths)
            pages = self._windowed_page_capacity or self._request_decode_page_capacity(query_width, max_kv_len)
            if not self._private_swa_window:
                capacity = min(pages, block_table.shape[1]) * backend.logical_page_size
                if metadata.slot_mapping.shape != input_ids.shape or max_kv_len > capacity:
                    return None
            return DecodeAclGraphPreparation(metadata, padded_batch_size, padded_num_requests, page_capacity=pages)

        granularity = 0 if full_tables else getattr(backend, "graph_token_capacity_granularity", 0)
        token_capacity = self.max_model_len if full_tables else 0
        history_limit = self._index_history_limit
        if history_limit is not None:
            if history_limit <= 0 or history_limit % backend.page_size:
                return None
            if self.dp_size == 1 and block_table.shape[1] * backend.logical_page_size > history_limit:
                return None
        if self.dp_size > 1 and (history_limit is not None or granularity):
            lengths = metadata.dp_global_kv_max_seq_lens
            if not lengths:
                return None
            if len(lengths) != self.dp_size or min(lengths) < 0:
                raise RuntimeError(f"DP index-history lengths require {self.dp_size} nonnegative host values")
            max_ctx = max(lengths)
            if history_limit is not None and max_ctx + self.num_speculative_tokens > history_limit:
                return None
        elif granularity:
            max_ctx = max(host_lengths or (), default=0)
        if granularity:
            capacity_bucket = (max_ctx + granularity - 1) // granularity
            if not 0 < capacity_bucket <= (self.max_model_len + granularity - 1) // granularity:
                return None
            token_capacity = capacity_bucket * granularity

        decode_metadata = DecodeAclGraphMetadata(block_table, kv_seq_lens.to(torch.int32), host_lengths, token_capacity)
        pages = 0
        if self._kv_capacity_mode is not None:
            pages = kv_capacity_bucket(
                host_lengths, backend.logical_page_size, self._capacity_tiers, block_table.shape[1]
            )
        return DecodeAclGraphPreparation(
            metadata, padded_batch_size, padded_num_requests, decode_metadata, pages, input_embedding, mtp_topk_indices
        )

    def _resolve_graph_key(self, preparation: DecodeAclGraphPreparation) -> _GraphKey:
        decode_metadata = preparation.decode_metadata
        assert decode_metadata is not None
        embedding, topk = preparation.input_embedding, preparation.mtp_topk_indices
        graph_key = (
            preparation.padded_batch_size,
            preparation.padded_num_requests,
            (embedding.dtype, embedding.device, embedding.shape[1:]) if embedding is not None else None,
            (topk.dtype, topk.device, topk.shape[1:]) if topk is not None else None,
            decode_metadata.token_capacity,
            preparation.page_capacity,
        )
        return self._synchronize_dp_graph_key(graph_key)

    def _capacity_page_limit(self) -> int:
        page_size = self.attention_backend.logical_page_size
        return (self.max_model_len + page_size - 1) // page_size + 1

    @cached_property
    def _capacity_tiers(self) -> tuple[int, ...]:
        page_limit = self._capacity_page_limit()
        if self._kv_capacity_mode == "host":
            return (page_limit,)
        ordinary_decode = self._kv_capacity_mode == "fixed_device" and self.num_speculative_tokens == 0
        return kv_capacity_buckets(page_limit, ordinary_decode=ordinary_decode)

    def _capacity_warmup_metadata(
        self, metadata: DecodeAclGraphMetadata, capacity_pages: int
    ) -> DecodeAclGraphMetadata:
        """Fit synthetic attention inputs to this tier without changing the producer."""
        capacity = capacity_pages * self.attention_backend.logical_page_size
        lengths = metadata.kv_seq_lens_host_values
        if max(lengths) <= capacity:
            return metadata
        lengths = [min(length, capacity) for length in lengths]
        return replace(
            metadata,
            kv_seq_lens=metadata.kv_seq_lens.clamp(max=capacity),
            kv_seq_lens_host_values=lengths,
        )

    def _warmup(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        *,
        eplb: EplbRuntimeState | None = None,
        is_graph_warmup: bool = False,
        input_batch: InputBatch | None = None,
    ) -> _GraphKey | None:
        decode_metadata = preparation.decode_metadata
        padded_batch_size = preparation.padded_batch_size
        if decode_metadata is None:
            shape = padded_batch_size, preparation.padded_num_requests
            signature = input_ids.dtype, input_ids.device, getattr(preparation.metadata, "is_causal", True)
            if is_graph_warmup and self._windowed_page_capacity is None:
                width = padded_batch_size // preparation.padded_num_requests
                minimum = self._request_decode_page_capacity(width, 0)
                pages = self._request_decode_page_capacity(width, self.max_model_len)
                while pages >= minimum:
                    key = self._synchronize_dp_graph_key((*shape, pages, *signature))
                    if key not in self._graphs:
                        tier = replace(preparation, page_capacity=pages)
                        self._prepare_graph_entry(
                            input_ids, positions, tier, graph_key=key, eplb=eplb, input_batch=input_batch
                        )
                    pages //= 2
            graph_key = self._synchronize_dp_graph_key((*shape, preparation.page_capacity, *signature))
        else:
            graph_key = self._resolve_graph_key(preparation)
        if decode_metadata is not None and preparation.page_capacity:
            if not is_graph_warmup:
                if graph_key in self._graphs:
                    return graph_key
                if preparation.input_embedding is not None or preparation.mtp_topk_indices is not None:
                    return None
                raise RuntimeError(f"KV capacity graph was not captured during startup warmup: graph_key={graph_key!r}")
            capacity_pages = self._capacity_tiers
            previous_count = len(self._graphs)
            for pages in capacity_pages:
                capacity_key = (*graph_key[:-1], pages)
                if capacity_key in self._graphs:
                    continue
                self._prepare_graph_entry(
                    input_ids,
                    positions,
                    replace(
                        preparation,
                        decode_metadata=self._capacity_warmup_metadata(decode_metadata, pages),
                        page_capacity=pages,
                    ),
                    graph_key=capacity_key,
                    eplb=eplb,
                    input_batch=input_batch,
                )
            if len(self._graphs) != previous_count:
                logger.info(
                    "Python KV capacity warmup: runner=ordinary model=%s rows=%d capacity_pages=%s "
                    "capacity_tokens=%s binding_graphs=%d total_graphs=%d",
                    type(self.model).__name__,
                    padded_batch_size,
                    capacity_pages,
                    tuple(pages * self.attention_backend.logical_page_size for pages in capacity_pages),
                    len(self._graphs) - previous_count,
                    len(self._graphs),
                )
            self._startup_batch_shapes.add((padded_batch_size, preparation.padded_num_requests))
            return graph_key
        if graph_key not in self._graphs:
            self._prepare_graph_entry(
                input_ids, positions, preparation, graph_key=graph_key, eplb=eplb, input_batch=input_batch
            )
        return graph_key

    def _needs_dp_graph_sync(self) -> bool:
        return not self._fixed_dp_graph_layout and self.dp_size > 1 and dist.is_initialized()

    def _synchronize_dp_graph_key(self, local_key: _GraphKey) -> _GraphKey:
        if not self._needs_dp_graph_sync():
            return local_key
        variant = self._dp_graph_variants.setdefault(local_key, len(self._dp_graph_variants) + 1)
        local_variant = torch.tensor([variant], dtype=torch.int32, device=self.device)
        variants = distributed.all_gather(local_variant, dim=0, world_size=self.dp_size, group_name="dp")
        graph_key = (*local_key, tuple(variants.cpu().tolist()))
        presence = torch.tensor([graph_key in self._graphs], dtype=torch.int32, device=self.device)
        distributed.all_reduce_(presence, group_name="dp")
        if presence.item() != self.dp_size:
            self._graphs.pop(graph_key, None)
        return graph_key

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        eplb: EplbRuntimeState | None = None,
        is_graph_warmup: bool = False,
        input_batch: InputBatch | None = None,
    ) -> ModelExecutionOutput | None:
        if positions.shape != input_ids.shape:
            return None
        preparation = self.prepare_execution(
            input_ids, metadata, input_embedding, mtp_topk_indices, is_graph_warmup=is_graph_warmup
        )
        if preparation is None:
            return None
        graph_key = self._warmup(
            input_ids, positions, preparation, eplb=eplb, is_graph_warmup=is_graph_warmup, input_batch=input_batch
        )
        if graph_key is None:
            return None
        if self._needs_dp_graph_sync():
            distributed.all_reduce_(torch.ones(1, dtype=torch.int32, device=self.device), group_name="dp")
        batch_size = input_ids.shape[0]
        current_stream = torch.npu.current_stream()
        slot_index, prepared_entry = self._claim_slot(metadata, graph_key if eplb is None else None)
        if prepared_entry is not None:
            entry = prepared_entry
            # The worker writes the sampled tokens only after its prepare call returns.
            entry.static_input_ids[:batch_size].copy_(input_ids)
            # A discarded fill never releases its tasks, so the update after that replay still applies.
            for task in entry.graph_tasks:
                task.event.record(current_stream)
        else:
            entry = self._prepare_graph_entry(
                input_ids,
                positions,
                preparation,
                graph_key=graph_key,
                eplb=eplb,
                input_batch=input_batch,
                slot=slot_index,
            )

        has_task_updates = bool(entry.graph_tasks)
        replay_stream = self._stream if has_task_updates else current_stream
        if has_task_updates:
            replay_stream.wait_stream(current_stream)
        with torch.npu.stream(replay_stream):
            entry.graph.replay()
            released = self._slots[slot_index].released
            if released is not None:
                released.record()
            output = self._slice_output(
                entry.static_output,
                batch_size,
                detach=(
                    (entry.execution_state.serial_buffers is not None and self.num_speculative_tokens > 0)
                    or input_embedding is not None
                    or mtp_topk_indices is not None
                ),
            )

        if not entry.replay_logged:
            page_capacity = preparation.page_capacity
            logger.info(
                "Python ACL graph first replay: model=%s bucket=%d rows=%d mtp_topk=%s capacity_pages=%d capacity_tokens=%d",
                type(self.model).__name__,
                entry.batch_size,
                batch_size,
                mtp_topk_indices is not None,
                page_capacity,
                page_capacity * self.attention_backend.logical_page_size,
            )
            entry.replay_logged = True

        if has_task_updates and prepared_entry is not None:
            # The prepare thread rebound this entry's tasks before its ready event.
            self._record_replay_done(replay_stream)
            self._taskless_replay_stream = None
            self._update_done_caller_stream = None
            current_stream.wait_stream(replay_stream)
        elif has_task_updates:
            self._update_after_replay(entry, replay_stream)
            self._taskless_replay_stream = None
            current_stream.wait_stream(replay_stream)
            self._update_done_caller_stream = current_stream
            # Task updates can still be pending after the caller has waited for replay.
            current_stream.wait_event(self._update_done_event)
        else:
            self._taskless_replay_stream = replay_stream
            self._update_done_caller_stream = None
        return output

    @property
    def has_prepared_slots(self) -> bool:
        """Whether the worker can fill a second slot ahead of each replay."""
        return len(self._slots) > 1

    def prepare_next_slot(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> None:
        """Fill the next step's slot while the current step still replays.

        The worker calls this on its prepare thread one step ahead of `execute`.
        Only a plain decode step whose graph the slot already holds is filled;
        `execute` fills any other step itself.
        """
        # Scheduler batch ids start at one; zero is the uninitialized value and tells no two steps apart.
        # mRoPE keeps its [3, N] positions on a mixed batch, which is not a plain decode step either.
        if (
            metadata.batch_id <= 0
            or positions.shape != input_ids.shape
            or self.execution_metadata_builders
            or not self.attention_backend.prepares_graph_step
        ):
            return
        preparation = self.prepare_execution(input_ids, metadata)
        if (
            preparation is None
            or preparation.decode_metadata is None
            or preparation.padded_batch_size != preparation.padded_num_requests
        ):
            return
        graph_key = self._resolve_graph_key(preparation)
        # Choosing the slot and taking its lock happen together, so `execute` cannot start filling it in between.
        with self._slot_lock:
            slot = self._slots[(self._active_slot + 1) % len(self._slots)]
            slot.lock.acquire()
        try:
            entry = slot.graphs.get(graph_key)
            # Only a captured graph is filled, so no capture writes this slot; an early call keeps the pending fill.
            if entry is None or slot.prepared is not None:
                return
            current_stream = torch.npu.current_stream()
            current_stream.wait_event(slot.released)
            if self._update_done_event is not None:
                # A step that filled its own slot updates these tasks on the update stream.
                current_stream.wait_event(self._update_done_event)
            self._fill_entry(entry, input_ids, positions, preparation)
            self.attention_backend.prepare_graph_step(entry.static_metadata, entry.execution_state)
            self._update_graph_tasks(current_stream, entry.graph_tasks, ahead=True)
            ready = torch.npu.Event()
            ready.record()
            slot.prepared = _PreparedStep(metadata.batch_id, entry, ready)
        finally:
            slot.lock.release()

    def _claim_slot(self, metadata: AttentionMetadata, graph_key: _GraphKey | None) -> tuple[int, AclGraphEntry | None]:
        """Take the next slot, and its entry when the prepare thread already filled it for this batch."""
        if not self.has_prepared_slots:
            return 0, None
        with self._slot_lock:
            self._active_slot = index = (self._active_slot + 1) % len(self._slots)
            slot = self._slots[index]
            with slot.lock:
                prepared, slot.prepared = slot.prepared, None
        if prepared is None:
            return index, None
        # A discarded fill still writes this slot, so its writes must land first either way.
        torch.npu.current_stream().wait_event(prepared.ready)
        if (
            prepared.batch_id == metadata.batch_id
            and graph_key is not None
            and slot.graphs.get(graph_key) is prepared.entry
        ):
            return index, prepared.entry
        # The next task update waits for this event, so it cannot land before the discarded rebind.
        self._record_replay_done(torch.npu.current_stream())
        return index, None

    def _prepare_graph_entry(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        *,
        graph_key: _GraphKey,
        eplb: EplbRuntimeState | None = None,
        input_batch: InputBatch | None = None,
        slot: int = 0,
    ) -> AclGraphEntry:
        metadata = preparation.metadata
        uses_request_page_layout = preparation.decode_metadata is None
        # Request-row entries allocate private inputs, so they belong to no particular slot.
        graphs = self._graphs if uses_request_page_layout else self._slots[slot].graphs
        entry = graphs.get(graph_key)
        first_capture = entry is None

        stream = self._stream
        current_stream = torch.npu.current_stream()
        if uses_request_page_layout and self._replay_done_event is not None:
            current_stream.wait_event(self._replay_done_event)
        if self._update_done_caller_stream is not None:
            # Task updates still read static metadata after replay.
            # The previous caller is already ordered after the replay stream.
            if not uses_request_page_layout and not _same_npu_stream(current_stream, self._update_done_caller_stream):
                current_stream.wait_stream(stream)
            current_stream.wait_event(self._update_done_event)

        if self._taskless_replay_stream is not None and not _same_npu_stream(
            current_stream, self._taskless_replay_stream
        ):
            current_stream.wait_stream(self._taskless_replay_stream)

        if entry is None:
            entry = self._allocate_entry(input_ids, preparation, slot=slot)

        self._prepare_graph_eplb_state(entry, eplb, metadata)
        self._fill_entry(entry, input_ids, positions, preparation)

        capture_linear_state = first_capture and entry.static_metadata.linear_state_indices is not None
        if capture_linear_state:
            current_stream.wait_stream(stream)
            # Slot zero is reserved for padding. Only scratch checkpoints are
            # initialized; the request metadata and live state stay untouched.
            self._initialize_linear_graph_scratch()
            entry.static_metadata.linear_state_indices.zero_()
            accepted = entry.static_metadata.num_accepted_tokens
            if accepted is not None:
                accepted.fill_(1)
                entry.static_metadata.num_accepted_tokens_host_values = (1,) * accepted.numel()

        self._bind_graph_input_batch(entry, input_batch)
        self._prepare_attention(entry, replay=not uses_request_page_layout and not first_capture)
        if first_capture:
            with device_capture_lock(self.device):
                self._capture(entry)
            if capture_linear_state:
                # Capture reads the persistent state indices. Restore real
                # metadata only after capture, then refresh derived tables in place.
                current_stream.wait_stream(stream)
                self._fill_entry(entry, input_ids, positions, preparation)
                self._bind_graph_input_batch(entry, input_batch)
                self._prepare_attention(entry, replay=True)
            graphs[graph_key] = entry
        return entry

    def _allocate_entry(
        self,
        input_ids: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        *,
        slot: int = 0,
    ) -> AclGraphEntry:
        metadata = preparation.metadata
        padded_batch_size = preparation.padded_batch_size
        padded_num_kv_sequences = preparation.padded_num_requests
        query_width = padded_batch_size // padded_num_kv_sequences
        decode_metadata = preparation.decode_metadata
        uses_request_page_layout = decode_metadata is None
        page_capacity = preparation.page_capacity
        device = input_ids.device
        buffers = self._slots[slot].buffers
        storage = None if uses_request_page_layout else buffers

        def allocate(
            name: str,
            shape: tuple[int, ...],
            *,
            dtype: torch.dtype,
            capacity: int | None = None,
        ) -> torch.Tensor:
            if storage is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return storage.get(("input", name), shape, dtype=dtype, device=device, capacity=capacity).zero_()

        max_blocks_per_sequence = page_capacity if uses_request_page_layout else self._capacity_page_limit()
        table_capacity = page_capacity or max_blocks_per_sequence
        if uses_request_page_layout:
            kv_bound = table_capacity * self.attention_backend.logical_page_size
            shared_full_padding = None
        else:
            kv_bound = query_width
            shared_layout = getattr(self.attention_backend, "shared_kv_layout", None)
            shared_full_padding = (
                int(shared_layout.full_read_padding_row)
                if shared_layout is not None and getattr(shared_layout, "bank_bytes", False)
                else None
            )

        static_block_table = None
        if self._private_swa_window or not self._group_infos:
            static_block_table = allocate(
                "block_table",
                (padded_num_kv_sequences, table_capacity),
                dtype=torch.int32,
                capacity=self.max_batch * max_blocks_per_sequence,
            )

        entry = AclGraphEntry()
        entry.batch_size = padded_batch_size
        entry.execution_state = AclGraphExecutionState(
            {},
            serial_workspace_pool=self._slots[slot].workspace_pool if storage is not None else None,
            serial_buffers=storage,
        )
        entry.static_input_ids = allocate("input_ids", (padded_batch_size,), dtype=input_ids.dtype)
        full_tables = getattr(self.attention_backend, "uses_full_kv_graph_tables", False)
        entry.static_positions = allocate(
            "positions", (padded_batch_size,), dtype=torch.int64 if full_tables else torch.int32
        )

        def optional_input(name: str, value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return buffers.get(
                ("input", name), (padded_batch_size, *value.shape[1:]), dtype=value.dtype, device=value.device
            )

        entry.static_input_embedding = optional_input("input_embedding", preparation.input_embedding)
        entry.static_mtp_topk_indices = optional_input("mtp_topk_indices", preparation.mtp_topk_indices)
        has_linear_checkpoint_state = (
            self._has_linear_cache
            and not uses_request_page_layout
            and (
                self._checkpoint_stride not in (None, 1)
                or getattr(metadata, "num_accepted_tokens", None) is not None
                or bool(getattr(metadata, "num_accepted_tokens_host_values", ()))
            )
        )
        entry.static_metadata = StaticGraphAttentionMetadata(
            fixed_graph_kv_bound=not uses_request_page_layout and self._kv_capacity_mode in ("host", "fixed_device"),
            slot_mapping=allocate(
                "slot_mapping",
                (padded_batch_size,),
                dtype=torch.int32,
            ),
            q_cu_seq_lens=torch.arange(0, padded_batch_size + 1, query_width, dtype=torch.int32, device=device),
            q_cu_seq_lens_host_values=range(0, padded_batch_size + 1, query_width),
            linear_state_indices=(
                allocate(
                    "linear_state_indices",
                    (padded_num_kv_sequences,),
                    dtype=torch.int32,
                )
                if self._has_linear_cache and not uses_request_page_layout
                else None
            ),
            num_accepted_tokens=(
                torch.ones(padded_num_kv_sequences, dtype=torch.int32, device=device)
                if has_linear_checkpoint_state
                else None
            ),
            kv_seq_lens_host_values=[kv_bound] * padded_num_kv_sequences,
            block_table=static_block_table,
            shared_full_block_table=(
                torch.full_like(static_block_table, shared_full_padding) if shared_full_padding is not None else None
            ),
            shared_full_slot_mapping=(
                torch.full((padded_batch_size,), -1, dtype=torch.int32, device=device)
                if shared_full_padding is not None
                else None
            ),
            shared_full_read_padding_page=shared_full_padding if shared_full_padding is not None else 0,
            dp_execution_token_counts=(padded_batch_size,) * self.dp_size if self.dp_size > 1 else (),
            has_kv_shard=getattr(metadata, "has_kv_shard", False),
            kv_split_size=getattr(metadata, "kv_split_size", 1),
            kv_split_rank=getattr(metadata, "kv_split_rank", 0),
            dsa_graph_token_capacity=decode_metadata.token_capacity if decode_metadata is not None else 0,
            dp_sequence_counts=(padded_num_kv_sequences,) * self.dp_size if self.dp_size > 1 else (),
            is_causal=getattr(metadata, "is_causal", True),
            # One mask slot per padded row across all DP ranks. aclnnMegaMoe
            # dispatches the fixed graph shape over EP, so padded lanes must be
            # marked inactive or they are routed as real tokens.
            mega_moe_token_mask=(
                torch.zeros(
                    padded_batch_size * self.dp_size,
                    dtype=torch.int8,
                    device=device,
                )
                if self._enable_mega_moe_token_mask and (not uses_request_page_layout or self._private_swa_window)
                else None
            ),
        )
        entry.static_metadata.kv_seq_lens = allocate("kv_seq_lens", (padded_num_kv_sequences,), dtype=torch.int32)
        if self._private_swa_window:
            entry.static_metadata.dsa_graph_mode = True
            return entry
        if uses_request_page_layout:
            entry.static_metadata.prepared_attention_state = self.attention_backend.prepare_metadata(
                cast("AttentionMetadata", entry.static_metadata)
            )
            return entry
        entry.static_metadata.multi_block_tables = self.attention_backend.create_graph_block_tables(
            padded_num_kv_sequences,
            self.max_model_len,
            max_blocks_per_sequence,
        )
        if entry.static_metadata.multi_block_tables:
            entry.static_metadata.dsa_graph_block_table_cols = max_blocks_per_sequence
            entry.static_metadata.dsa_graph_mode = True
            entry.static_metadata.dsa_positions = (
                entry.static_positions if full_tables else torch.empty_like(entry.static_positions, dtype=torch.int64)
            )
        return entry

    def _fill_entry(
        self,
        entry: AclGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
    ) -> None:
        metadata = preparation.metadata
        decode_metadata = preparation.decode_metadata
        batch_size = input_ids.shape[0]
        padded_batch_size = entry.batch_size
        static_metadata = entry.static_metadata
        lengths = cast("torch.Tensor", static_metadata.kv_seq_lens)
        if static_metadata.has_kv_shard:
            static_metadata.local_slot_mapping = metadata.local_slot_mapping
        offsets = metadata.q_cu_seq_lens_host_values
        dsa_tables = static_metadata.multi_block_tables
        sources = getattr(metadata, "multi_block_tables", ()) if self._group_infos else ()
        active = static_metadata.num_actual_requests = len(offsets) - 1 if sources or not self._group_infos else 0
        query_width = static_metadata.q_cu_seq_lens_host_values[1]
        if static_metadata.mega_moe_token_mask is not None:
            if self.dp_size == 1:
                counts = (offsets[-1] if active else 0,)
            else:
                counts = getattr(metadata, "raw_dp_execution_token_counts", None) or metadata.dp_execution_token_counts
            self._fill_mega_moe_token_mask(entry, counts)
        full_tables = getattr(self.attention_backend, "uses_full_kv_graph_tables", False)
        if decode_metadata is None or full_tables:
            entry.static_input_ids[:batch_size].copy_(input_ids)
            entry.static_positions[:batch_size].copy_(positions)
            if padded_batch_size > batch_size:
                entry.static_input_ids[batch_size:].zero_()
                entry.static_positions[batch_size:].zero_()
        if self._private_swa_window or full_tables:
            tables = dsa_tables or (cast("torch.Tensor", static_metadata.block_table),)
            if not active:
                for table in tables:
                    table.zero_()
                lengths.zero_()
                return
            num_sequences = batch_size // query_width
            if self._private_swa_window:
                sources = sources[:1]
            for target, source, group in zip(tables, sources, self._group_infos, strict=True):
                if source is None:
                    raise ValueError("CSA2 requires all manager tables")
                rows, columns = source.shape
                pages = target.size(1)
                if self._private_swa_window:
                    if columns < pages:
                        page_size = self.attention_backend.logical_page_size
                        history = max(metadata.kv_seq_lens_host_values) - query_width
                        pages = min(pages, (history + page_size - 1) // page_size)
                elif not rows or num_sequences % rows or not columns:
                    raise ValueError("CSA2 requires aligned, non-empty manager tables")
                elif columns > pages and group.cache_type != DSA_CACHE_SLIDING_WINDOW:
                    raise ValueError("CSA2 exceeds the captured page-table capacity")
                values = source[:, : target.size(1)].to(device=target.device, non_blocking=True)
                if columns < pages and group.cache_type == DSA_CACHE_SLIDING_WINDOW:
                    values = values.repeat(1, (pages + columns - 1) // columns)
                copied = min(values.size(1), target.size(1))
                target[:num_sequences, :copied].view(rows, num_sequences // rows, -1).copy_(values[:, None, :copied])
                if not self._private_swa_window and copied < pages:
                    target[:num_sequences, copied:].fill_(-1)
                target[num_sequences:].zero_()
            ends = cast("torch.Tensor", (decode_metadata or metadata).kv_seq_lens)
            sequences_per_request = num_sequences // ends.numel()
            if sequences_per_request == 1:
                lengths[:num_sequences].copy_(ends, non_blocking=True)
            else:
                steps = torch.arange(1 - sequences_per_request, 1, dtype=ends.dtype, device=ends.device)
                torch.add(ends[:, None], steps, out=lengths[:num_sequences].view(-1, sequences_per_request))
            lengths[num_sequences:].zero_()
            return
        if decode_metadata is None:
            block_table = cast("torch.Tensor", metadata.block_table)
            static_table = cast("torch.Tensor", static_metadata.block_table)
            kv_lens = cast("torch.Tensor", metadata.kv_seq_lens)
            kv_host = cast("list[int]", metadata.kv_seq_lens_host_values)
            sequence_count = block_table.shape[0]
            page_size = self.attention_backend.logical_page_size
            pages = (max(kv_host) + page_size - 1) // page_size
            static_metadata.slot_mapping[:batch_size].copy_(metadata.slot_mapping)
            static_metadata.slot_mapping[batch_size:].fill_(-1)
            static_table[:sequence_count, :pages].copy_(block_table[:, :pages])
            if sequence_count > 1:
                columns = torch.arange(pages, dtype=torch.int32, device=static_table.device)
                static_table[:sequence_count, :pages].masked_fill_(columns * page_size >= kv_lens[:, None], 0)
            static_table[:sequence_count, pages:].zero_()
            static_table[sequence_count:].zero_()
            lengths[:sequence_count].copy_(kv_lens)
            lengths[sequence_count:].fill_(query_width)
            cast("list[int]", static_metadata.kv_seq_lens_host_values)[:] = kv_host + [query_width] * (
                static_table.shape[0] - sequence_count
            )
            return
        block_table = decode_metadata.block_table
        num_requests = block_table.shape[0]
        for manager_id, target in enumerate(dsa_tables):
            source = sources[manager_id] if active else None
            if source is None:
                target.zero_()
                continue
            if source.ndim != 2 or source.shape[0] != num_requests:
                raise RuntimeError(f"ACL graph DSA manager {manager_id} needs one 2D block-table row per request")
            if source.shape[1] > target.shape[1]:
                raise RuntimeError(
                    f"ACL graph DSA manager {manager_id} requires {source.shape[1]} "
                    f"columns, capacity is {target.shape[1]}"
                )
            target[:num_requests, : source.shape[1]].copy_(source)
            target[:num_requests, source.shape[1] :].fill_(-1)
            target[num_requests:].zero_()

        full_table = static_metadata.shared_full_block_table
        full_slots = cast("torch.Tensor", static_metadata.shared_full_slot_mapping)
        source_table = source_slots = None
        if full_table is not None:
            source_table = getattr(metadata, "shared_full_block_table", None)
            source_slots = getattr(metadata, "shared_full_slot_mapping", None)
            if active or source_table is not None or source_slots is not None:
                if source_table is None or source_slots is None:
                    raise ValueError("mirrored shared Full graph requires native final block tables and token slots")
                if (
                    source_table.ndim != 2
                    or source_table.shape[0] != num_requests
                    or source_slots.shape != (batch_size,)
                    or source_table.dtype != torch.int32
                    or source_slots.dtype != torch.int32
                    or source_table.device != full_table.device
                    or source_slots.device != full_slots.device
                    or not source_table.is_contiguous()
                    or not source_slots.is_contiguous()
                    or getattr(metadata, "shared_full_read_padding_page", None)
                    != static_metadata.shared_full_read_padding_page
                ):
                    raise ValueError("shared Full graph addresses must match the final native batch layout")

        dsa_positions = static_metadata.dsa_positions
        slot_mapping = getattr(metadata, "slot_mapping", None)
        if slot_mapping is not None and slot_mapping.shape != (batch_size,):
            slot_mapping = None
        host_slots = None
        if slot_mapping is None or dsa_positions is not None:
            host_slots = getattr(metadata, "new_cache_slots_host_values", None)
        if slot_mapping is not None:
            slot_mapping = slot_mapping.to(device=input_ids.device, dtype=torch.int32).contiguous()
        elif host_slots is not None and len(host_slots) == batch_size:
            slot_mapping = torch.tensor(host_slots, dtype=torch.int32, device=input_ids.device)
        else:
            slot_mapping = torch.zeros(batch_size, dtype=torch.int32, device=input_ids.device)

        if (state_buffer := static_metadata.linear_state_indices) is not None:
            checkpoint = metadata if active else None
            state_indices = getattr(checkpoint, "linear_state_indices", None)
            accepted_buffer = static_metadata.num_accepted_tokens
            if accepted_buffer is not None:
                if active and state_indices is None:
                    raise ValueError("checkpoint decode requires state indices")
                accepted = getattr(checkpoint, "num_accepted_tokens", None)
                accepted_host = tuple(getattr(checkpoint, "num_accepted_tokens_host_values", ()))
                if accepted is not None and accepted.shape != (num_requests,):
                    raise ValueError("linear verify accepted counts must be sequence-scoped")
                if accepted_host:
                    if len(accepted_host) != num_requests:
                        raise ValueError("checkpoint accepted counts must be sequence-scoped")
                    if accepted is None:
                        accepted = torch.tensor(accepted_host, dtype=torch.int32, device=accepted_buffer.device)
                elif accepted is not None and (
                    accepted.dtype != torch.int32
                    or accepted.device != cast("torch.Tensor", state_indices).device
                    or not accepted.is_contiguous()
                ):
                    raise ValueError("linear verify requires final contiguous int32 accepted counts")
                if accepted is None:
                    accepted_buffer.fill_(1)
                else:
                    accepted_buffer[:num_requests].copy_(accepted)
                    accepted_buffer[num_requests:].fill_(1)
                static_metadata.num_accepted_tokens_host_values = (
                    accepted_host + (1,) * (accepted_buffer.numel() - num_requests) if accepted_host else ()
                )
            if state_indices is not None:
                state_buffer[:num_requests].copy_(state_indices)
                state_buffer[num_requests:].zero_()
            else:
                state_buffer.zero_()

        padded_num_requests = lengths.numel()
        if full_table is not None:
            padding_page = static_metadata.shared_full_read_padding_page
            if source_table is None:
                full_table.fill_(padding_page)
                full_slots.fill_(-1)
            else:
                copy_cols = min(source_table.shape[1], full_table.shape[1])
                full_table[:num_requests, :copy_cols].copy_(source_table[:, :copy_cols])
                full_table[:num_requests, copy_cols:].fill_(padding_page)
                full_slots[:batch_size].copy_(cast("torch.Tensor", source_slots))
                if padded_batch_size > batch_size:
                    full_table[num_requests:].fill_(padding_page)
                    full_slots[batch_size:].fill_(-1)
        kv_seq_lens = decode_metadata.kv_seq_lens
        kv_seq_lens_host_values = decode_metadata.kv_seq_lens_host_values
        if dsa_positions is not None:
            static_metadata.new_cache_slots_host_values = (
                host_slots[:batch_size] + [0] * (padded_batch_size - batch_size)
                if host_slots is not None and len(host_slots) >= batch_size
                else []
            )
            dsa_positions[:batch_size].copy_(positions)
            if padded_batch_size > batch_size:
                dsa_positions[batch_size:].zero_()
        xllm_kernel.update_decode_graph_metadata(
            input_ids,
            positions,
            slot_mapping,
            kv_seq_lens,
            entry.static_input_ids,
            entry.static_positions,
            static_metadata.slot_mapping,
            lengths,
        )
        if kv_seq_lens_host_values is not None:
            static_kv_seq_lens = cast("list[int]", static_metadata.kv_seq_lens_host_values)
            static_kv_seq_lens[:num_requests] = kv_seq_lens_host_values
            if padded_num_requests > num_requests:
                static_kv_seq_lens[num_requests:] = [query_width] * (padded_num_requests - num_requests)

        input_embedding, mtp_topk_indices = preparation.input_embedding, preparation.mtp_topk_indices
        if input_embedding is not None:
            entry.static_input_embedding[:batch_size].copy_(input_embedding)
            if padded_batch_size > batch_size:
                entry.static_input_embedding[batch_size:].zero_()

        if mtp_topk_indices is not None:
            static_topk = cast("torch.Tensor", entry.static_mtp_topk_indices)
            static_topk[:batch_size].copy_(mtp_topk_indices)
            if padded_batch_size > batch_size:
                static_topk[batch_size:].zero_()

        if static_metadata.block_table is not None:
            copy_cols = min(block_table.shape[1], static_metadata.block_table.shape[1])
            static_metadata.block_table[:num_requests, :copy_cols].copy_(block_table[:, :copy_cols])
            # Drop old page IDs that VMM may have unmapped since the last replay.
            static_metadata.block_table[:num_requests, copy_cols:].zero_()
            if padded_num_requests > num_requests:
                static_metadata.block_table[num_requests:].zero_()

        if self._kv_capacity_mode in ("device", "fixed_device"):
            static_metadata.prepared_attention_state = self.attention_backend.prepare_metadata(static_metadata)

    @cached_property
    def _windowed_page_capacity(self) -> int | None:
        backend = self.attention_backend
        if self._private_swa_window or (
            isinstance(backend, NpuPagedAttentionBackend) and not backend.is_mla and backend.sliding_window > 0
        ):
            return max(1, self._capacity_page_limit() - 1)
        return None

    def _request_decode_page_capacity(self, query_width: int, kv_length: int) -> int:
        page_size = self.attention_backend.logical_page_size
        warmup_length = min(self.max_model_len, page_size * REQUEST_DECODE_WARMUP_CONTEXT_PAGES)
        required_pages = (max(kv_length, warmup_length + query_width) + page_size - 1) // page_size
        return 1 << (required_pages - 1).bit_length()
