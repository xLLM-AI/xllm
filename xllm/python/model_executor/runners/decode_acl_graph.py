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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from scripts.logger import logger
from xllm.python import kernels
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    LayerCache,
    SharedKVCacheLayout,
)
from xllm.python.attention.dsa_metadata import DSA_CACHE_SLIDING_WINDOW
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.model_executor.forward_context import (
    AclGraphBufferPool,
    AclGraphExecutionState,
    EplbRuntimeState,
    LayerSynchronizer,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.acl_graph import (
    AclGraphEntry,
    AclGraphRunner,
    StaticGraphAttentionMetadata,
    device_capture_lock,
)
from xllm.python.model_executor.runners.base import ModelExecutionOutput
from xllm.python.model_executor.runners.decode_cuda_graph import _decode_bucket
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
    token_capacity_bucket: int = 0


@dataclass(frozen=True, slots=True)
class DecodeAclGraphPreparation:
    """Admitted layout and borrowed metadata for one prepare/warmup/replay call.

    Keep this result local to the execution; scheduler metadata may change
    before the next call. Tensor storage is borrowed rather than copied.
    """

    metadata: AttentionMetadata
    # Physical token rows after padding, including every row of a draft block.
    padded_batch_size: int
    padded_num_requests: int
    decode_metadata: DecodeAclGraphMetadata | None = None
    page_capacity: int = 0

    @property
    def query_width(self) -> int:
        """Padded rows per sequence: one for ordinary decode, the block size for a draft step."""
        return self.padded_batch_size // self.padded_num_requests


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
    rhs_id = getattr(rhs, "npu_stream", None)
    return lhs_id is not None and rhs_id is not None and lhs_id == rhs_id


class _DsaGraphMetadataView:
    __slots__ = ("_base", "block_table", "multi_block_tables", "q_cu_seq_lens_host_values")

    def __init__(
        self,
        base: AttentionMetadata,
        block_table: torch.Tensor,
        multi_block_tables: tuple[torch.Tensor, ...],
    ) -> None:
        self._base = base
        self.block_table = block_table
        self.multi_block_tables = multi_block_tables
        self.q_cu_seq_lens_host_values = base.q_cu_seq_lens_host_values

    def __getattr__(self, name: str) -> object:
        return getattr(self._base, name)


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
        super().__init__(model, attention_backend, device)
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.max_batch = (max_batch + dp_size - 1) // dp_size
        self.max_model_len = max_model_len
        self.num_speculative_tokens = num_speculative_tokens
        self._private_swa_window = getattr(attention_backend, "private_swa_window", False)
        self._fixed_dp_graph_layout = self._private_swa_window or fixed_dp_graph_layout
        self._graph_context_kv_writer: Callable[..., torch.Tensor] | None = None
        self._max_capture_tokens: int | None = getattr(model, "graph_capture_token_limit", None)
        self._enable_decode_no_padding = enable_graph_mode_decode_no_padding
        # New exact shapes can arrive while native input preparation copies
        # the next batch on another thread. Only this thread captures the
        # runner's owned static buffers.
        if enable_graph_mode_decode_no_padding:
            self._capture_error_mode = "thread_local"
        self._serial_workspace_pool: list[torch.Tensor] = []
        self._serial_buffers = AclGraphBufferPool(self.max_batch)
        self._kv_capacity_graphs = kv_capacity_mode is not None
        if self._kv_capacity_graphs and dp_size != 1:
            raise ValueError("KV-capacity ACL graphs require DP size one")
        self._device_kv_lengths = kv_capacity_mode in ("device", "fixed_device")
        self._fixed_graph_kv_bound = kv_capacity_mode == "fixed_device"
        self._has_index_cache = False
        self._has_linear_cache = False
        self._checkpoint_stride: int | None = None
        self._graphs: dict[_GraphKey | int, AclGraphEntry] = {}
        self._slots = [_GraphSlot(self._graphs, self._serial_buffers, self._serial_workspace_pool)]
        # The worker's prepare thread fills a second slot during the current replay. Under DP that
        # thread would have to join the graph-key collective, and capacity graphs exist from startup.
        self._double_buffer = enable_double_buffer and dp_size == 1
        if self._double_buffer and not self._kv_capacity_graphs:
            self._add_prepare_slot()
        self._active_slot = 0
        self._slot_lock = threading.Lock()
        self._startup_batch_shapes: set[tuple[int, int | None]] = set()
        self._dp_graph_variants: dict[_GraphKey, int] = {}
        self._enable_mega_moe_token_mask = enable_mega_moe_token_mask
        self._update_done_caller_stream: torch.npu.Stream | None = None
        self._taskless_replay_stream: torch.npu.Stream | None = None

    def _add_prepare_slot(self) -> None:
        self._slots.append(_GraphSlot({}, AclGraphBufferPool(self.max_batch), []))
        for slot in self._slots:
            slot.released = torch.npu.Event()

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        super().bind_layer_caches(layer_caches)
        self._max_capture_tokens = getattr(self.model, "graph_capture_token_limit", None)
        # The backend classifies itself as MLA from the caches it is given, so
        # its device-length support is only settled once they are bound.
        if self._device_kv_lengths and not self.attention_backend.supports_device_kv_lengths:
            logger.info(
                "Python decode KV capacity graphs off: backend=%s takes its KV lengths from host",
                type(self.attention_backend).__name__,
            )
            self._kv_capacity_graphs = False
            self._device_kv_lengths = False
            self._fixed_graph_kv_bound = False
            if self._double_buffer:
                self._add_prepare_slot()
        self._has_index_cache = any(cache.index is not None for cache in layer_caches)
        self._has_linear_cache = any(cache.conv is not None or cache.ssm is not None for cache in layer_caches)
        self._checkpoint_stride = next(
            (
                stride
                for builder in self.execution_metadata_builders
                if (stride := getattr(builder, "decode_graph_checkpoint_stride", None)) is not None
            ),
            None,
        )
        self._graph_context_kv_writer = getattr(self.model, "write_decode_context_kv", None)
        if (
            self._graph_context_kv_writer is None
            and getattr(self.model, "context_projection_weight", None) is not None
            and all(cache.key is not None and cache.value is not None and cache.swa is None for cache in layer_caches)
        ):
            self._graph_context_kv_writer = self.model.write_context_kv

    @property
    def captures_kv_writes(self) -> bool:
        return self._graph_context_kv_writer is not None

    @property
    def _uses_grouped_verify(self) -> bool:
        # Native CSA2 derives slots inside the graph from its per-manager tables.
        # The backend selects the device-length path when caches are bound.
        return not self._private_swa_window and getattr(self.attention_backend, "uses_full_kv_graph_tables", False)

    @torch.inference_mode()
    def _capture_kv_write_variants(self, metadata: AttentionMetadata) -> None:
        max_rows = (metadata.q_cu_seq_lens.numel() - 1) * (self.num_speculative_tokens + 1)
        missing_rows = [
            1 << power for power in reversed(range((max_rows - 1).bit_length() + 1)) if (1 << power) not in self._graphs
        ]
        if not missing_rows:
            return
        weight = cast("torch.Tensor", self.model.context_projection_weight)
        write_context_kv = self._graph_context_kv_writer
        assert write_context_kv is not None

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

    def _shared_kv_layout(self) -> SharedKVCacheLayout | None:
        """Return the backend's shared physical-cache layout, when enabled.

        The layout is owned by the attention backend because it is derived from
        the cache views bound there. Keep this runner compatible with older
        backends while the Python bridge is being rolled out: a missing
        descriptor means the legacy per-cache allocation is in use.
        """
        layout = getattr(self.attention_backend, "shared_kv_layout", None)
        if layout is None:
            layout = getattr(self.attention_backend, "_shared_kv_layout", None)
        if callable(layout):
            layout = layout()
        return layout

    def _initialize_linear_graph_scratch(self) -> None:
        """Initialize graph-owned recurrent state without crossing cache views."""
        shared_layout = self._shared_kv_layout()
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
        """Admit a step and return metadata reusable until its replay is queued.

        The caller owns this result for one execution only. Keep it local to
        that call so scheduler updates are decoded again on the next step.
        """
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
        if is_graph_warmup and self.captures_kv_writes:
            self._capture_kv_write_variants(metadata)
        if metadata.is_prefill or metadata.is_chunked_prefill:
            return None
        group_infos = getattr(self.attention_backend, "group_infos", None)
        if not getattr(self.attention_backend, "moe_graph_capturable", True):
            return None
        metadata = self._normalize_dsa_metadata(metadata)
        if group_infos is not None and len(getattr(metadata, "multi_block_tables", ()) or ()) < len(group_infos):
            return None
        if self._fixed_dp_graph_layout and (input_embedding is not None or mtp_topk_indices is not None):
            raise ValueError("Fixed DP graphs require token-only decode inputs")
        offsets = getattr(metadata, "graph_q_cu_seq_lens_host_values", None) or metadata.q_cu_seq_lens_host_values
        idle_verify = self._uses_grouped_verify and len(offsets) == 1
        if len(offsets) == 1:
            offsets = (0, batch_size if idle_verify or self._private_swa_window else 1)
        num_requests = len(offsets) - 1
        query_width = offsets[1] if num_requests > 0 else 0
        uniform_queries = (
            query_width > 0
            and offsets[-1] == batch_size
            and all(offset == i * query_width for i, offset in enumerate(offsets))
        )
        if self._private_swa_window or (not getattr(metadata, "is_causal", True) and group_infos is None):
            if input_embedding is not None or mtp_topk_indices is not None or not uniform_queries:
                return None
            return self._prepare_request_execution(offsets, metadata)
        if not uniform_queries:
            self._reject_layout("decode requires uniform request widths covering every input token")
            return None
        if self._checkpoint_stride is not None:
            if query_width > self._checkpoint_stride:
                self._reject_layout("decode request width exceeds the checkpoint stride")
                return None
        elif batch_size != num_requests and self._shared_kv_layout() is not None:
            return None

        execution_counts: Sequence[int] | None = None
        if self.dp_size > 1:
            execution_counts = getattr(metadata, "dp_execution_token_counts", None)
            if execution_counts is None or len(execution_counts) != self.dp_size:
                raise RuntimeError(
                    "DP decode step requires valid dp_execution_token_counts "
                    f"(got {execution_counts!r}, expected length {self.dp_size})."
                )
            if any(count <= 0 for count in execution_counts):
                raise RuntimeError(f"DP execution token counts must be positive, got {execution_counts}")
            dp_is_decode = getattr(metadata, "dp_is_decode", None)
            if dp_is_decode is not None and not all(dp_is_decode):
                return None
        largest_batch = max(execution_counts) if execution_counts is not None else batch_size
        if largest_batch > self.max_batch:
            return None
        if execution_counts is not None and execution_counts[self.dp_rank] != batch_size:
            raise RuntimeError(
                "DP execution token count does not match the local input: "
                f"rank={self.dp_rank}, rows={batch_size}, counts={execution_counts}"
            )
        if execution_counts is not None and any(count % query_width for count in execution_counts):
            raise ValueError("decode graph requires complete fixed-width requests")
        # CSA2 addresses the committed prefix separately for every verification
        # token. The scheduler still sends only one row per request.
        if self._uses_grouped_verify:
            query_width = 1
        padded_num_requests = largest_batch // query_width
        if not self._enable_decode_no_padding:
            padded_num_requests = min(_decode_bucket(padded_num_requests), self.max_batch // query_width)
        padded_batch_size = padded_num_requests * query_width
        if self._max_capture_tokens is not None and padded_batch_size > self._max_capture_tokens:
            return None
        if (
            self._kv_capacity_graphs
            and not is_graph_warmup
            and (padded_batch_size, padded_num_requests) not in self._startup_batch_shapes
        ):
            return None

        slot_mapping = getattr(metadata, "slot_mapping", None)
        if slot_mapping is not None and slot_mapping.numel():
            if not idle_verify and slot_mapping.shape != input_ids.shape:
                self._reject_layout("slot_mapping must contain one slot per token")
                return None
        elif not isinstance(metadata, _DsaGraphMetadataView):
            host_slots = getattr(metadata, "new_cache_slots_host_values", None)
            if host_slots is None or len(host_slots) != batch_size:
                return None
        if self._has_linear_cache or not self.attention_backend.is_mla:
            for name in ("has_initial_state", "linear_state_indices"):
                state = getattr(metadata, name, None)
                if state is not None and state.shape != (num_requests,):
                    return None

        decode_metadata = self._decode_metadata(metadata)
        if decode_metadata is None:
            return None
        if decode_metadata.block_table.shape[0] != num_requests:
            self._reject_layout("decode requires one block table per request")
            return None
        page_capacity = 0
        if self._kv_capacity_graphs:
            page_capacity = kv_capacity_bucket(
                decode_metadata.kv_seq_lens_host_values,
                self._logical_page_size,
                self._capacity_tiers(),
                decode_metadata.block_table.shape[1],
            )
        return DecodeAclGraphPreparation(
            metadata=metadata,
            padded_batch_size=padded_batch_size,
            decode_metadata=decode_metadata,
            page_capacity=page_capacity,
            padded_num_requests=padded_num_requests,
        )

    def _normalize_dsa_metadata(
        self,
        metadata: AttentionMetadata,
    ) -> AttentionMetadata:
        """Normalize busy and dummy DSA batches alike so every DP rank selects the same runner."""
        if isinstance(metadata, _DsaGraphMetadataView):
            return metadata
        group_infos = getattr(self.attention_backend, "group_infos", None)
        tables = getattr(metadata, "multi_block_tables", ()) or ()
        if self._private_swa_window and tables:
            return cast("AttentionMetadata", _DsaGraphMetadataView(metadata, tables[0], tuple(tables)))
        if group_infos is None:
            return metadata
        if not tables:
            # Speculative workers materialize a full-width query on idle ranks,
            # so a positive query length alone does not imply a live request.
            raw = getattr(metadata, "raw_dp_execution_token_counts", ())
            idle = self._fixed_dp_graph_layout and len(raw) == self.dp_size and raw[self.dp_rank] == 0
            if not idle and len(metadata.q_cu_seq_lens_host_values) > 1:
                return metadata
            padding = torch.zeros((1, 1), dtype=torch.int32)
            view = _DsaGraphMetadataView(metadata, padding, (padding,) * len(group_infos))
            view.q_cu_seq_lens_host_values = (0,)
            return cast("AttentionMetadata", view)
        elif len(tables) < len(group_infos) or tables[0].dim() != 2:
            return metadata
        block_table = getattr(metadata, "block_table", None)
        if block_table is None:
            block_table = tables[0]
        return cast(
            "AttentionMetadata",
            _DsaGraphMetadataView(metadata, block_table, tuple(tables)),
        )

    def _has_compatible_index_history(self, metadata: AttentionMetadata, block_table: torch.Tensor) -> bool:
        # Only dense index-history gathers need the backend's static KV cap.
        if not self._has_index_cache or getattr(self.model, "uses_paged_indexer", False):
            return True
        max_kv_cap = getattr(self.attention_backend, "graph_index_history_max_kv", None)
        if max_kv_cap is None:
            return True
        page_size = self.attention_backend.page_size
        if max_kv_cap <= 0 or page_size <= 0 or max_kv_cap % page_size:
            return False
        if self.dp_size > 1:
            global_kv_lengths: Sequence[int] | None = getattr(metadata, "dp_global_kv_max_seq_lens", None)
            if global_kv_lengths is None:
                return False
            if not isinstance(global_kv_lengths, Sequence):
                raise RuntimeError("DP index-history lengths must be a host sequence")
            if not global_kv_lengths:
                return False
            if len(global_kv_lengths) != self.dp_size:
                raise RuntimeError(f"DP index-history lengths must contain {self.dp_size} entries")
            if any(
                not isinstance(length, int) or isinstance(length, bool) or length < 0 for length in global_kv_lengths
            ):
                raise RuntimeError("DP index-history lengths must be nonnegative host integers")
            # All ranks, including dummy ranks, decide from the same logical history.
            # Target verify appends rows after the scheduler publishes its plan.
            max_verify_kv = max(global_kv_lengths) + self.num_speculative_tokens
            return max_verify_kv <= max_kv_cap

        return block_table.shape[1] * self._logical_page_size <= max_kv_cap

    @property
    def _logical_page_size(self) -> int:
        return int(getattr(self.attention_backend, "logical_page_size", self.attention_backend.page_size))

    def _decode_metadata(self, metadata: AttentionMetadata) -> DecodeAclGraphMetadata | None:
        block_table = metadata.block_table
        if block_table is None:
            multi_block_tables = getattr(metadata, "multi_block_tables", ()) or ()
            block_table = multi_block_tables[0] if multi_block_tables else None
        kv_seq_lens = metadata.kv_seq_lens
        if block_table is None or block_table.ndim != 2 or kv_seq_lens is None:
            self._reject_layout("decode requires a request-level block table and KV lengths")
            return None
        num_requests = block_table.shape[0]
        if not num_requests or kv_seq_lens.shape != (num_requests,):
            self._reject_layout("decode requires one KV length per request")
            return None

        if self._uses_grouped_verify:
            return DecodeAclGraphMetadata(block_table, kv_seq_lens.to(torch.int32), None)

        kv_seq_lens_host_values = getattr(metadata, "kv_seq_lens_host_values", None)
        use_host_lengths = not self.attention_backend.is_mla or getattr(
            self.attention_backend, "requires_host_kv_lengths", False
        )
        if use_host_lengths and (kv_seq_lens_host_values is None or len(kv_seq_lens_host_values) != num_requests):
            self._reject_layout("decode requires one host KV length per request")
            return None
        if not self._has_compatible_index_history(metadata, block_table):
            return None

        granularity = int(getattr(self.attention_backend, "graph_token_capacity_granularity", 0) or 0)
        capacity_bucket = 0
        if granularity:
            if self.dp_size > 1:
                max_ctx = max(getattr(metadata, "dp_global_kv_max_seq_lens", None) or (), default=0)
            elif kv_seq_lens_host_values:
                max_ctx = max(kv_seq_lens_host_values)
            else:
                max_ctx = int(kv_seq_lens.max().item())
            capacity_bucket = (max_ctx + granularity - 1) // granularity
            if not 0 < capacity_bucket <= (self.max_model_len + granularity - 1) // granularity:
                return None

        return DecodeAclGraphMetadata(
            block_table=block_table,
            kv_seq_lens=kv_seq_lens.to(torch.int32),
            kv_seq_lens_host_values=kv_seq_lens_host_values if use_host_lengths else None,
            token_capacity_bucket=capacity_bucket,
        )

    def _resolve_graph_key(
        self,
        input_ids: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        input_embedding: torch.Tensor | None,
        mtp_topk_indices: torch.Tensor | None,
    ) -> _GraphKey:
        decode_metadata = preparation.decode_metadata
        assert decode_metadata is not None
        input_signature = (
            (input_embedding.dtype, input_embedding.device, tuple(input_embedding.shape[1:]))
            if input_embedding is not None
            else (None, None, None)
        )
        topk_signature = (
            (mtp_topk_indices.dtype, mtp_topk_indices.device, tuple(mtp_topk_indices.shape[1:]))
            if mtp_topk_indices is not None
            else (None, None, None)
        )
        graph_key = (
            preparation.padded_batch_size,
            preparation.padded_num_requests,
            *input_signature,
            *topk_signature,
            decode_metadata.token_capacity_bucket,
        )
        if preparation.page_capacity:
            graph_key = (*graph_key, preparation.page_capacity)
        return self._synchronize_dp_graph_key(graph_key, input_ids)

    def _capacity_page_limit(self) -> int:
        page_size = self._logical_page_size
        return (self.max_model_len + page_size - 1) // page_size + 1

    def _capacity_tiers(self) -> tuple[int, ...]:
        page_limit = self._capacity_page_limit()
        if not self._device_kv_lengths:
            return (page_limit,)
        ordinary_decode = self._fixed_graph_kv_bound and self.num_speculative_tokens == 0
        return kv_capacity_buckets(page_limit, ordinary_decode=ordinary_decode)

    def _capacity_warmup_metadata(
        self, metadata: DecodeAclGraphMetadata, capacity_pages: int
    ) -> DecodeAclGraphMetadata:
        """Fit synthetic attention inputs to this tier without changing the producer."""
        capacity = capacity_pages * self._logical_page_size
        lengths = metadata.kv_seq_lens_host_values
        if max(lengths) <= capacity:
            return metadata
        lengths = [min(length, capacity) for length in lengths]
        block_table = metadata.block_table[:, :capacity_pages].contiguous()
        return replace(
            metadata,
            block_table=block_table,
            kv_seq_lens=metadata.kv_seq_lens.clamp(max=capacity),
            kv_seq_lens_host_values=lengths,
        )

    def warmup(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        eplb: EplbRuntimeState | None = None,
        preparation: DecodeAclGraphPreparation | None = None,
        is_graph_warmup: bool = False,
        input_batch: InputBatch | None = None,
    ) -> _GraphKey:
        if positions.shape != input_ids.shape:
            raise ValueError("Decode ACL graph positions must match input_ids")
        if preparation is None:
            preparation = self.prepare_execution(
                input_ids, metadata, input_embedding, mtp_topk_indices, is_graph_warmup=is_graph_warmup
            )
            if preparation is None:
                raise ValueError("Decode step is not eligible for ACL graph execution")
        decode_metadata = preparation.decode_metadata
        if decode_metadata is None:
            return self._warmup_request_layout(
                input_ids,
                positions,
                preparation,
                eplb=eplb,
                is_graph_warmup=is_graph_warmup,
                input_batch=input_batch,
            )
        padded_batch_size = preparation.padded_batch_size
        graph_key = self._resolve_graph_key(
            input_ids,
            preparation,
            input_embedding,
            mtp_topk_indices,
        )
        if self._kv_capacity_graphs:
            if not is_graph_warmup:
                if graph_key not in self._graphs:
                    raise RuntimeError(
                        f"KV capacity graph was not captured during startup warmup: graph_key={graph_key!r}"
                    )
                return graph_key
            capacity_pages = self._capacity_tiers()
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
                    input_embedding,
                    mtp_topk_indices,
                    graph_key=capacity_key,
                    eplb=eplb,
                    input_batch=input_batch,
                    allow_capacity_capture=True,
                )
            if len(self._graphs) != previous_count:
                logger.info(
                    "Python KV capacity warmup: runner=ordinary model=%s rows=%d capacity_pages=%s "
                    "capacity_tokens=%s binding_graphs=%d total_graphs=%d",
                    type(self.model).__name__,
                    padded_batch_size,
                    capacity_pages,
                    tuple(pages * self._logical_page_size for pages in capacity_pages),
                    len(capacity_pages),
                    len(self._graphs),
                )
            self._startup_batch_shapes.add((padded_batch_size, preparation.padded_num_requests))
            return graph_key
        if not self._synchronize_dp_graph_presence(graph_key, input_ids):
            return graph_key

        self._graphs.pop(graph_key, None)

        self._prepare_graph_entry(
            input_ids,
            positions,
            preparation,
            input_embedding,
            mtp_topk_indices,
            graph_key=graph_key,
            eplb=eplb,
            input_batch=input_batch,
        )
        return graph_key

    def _synchronize_dp_graph_key(
        self,
        local_key: _GraphKey,
        input_ids: torch.Tensor,
    ) -> _GraphKey:
        """Keep graphs captured with different peer variants in separate entries.

        Empty DP ranks omit MTP embeddings and top-k inputs. A local variant
        can therefore participate in several distinct collective captures.
        Local cache presence alone cannot establish that the peers are about
        to replay graphs captured together: both entries can exist but belong
        to different captures. Include every DP rank's variant in the key.
        """
        if self._fixed_dp_graph_layout or self.dp_size <= 1 or not dist.is_initialized():
            return local_key
        variant = self._dp_graph_variants.setdefault(local_key, len(self._dp_graph_variants) + 1)
        local_variant = torch.tensor([variant], dtype=torch.int32, device=input_ids.device)
        from xllm.python import distributed

        variants = distributed.all_gather(local_variant, dim=0, world_size=self.dp_size, group_name="dp")
        return (*local_key, tuple(variants.cpu().tolist()))

    def _synchronize_dp_graph_presence(
        self,
        graph_key: _GraphKey,
        input_ids: torch.Tensor,
    ) -> bool:
        """Make DP ranks capture their local graph variants together.

        A rank can enter a request with a warmup graph left over from startup,
        while another rank saw an empty shard and has to capture lazily. Letting
        the former replay while the latter captures makes HCCL graph collectives
        diverge. Synchronize the cache-presence bit before deciding whether to
        reuse the entry; if any rank is missing, all ranks recapture it. Local
        signatures can differ for empty ranks (embedding/top-k are absent),
        so a cached local key must still participate on every call.
        """
        if self._fixed_dp_graph_layout or self.dp_size <= 1 or not dist.is_initialized():
            return graph_key not in self._graphs
        presence = torch.tensor(
            [int(graph_key in self._graphs)],
            dtype=torch.int32,
            device=input_ids.device,
        )
        from xllm.python import distributed

        distributed.all_reduce_(presence, group_name="dp")
        return int(presence.item()) != self.dp_size

    def _synchronize_dp_graph_execute(self, input_ids: torch.Tensor) -> None:
        # Fixed layouts select the same capture shape from scheduler-provided
        # DP metadata and skip the warmup variant/presence collectives.
        if self._fixed_dp_graph_layout or self.dp_size <= 1 or not dist.is_initialized():
            return
        from xllm.python import distributed

        ready = torch.ones(1, dtype=torch.int32, device=input_ids.device)
        distributed.all_reduce_(ready, group_name="dp")

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        graph_key: _GraphKey | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        eplb: EplbRuntimeState | None = None,
        preparation: DecodeAclGraphPreparation | None = None,
        input_batch: InputBatch | None = None,
    ) -> ModelExecutionOutput:
        if (preparation is None or graph_key is None) and positions.shape != input_ids.shape:
            raise ValueError("Decode ACL graph positions must match input_ids")
        if preparation is None:
            preparation = self.prepare_execution(input_ids, metadata, input_embedding, mtp_topk_indices)
            if preparation is None:
                raise ValueError("Decode step is not eligible for ACL graph execution")
        batch_size = input_ids.shape[0]
        if graph_key is not None:
            self._synchronize_dp_graph_execute(input_ids)
        claimable = (
            preparation.decode_metadata is not None
            and preparation.query_width == 1
            and input_embedding is None
            and mtp_topk_indices is None
            and eplb is None
        )
        slot_index, prepared_entry = self._claim_slot(metadata, claimable)
        if prepared_entry is not None:
            entry = prepared_entry
            # The worker writes the sampled tokens only after its prepare call returns.
            entry.static_input_ids[:batch_size].copy_(input_ids)
            # A discarded fill never releases its tasks, so the update after that replay still applies.
            self._release_graph_tasks(torch.npu.current_stream(), entry.graph_tasks)
        else:
            entry = self._prepare_graph_entry(
                input_ids,
                positions,
                preparation,
                input_embedding,
                mtp_topk_indices,
                graph_key=graph_key,
                eplb=eplb,
                input_batch=input_batch,
                slot=slot_index,
            )

        current_stream = torch.npu.current_stream()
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
            page_capacity = preparation.page_capacity if preparation.decode_metadata is not None else 0
            logger.info(
                "Python ACL graph first replay: model=%s bucket=%d rows=%d mtp_topk=%s capacity_pages=%d capacity_tokens=%d",
                type(self.model).__name__,
                entry.batch_size,
                batch_size,
                mtp_topk_indices is not None,
                page_capacity,
                page_capacity * self._logical_page_size,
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
        if preparation is None or preparation.decode_metadata is None or preparation.query_width != 1:
            return
        graph_key = self._resolve_graph_key(input_ids, preparation, None, None)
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
            self._fill_entry(
                entry,
                input_ids,
                positions,
                preparation.metadata,
                None,
                decode_metadata=preparation.decode_metadata,
            )
            self.attention_backend.prepare_graph_step(entry.static_metadata, entry.execution_state)
            self._update_graph_tasks(current_stream, entry.graph_tasks, ahead=True)
            ready = torch.npu.Event()
            ready.record()
            slot.prepared = _PreparedStep(metadata.batch_id, entry, ready)
        finally:
            slot.lock.release()

    def _claim_slot(self, metadata: AttentionMetadata, claimable: bool) -> tuple[int, AclGraphEntry | None]:
        """Take the next slot, and its entry when the prepare thread already filled it for this batch."""
        with self._slot_lock:
            self._active_slot = index = (self._active_slot + 1) % len(self._slots)
            slot = self._slots[index]
            with slot.lock:
                prepared, slot.prepared = slot.prepared, None
        if prepared is None:
            return index, None
        # A discarded fill still writes this slot, so its writes must land first either way.
        torch.npu.current_stream().wait_event(prepared.ready)
        if claimable and prepared.batch_id == metadata.batch_id:
            return index, prepared.entry
        # The next task update waits for this event, so it cannot land before the discarded rebind.
        self._record_replay_done(torch.npu.current_stream())
        return index, None

    def _prepare_graph_entry(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        graph_key: _GraphKey | None = None,
        eplb: EplbRuntimeState | None = None,
        allow_capacity_capture: bool = False,
        input_batch: InputBatch | None = None,
        slot: int = 0,
    ) -> AclGraphEntry:
        metadata = preparation.metadata
        decode_metadata = preparation.decode_metadata
        uses_request_page_layout = decode_metadata is None
        capacity_graph = not uses_request_page_layout and self._kv_capacity_graphs
        if graph_key is None:
            if uses_request_page_layout:
                graph_key = self._synchronize_dp_graph_key(self._request_graph_key(input_ids, preparation), input_ids)
            else:
                graph_key = self._resolve_graph_key(
                    input_ids,
                    preparation,
                    input_embedding,
                    mtp_topk_indices,
                )
        elif graph_key[0] != preparation.padded_batch_size or graph_key[1] != preparation.padded_num_requests:
            raise ValueError("Decode ACL graph token and request counts differ from its metadata")
        elif capacity_graph and graph_key[-1] != preparation.page_capacity:
            raise ValueError("KV capacity graph key differs from its metadata")
        request_page_capacity = cast("int", graph_key[2]) if uses_request_page_layout else 0
        # Request-row entries allocate private inputs, so they belong to no particular slot.
        graphs = self._graphs if uses_request_page_layout else self._slots[slot].graphs
        entry = graphs.get(graph_key)
        first_capture = entry is None
        if first_capture and capacity_graph and not allow_capacity_capture:
            raise RuntimeError("KV capacity graph was not captured during startup warmup")

        stream = self._stream
        current_stream = torch.npu.current_stream()
        if request_page_capacity and self._replay_done_event is not None:
            current_stream.wait_event(self._replay_done_event)
        if self._update_done_caller_stream is not None:
            # Task updates still read static metadata after replay.
            # The previous caller is already ordered after the replay stream.
            if not request_page_capacity and not _same_npu_stream(current_stream, self._update_done_caller_stream):
                current_stream.wait_stream(stream)
            current_stream.wait_event(self._update_done_event)

        if self._taskless_replay_stream is not None and not _same_npu_stream(
            current_stream, self._taskless_replay_stream
        ):
            current_stream.wait_stream(self._taskless_replay_stream)

        # New entries also initialize views of the shared input buffers.
        if entry is None:
            if uses_request_page_layout and request_page_capacity != preparation.page_capacity:
                preparation = replace(preparation, page_capacity=request_page_capacity)
            entry = self._allocate_entry(
                input_ids,
                preparation,
                mtp_topk_indices,
                slot=slot,
            )
            if self._uses_grouped_verify:
                entry.static_metadata.dsa_graph_token_capacity = self.max_model_len
            elif decode_metadata is not None:
                entry.static_metadata.dsa_graph_token_capacity = decode_metadata.token_capacity_bucket * int(
                    getattr(self.attention_backend, "graph_token_capacity_granularity", 0) or 0
                )

        self._prepare_graph_eplb_state(entry, eplb, metadata)
        self._fill_entry(
            entry,
            input_ids,
            positions,
            metadata,
            input_embedding,
            mtp_topk_indices,
            decode_metadata=decode_metadata,
        )

        capture_linear_state = first_capture and not uses_request_page_layout and self._has_linear_cache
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
                self._fill_entry(
                    entry,
                    input_ids,
                    positions,
                    metadata,
                    input_embedding,
                    mtp_topk_indices,
                    decode_metadata=decode_metadata,
                )
                self._bind_graph_input_batch(entry, input_batch)
                self._prepare_attention(entry, replay=True)
            graphs[graph_key] = entry
        return entry

    def _allocate_entry(
        self,
        input_ids: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        mtp_topk_indices: torch.Tensor | None = None,
        slot: int = 0,
    ) -> AclGraphEntry:
        metadata = preparation.metadata
        padded_batch_size = preparation.padded_batch_size
        padded_num_kv_sequences = preparation.padded_num_requests
        query_width = preparation.query_width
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
            kv_bound = table_capacity * self._logical_page_size
            shared_full_padding = None
        else:
            kv_bound = query_width
            shared_layout = self._shared_kv_layout()
            shared_full_padding = (
                int(shared_layout.full_read_padding_row)
                if shared_layout is not None and getattr(shared_layout, "bank_bytes", False)
                else None
            )

        static_block_table = None
        if self._private_swa_window or not isinstance(metadata, _DsaGraphMetadataView):
            static_block_table = allocate(
                "block_table",
                (padded_num_kv_sequences, table_capacity),
                dtype=torch.int32,
                capacity=self.max_batch * max_blocks_per_sequence,
            )

        entry = AclGraphEntry()
        entry.slot = slot
        entry.batch_size = padded_batch_size
        entry.static_output = None
        entry.graph_tasks = []
        entry.execution_state = AclGraphExecutionState(
            {},
            serial_workspace_pool=self._slots[slot].workspace_pool if storage is not None else None,
            serial_buffers=storage,
        )
        entry.static_input_ids = allocate("input_ids", (padded_batch_size,), dtype=input_ids.dtype)
        entry.static_positions = allocate("positions", (padded_batch_size,), dtype=torch.int32)
        entry.static_input_embedding = None
        entry.static_mtp_topk_indices = None
        if mtp_topk_indices is not None:
            entry.static_mtp_topk_indices = buffers.get(
                ("input", "mtp_topk_indices"),
                (padded_batch_size, *mtp_topk_indices.shape[1:]),
                dtype=mtp_topk_indices.dtype,
                device=mtp_topk_indices.device,
            ).zero_()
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
            fia_workspace_kv_length=(
                page_capacity * self._logical_page_size
                if page_capacity and not uses_request_page_layout and not self._device_kv_lengths
                else None
            ),
            fixed_graph_kv_bound=not uses_request_page_layout and self._fixed_graph_kv_bound,
            slot_mapping=allocate(
                "slot_mapping",
                (padded_batch_size,),
                dtype=torch.int32,
            ),
            q_cu_seq_lens=torch.arange(0, padded_batch_size + 1, query_width, dtype=torch.int32, device=device),
            q_cu_seq_lens_host_values=metadata.q_cu_seq_lens_host_values,
            graph_q_cu_seq_lens_host_values=range(0, padded_batch_size + 1, query_width),
            linear_state_indices=(
                allocate(
                    "linear_state_indices",
                    (padded_num_kv_sequences,),
                    dtype=torch.int32,
                )
                if not uses_request_page_layout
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
            dp_is_decode=(1,) * self.dp_size if self.dp_size > 1 else (),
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
            entry.static_metadata.prepared_attention_state = self.attention_backend.prepare_metadata(
                cast("AttentionMetadata", entry.static_metadata)
            )
            return entry
        if uses_request_page_layout:
            backend = cast("NpuPagedAttentionBackend", self.attention_backend)
            entry.static_metadata.prepared_attention_state = backend.prepare_metadata(
                cast("AttentionMetadata", entry.static_metadata), device_kv_lengths=True
            )
            return entry
        entry.static_metadata.multi_block_tables = self.attention_backend.create_graph_block_tables(
            padded_num_kv_sequences,
            self.max_model_len,
            max_blocks_per_sequence,
        )
        if entry.static_metadata.multi_block_tables:
            entry.static_metadata.dsa_positions = torch.empty(padded_batch_size, dtype=torch.int64, device=device)
            entry.static_metadata.new_cache_slots_host_values = []
            entry.static_metadata.dsa_graph_block_table_cols = max_blocks_per_sequence
            entry.static_metadata.dsa_graph_mode = True
            if self._uses_grouped_verify:
                entry.static_metadata.dsa_graph_token_capacity = self.max_model_len
                entry.static_metadata.prepared_attention_state = self.attention_backend.prepare_metadata(
                    cast("AttentionMetadata", entry.static_metadata)
                )
        return entry

    def _fill_entry(
        self,
        entry: AclGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None,
        mtp_topk_indices: torch.Tensor | None = None,
        *,
        decode_metadata: DecodeAclGraphMetadata | None,
    ) -> None:
        batch_size = input_ids.shape[0]
        padded_batch_size = entry.batch_size
        static_metadata = entry.static_metadata
        lengths = cast("torch.Tensor", static_metadata.kv_seq_lens)
        static_metadata.q_cu_seq_lens_host_values = metadata.q_cu_seq_lens_host_values
        offsets = static_metadata.graph_q_cu_seq_lens_host_values
        query_width = offsets[1] - offsets[0]
        if static_metadata.mega_moe_token_mask is not None:
            if self.dp_size == 1:
                counts = (0 if len(metadata.q_cu_seq_lens_host_values) == 1 else batch_size,)
            else:
                counts = getattr(metadata, "raw_dp_execution_token_counts", None) or metadata.dp_execution_token_counts
            self._fill_mega_moe_token_mask(entry, counts)
        if self._uses_grouped_verify or self._private_swa_window:
            entry.static_input_ids[:batch_size].copy_(input_ids)
            entry.static_positions[:batch_size].copy_(positions)
            entry.static_input_ids[batch_size:].zero_()
            entry.static_positions[batch_size:].zero_()
            if self._private_swa_window:
                # Private SWA reads only committed history. The grouped table
                # already covers it unless the caller supplies a compact ring.
                table = static_metadata.block_table
                source = metadata.block_table.to(device=table.device, non_blocking=True)
                rows, columns = source.shape
                history = max(metadata.kv_seq_lens_host_values) - query_width
                if history > columns * self._logical_page_size:
                    pages = min(table.size(1), (history + self._logical_page_size - 1) // self._logical_page_size)
                    source = source.repeat(1, (pages + columns - 1) // columns)
                copied = min(source.size(1), table.size(1))
                table[:rows, :copied].copy_(source[:, :copied])
                table[rows:].zero_()
                lengths[:rows].copy_(metadata.kv_seq_lens)
                lengths[rows:].zero_()
            else:
                assert decode_metadata is not None
                static_metadata.dsa_positions.copy_(entry.static_positions)
                self._fill_verify_tables(static_metadata, metadata, batch_size)
                ends = decode_metadata.kv_seq_lens
                width = batch_size // ends.numel()
                if width == 1:
                    lengths[:batch_size].copy_(ends, non_blocking=True)
                else:
                    offsets = torch.arange(1 - width, 1, dtype=ends.dtype, device=ends.device)
                    torch.add(ends[:, None], offsets, out=lengths[:batch_size].view(-1, width))
                lengths[batch_size:].zero_()
            if len(static_metadata.q_cu_seq_lens_host_values) == 1:
                lengths.zero_()
            return
        if decode_metadata is None:
            block_table = cast("torch.Tensor", metadata.block_table)
            static_table = cast("torch.Tensor", static_metadata.block_table)
            kv_lens = cast("torch.Tensor", metadata.kv_seq_lens)
            kv_host = cast("list[int]", metadata.kv_seq_lens_host_values)
            sequence_count = block_table.shape[0]
            page_size = self._logical_page_size
            pages = (max(kv_host) + page_size - 1) // page_size
            if pages > static_table.shape[1]:
                raise RuntimeError("Decode graph block_table exceeds the captured page-table capacity")

            entry.static_input_ids[:batch_size].copy_(input_ids)
            entry.static_positions[:batch_size].copy_(positions)
            entry.static_input_ids[batch_size:].zero_()
            entry.static_positions[batch_size:].zero_()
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
        dsa_tables = static_metadata.multi_block_tables
        source_tables = metadata.multi_block_tables if dsa_tables else ()
        for manager_id, target in enumerate(dsa_tables):
            source = source_tables[manager_id]
            if source is None:
                continue
            if source.ndim != 2 or source.shape[0] != num_requests:
                raise RuntimeError(f"ACL graph DSA manager {manager_id} needs one 2D block-table row per request")
            if source.shape[1] > target.shape[1]:
                raise RuntimeError(
                    f"ACL graph DSA manager {manager_id} requires {source.shape[1]} "
                    f"columns, capacity is {target.shape[1]}"
                )

        static_embedding = entry.static_input_embedding
        if (
            input_embedding is not None
            and static_embedding is not None
            and static_embedding.shape[1:] != input_embedding.shape[1:]
        ):
            raise ValueError("ACL graph input_embedding shape changed for a graph bucket")
        static_topk = entry.static_mtp_topk_indices
        if mtp_topk_indices is not None:
            if static_topk is None:
                raise RuntimeError("MTP graph entry was captured without top-k input")
            if mtp_topk_indices.shape[1:] != static_topk.shape[1:]:
                raise ValueError(
                    "MTP top-k input shape changed for an ACL graph bucket: "
                    f"got {tuple(mtp_topk_indices.shape[1:])}, expected {tuple(static_topk.shape[1:])}"
                )

        num_requests_in_input = len(metadata.q_cu_seq_lens_host_values) - 1
        full_table = static_metadata.shared_full_block_table
        full_slots = cast("torch.Tensor", static_metadata.shared_full_slot_mapping)
        source_table = source_slots = None
        if full_table is not None:
            source_table = getattr(metadata, "shared_full_block_table", None)
            source_slots = getattr(metadata, "shared_full_slot_mapping", None)
            if not (source_table is None and source_slots is None and num_requests_in_input == 0):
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

        host_slots = getattr(metadata, "new_cache_slots_host_values", None)
        dsa_positions = static_metadata.dsa_positions
        dsa_host_slots: list[int] | None = None
        if dsa_positions is not None:
            if host_slots is None or (not host_slots and num_requests_in_input == 0):
                dsa_host_slots = []
            elif len(host_slots) >= batch_size:
                dsa_host_slots = [int(slot) for slot in host_slots[:batch_size]] + [0] * (
                    padded_batch_size - batch_size
                )
            elif isinstance(metadata, _DsaGraphMetadataView):
                dsa_host_slots = []
            else:
                raise RuntimeError("decode ACL graph requires one host cache slot per token")

        slot_mapping = getattr(metadata, "slot_mapping", None)
        if slot_mapping is not None and slot_mapping.shape == (batch_size,):
            slot_mapping = slot_mapping.to(device=input_ids.device, dtype=torch.int32).contiguous()
        elif host_slots is not None and len(host_slots) == batch_size:
            slot_mapping = torch.tensor(host_slots, dtype=torch.int32, device=input_ids.device)
        else:
            slot_mapping = torch.zeros(batch_size, dtype=torch.int32, device=input_ids.device)

        if self._has_linear_cache or not self.attention_backend.is_mla:
            state_indices = getattr(metadata, "linear_state_indices", None)
            state_buffer = cast("torch.Tensor", static_metadata.linear_state_indices)
            accepted_buffer = static_metadata.num_accepted_tokens
            if accepted_buffer is not None:
                if state_indices is None:
                    raise ValueError("checkpoint decode requires state indices")
                accepted = getattr(metadata, "num_accepted_tokens", None)
                accepted_host = tuple(getattr(metadata, "num_accepted_tokens_host_values", ()))
                if accepted is not None and accepted.shape != (num_requests,):
                    raise ValueError("linear verify accepted counts must be sequence-scoped")
                if accepted_host and len(accepted_host) != num_requests:
                    raise ValueError("checkpoint accepted counts must be sequence-scoped")
                if accepted is None and accepted_host:
                    accepted = torch.tensor(accepted_host, dtype=torch.int32, device=accepted_buffer.device)
                elif (
                    accepted is not None
                    and not accepted_host
                    and (
                        accepted.dtype != torch.int32
                        or accepted.device != state_indices.device
                        or not accepted.is_contiguous()
                    )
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

        if dsa_host_slots is not None:
            static_metadata.new_cache_slots_host_values = dsa_host_slots
        for manager_id, target in enumerate(dsa_tables):
            source = source_tables[manager_id]
            if source is None or len(static_metadata.q_cu_seq_lens_host_values) == 1:
                target.zero_()
                continue
            target[:num_requests, : source.shape[1]].copy_(source)
            target[:num_requests, source.shape[1] :].fill_(-1)
            target[num_requests:].zero_()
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
            dsa_positions[:batch_size].copy_(positions)
            if padded_batch_size > batch_size:
                dsa_positions[batch_size:].zero_()
        kernels.update_decode_graph_metadata(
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

        if input_embedding is not None:
            if entry.static_input_embedding is None:
                buffers = self._slots[entry.slot].buffers
                entry.static_input_embedding = buffers.get(
                    ("input", "input_embedding"),
                    (entry.batch_size, input_embedding.shape[-1]),
                    dtype=input_embedding.dtype,
                    device=input_embedding.device,
                ).zero_()
            entry.static_input_embedding[:batch_size].copy_(input_embedding)
            if entry.batch_size > batch_size:
                entry.static_input_embedding[batch_size:].zero_()
        elif entry.static_input_embedding is not None:
            entry.static_input_embedding.zero_()

        if mtp_topk_indices is not None:
            static_topk = cast("torch.Tensor", static_topk)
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

        if self._device_kv_lengths:
            static_metadata.prepared_attention_state = self.attention_backend.prepare_metadata(
                static_metadata, device_kv_lengths=True
            )

    def _fill_verify_tables(
        self, static_metadata: StaticGraphAttentionMetadata, metadata: AttentionMetadata, batch_size: int
    ) -> None:
        tables = static_metadata.multi_block_tables
        sources = metadata.multi_block_tables
        if len(static_metadata.q_cu_seq_lens_host_values) == 1:
            for table in tables:
                table.zero_()
            return
        groups = self.attention_backend.group_infos
        for target, source, group in zip(tables, sources, groups, strict=True):
            source = source.to(device=target.device, non_blocking=True)
            rows, columns = source.shape
            if not rows or batch_size % rows or not columns:
                raise ValueError("CSA2 verification requires aligned, non-empty manager tables")
            if rows != batch_size:
                source = source.repeat_interleave(batch_size // rows, dim=0)
            if group.cache_type == DSA_CACHE_SLIDING_WINDOW:
                # A missing history partition cannot determine the span of either SWA ring.
                pages = target.size(1)
                if pages > columns:
                    ring = torch.arange(pages, device=target.device).remainder_(columns)
                    source = source.index_select(1, ring)
                else:
                    source = source[:, :pages]
            elif columns > target.size(1):
                raise ValueError("CSA2 verification exceeds the captured page-table capacity")
            target[:batch_size, : source.size(1)].copy_(source)
            target[:batch_size, source.size(1) :].fill_(-1)
            target[batch_size:].zero_()

    def _prepare_request_execution(
        self, offsets: Sequence[int], metadata: AttentionMetadata
    ) -> DecodeAclGraphPreparation | None:
        token_count = offsets[-1]
        if not 0 < token_count <= self.max_batch or (
            not self._private_swa_window and metadata.slot_mapping.shape != (token_count,)
        ):
            return None
        block_table = metadata.block_table
        kv_seq_lens = metadata.kv_seq_lens
        if block_table is None or kv_seq_lens is None or block_table.ndim != 2 or not block_table.numel():
            return None
        sequence_count = block_table.shape[0]
        if len(offsets) != sequence_count + 1:
            return None
        query_width = offsets[1] - offsets[0]
        if kv_seq_lens.dtype != torch.int32 or kv_seq_lens.shape != (sequence_count,):
            return None
        host_kv_lens = getattr(metadata, "kv_seq_lens_host_values", None)
        if host_kv_lens is None or len(host_kv_lens) != sequence_count:
            return None
        max_kv_len = max(host_kv_lens)
        if (not self._private_swa_window and max_kv_len > block_table.shape[1] * self._logical_page_size) or any(
            int(length) <= 0 for length in host_kv_lens
        ):
            return None
        padded_sequences = sequence_count
        if self.dp_size > 1:
            counts = getattr(metadata, "dp_execution_token_counts", ())
            phases = getattr(metadata, "dp_is_decode", ())
            if len(counts) != self.dp_size or len(phases) != self.dp_size:
                raise ValueError("Request-row decode DP graphs require execution counts and phases for every DP rank")
            if any(count <= 0 or count % query_width for count in counts):
                raise ValueError("Request-row decode DP execution counts must contain complete query blocks")
            if counts[self.dp_rank] != token_count:
                raise ValueError("Request-row decode DP local execution count does not match the query rows")
            if not all(phases):
                return None
            group_tokens = max(counts)
            if group_tokens > self.max_batch:
                return None
            padded_sequences = min(_decode_bucket(group_tokens // query_width), self.max_batch // query_width)
        if self._max_capture_tokens is not None and padded_sequences * query_width > self._max_capture_tokens:
            return None
        page_table_capacity = self._windowed_page_capacity()
        if page_table_capacity is None:
            page_table_capacity = self._request_decode_page_capacity(query_width, max_kv_len)
        return DecodeAclGraphPreparation(
            metadata=metadata,
            padded_batch_size=padded_sequences * query_width,
            page_capacity=page_table_capacity,
            padded_num_requests=padded_sequences,
        )

    def _windowed_page_capacity(self) -> int | None:
        backend = self.attention_backend
        if self._private_swa_window or (
            isinstance(backend, NpuPagedAttentionBackend) and not backend.is_mla and backend.sliding_window > 0
        ):
            page_size = self._logical_page_size
            return max(1, (self.max_model_len + page_size - 1) // page_size)
        return None

    def _request_decode_page_capacity(self, query_width: int, kv_length: int) -> int:
        page_size = self._logical_page_size
        warmup_length = min(self.max_model_len, page_size * REQUEST_DECODE_WARMUP_CONTEXT_PAGES)
        required_pages = (max(kv_length, warmup_length + query_width) + page_size - 1) // page_size
        return 1 << (required_pages - 1).bit_length()

    def _warmup_request_layout(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        *,
        eplb: EplbRuntimeState | None = None,
        is_graph_warmup: bool = False,
        input_batch: InputBatch | None = None,
    ) -> _GraphKey:
        local_key = self._request_graph_key(input_ids, preparation)
        local_pages = preparation.page_capacity
        tiers: list[int] = []
        if is_graph_warmup and self._windowed_page_capacity() is None:
            query_width = preparation.query_width
            max_pages = self._request_decode_page_capacity(query_width, self.max_model_len)
            pages = self._request_decode_page_capacity(query_width, 0)
            while pages <= max_pages:
                tiers.append(pages)
                pages *= 2
        # DP ranks warm up the same model-wide tiers before the local capacity.
        for pages in (*reversed(tiers), local_pages):
            capacity_key = (*local_key[:2], pages, *local_key[3:])
            graph_key = self._synchronize_dp_graph_key(capacity_key, input_ids)
            if self._synchronize_dp_graph_presence(graph_key, input_ids):
                self._graphs.pop(graph_key, None)
                self._prepare_graph_entry(
                    input_ids,
                    positions,
                    preparation,
                    graph_key=graph_key,
                    eplb=eplb,
                    input_batch=input_batch,
                )
        return graph_key

    @staticmethod
    def _request_graph_key(input_ids: torch.Tensor, preparation: DecodeAclGraphPreparation) -> _GraphKey:
        return (
            preparation.padded_batch_size,
            preparation.padded_num_requests,
            preparation.page_capacity,
            input_ids.dtype,
            input_ids.device,
            getattr(preparation.metadata, "is_causal", True),
            "request",
        )
