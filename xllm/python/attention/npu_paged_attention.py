# Copyright 2025-2026 The xLLM Authors.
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

"""NPU attention backend using Fused-Infer-Attention (FIA).

Registers as the PrivateUse1 (NPU) backend for the Python model executor.
Prefill uses FIA TND with causal mask; decode uses FIA TND with block_table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.fia import FusedAttention, flat_pages, get_fused_attention, has_decode_task_rebind
from xllm_kernel.ops.kv_cache import has_shared_full_indices_out, reshape_paged_cache, shared_full_indices_out

from xllm.python import distributed, kernels
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    CacheRowTable,
    LayerCache,
    MlaIndexContext,
    MlaPreprocessContext,
    SharedKVCacheLayout,
    detect_shared_kv_cache_layout,
    execution_q_cu_seq_lens,
    has_rope_dim,
    max_query_len,
    resolve_linear_state_io_indices,
    uniform_q_len,
)
from xllm.python.attention.mla_index_context import is_compact_kpool_tail
from xllm.python.kernels_npu.attention import FiaVisibility
from xllm.python.model_executor.cp_utils import cp_gather_kv
from xllm.python.model_executor.forward_context import (
    FIARebindInputs,
    borrow_acl_graph_tensor,
    copy_into_execution_buffer,
    get_execution_buffer,
    get_execution_workspace,
    get_forward_context,
    get_forward_context_or_none,
    shares_execution_workspace,
)

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention
    from xllm.python.model_executor.cp_utils import CpContext
    from xllm.python.model_executor.forward_context import AclGraphExecutionState

from xllm.python.attention.kda_linear_attention import (
    KdaLinearAttentionMixin,
)

# Scalar row gathers avoid launch overhead for small maps. Larger maps retain
# the parallel Torch indexing path. Count both outputs across all Full layers,
# including the captured table's padded capacity rather than its live width.
_SHARED_FULL_MAPPING_MAX_FUSED_ELEMENTS = 32 * 1024


@dataclass(frozen=True, slots=True)
class _PreparedMlaAttention:
    # Keep final input views and private Host values for one eager Slot.
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    q_cu_seq_lens: torch.Tensor
    kv_seq_lens: torch.Tensor
    q_offsets_host: list[int]
    kv_lengths: list[int]
    is_prefill: bool
    is_chunked_prefill: bool


def _cache_slots(metadata: AttentionMetadata | _PreparedMlaAttention) -> torch.Tensor:
    if isinstance(metadata, _PreparedMlaAttention) or not metadata.has_kv_shard:
        return metadata.slot_mapping
    slots = metadata.local_slot_mapping
    if slots is None:
        raise RuntimeError("Sharded cache writes require a local slot mapping")
    return slots


@dataclass(frozen=True, slots=True)
class _SfaPageLayout:
    source_page_ids: torch.Tensor
    target_page_ids: torch.Tensor
    block_table: torch.Tensor
    page_count: int


@dataclass(slots=True)
class _KvShardPlan:
    cp_size: int
    owners: torch.Tensor
    local_blocks: torch.Tensor
    block_table: torch.Tensor
    layout: _SfaPageLayout


def _mla_graph_max_seqlen_k(
    block_table: torch.Tensor,
    page_size: int,
) -> int:
    """Return a replay-stable KV length bound for MLA graph metadata."""
    max_seqlen_k = int(block_table.shape[1]) * int(page_size)
    if max_seqlen_k <= 0:
        raise RuntimeError("MLA graph block-table capacity must be positive")
    return max_seqlen_k


def _is_compact_kpool_cache_compatible(cache: LayerCache) -> bool:
    """Validate cache-only Triton invariants once when caches are bound."""
    index_cache = cache.index
    tail_cache = cache.kpool_tail
    if index_cache is None or not is_compact_kpool_tail(tail_cache):
        return False
    return (
        index_cache.ndim == 4
        and index_cache.shape[0] > 0
        and index_cache.shape[1] > 0
        and index_cache.shape[2] == 1
        and index_cache.dtype == torch.bfloat16
        and index_cache.is_contiguous()
        and tail_cache.shape[0] > 1
        and tail_cache.shape[1] == 2
        and tail_cache.shape[3] == index_cache.shape[3]
        and tail_cache.device == index_cache.device
        and tail_cache.is_contiguous()
        and index_cache.device.type in ("npu", "privateuseone")
    )


def _build_stable_sfa_page_layout(
    materialized_block_table: torch.Tensor,
) -> _SfaPageLayout:
    """Build a deterministic, legacy-compatible SFA-only page layout."""
    if materialized_block_table.ndim != 2:
        raise RuntimeError("materialized SFA block table must be two-dimensional")

    valid_pages = materialized_block_table >= 0
    stable_block_table = torch.arange(
        materialized_block_table.numel(),
        dtype=torch.int32,
        device=materialized_block_table.device,
    ).view_as(materialized_block_table)
    # The existing KV1 allocator presents the first two pages in [1, 0] order
    # after dense renumbering. Sparse SFA is numerically sensitive to this page
    # order, so preserve it per sequence while deriving every page id and table
    # width from the live materialized metadata.
    if materialized_block_table.shape[1] > 1:
        swap_rows = valid_pages[:, 1]
        first_pages = stable_block_table[:, 0].clone()
        second_pages = stable_block_table[:, 1].clone()
        stable_block_table[:, 0] = torch.where(
            swap_rows,
            second_pages,
            first_pages,
        )
        stable_block_table[:, 1] = torch.where(
            swap_rows,
            first_pages,
            second_pages,
        )
    stable_block_table = torch.where(
        valid_pages,
        stable_block_table,
        torch.full_like(stable_block_table, -1),
    ).contiguous()
    source_page_ids = materialized_block_table.masked_select(valid_pages).to(torch.int64)
    target_page_ids = stable_block_table.masked_select(valid_pages).to(torch.int64)
    return _SfaPageLayout(
        source_page_ids=source_page_ids,
        target_page_ids=target_page_ids,
        block_table=stable_block_table,
        page_count=materialized_block_table.numel(),
    )


@dataclass(frozen=True, slots=True)
class _PreparedPagedAttention:
    block_table: torch.Tensor | None
    kv_seq_lens: list[int]
    device_kv_lengths: torch.Tensor | None = None
    kv_capacity: int = 0
    shared_full_block_table: torch.Tensor | None = None
    shared_full_slot_mapping: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PagedAttentionGraphState:
    """One entry's paged attention buffers and captured Host parameter lists."""

    # None lets CANN size its own scratch, which is far smaller than the
    # shape-independent maximum the recurrent verifier must reserve.
    workspace: torch.Tensor | None
    # Serial entries allocate outputs inside capture for graph-pool reuse.
    output: torch.Tensor | None
    lse: torch.Tensor
    block_table: torch.Tensor
    query: list[int]
    kv: list[int]


def write_mla_paged_cache(
    slot_mapping: torch.Tensor,
    k_latent_3d: torch.Tensor,
    k_pe_3d: torch.Tensor | None,
    nope_cache: torch.Tensor,
    rope_cache: torch.Tensor | None,
) -> None:
    """Scatter MLA KV into paged caches.

    NoPE has a single latent stream. Pass the same source and cache for both
    operands of ``reshape_paged_cache`` when there is no RoPE dimension.
    """
    if has_rope_dim(k_pe_3d):
        if not has_rope_dim(rope_cache):
            raise RuntimeError("MLA rope cache is missing for a non-empty k_pe")
    elif has_rope_dim(rope_cache):
        raise RuntimeError("MLA key rope tensor is missing for a non-empty rope cache")
    else:
        k_pe_3d = k_latent_3d
        rope_cache = nope_cache
    reshape_paged_cache(
        slot_mapping,
        k_latent_3d,
        k_pe_3d,
        nope_cache,
        rope_cache,
    )


class NpuPagedAttentionBackend(KdaLinearAttentionMixin, AttentionBackend):
    """NPU attention backend dispatching to npu_fused_infer_attention_score."""

    def __init__(
        self,
        layer: Attention,
        device: torch.device,
        dtype: torch.dtype,
        *,
        is_mla: bool = False,
    ) -> None:
        self.num_heads = layer.num_heads
        self.num_kv_heads = layer.num_kv_heads
        self.head_dim = layer.head_dim
        self.scale = layer.scale
        self.sliding_window = layer.sliding_window
        self.causal = layer.causal
        self.dtype = dtype
        self.device = device
        self._fused_attention = get_fused_attention()
        self._fia_with_rope = self._fused_attention.with_separate_rope
        self._paged_fia = self._fia_with_rope or self._fused_attention
        # Refreshing by address rebinding drives the operator the split-RoPE
        # binding uses, so the other binding keeps preparing every layer.
        self._rebinds_graph_tasks = self._paged_fia is self._fia_with_rope and has_decode_task_rebind()
        self._is_mla = is_mla
        self._prepare_indexed_gqa = getattr(layer, "prepare_indexed_gqa", None)
        self._uses_sparse_mla = False
        self._kda_checkpoint_stride: int | None = None
        self._kda_query_start_locs: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._kda_checkpoint_offsets: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._shared_kv_layout: SharedKVCacheLayout | None = None
        self._shared_full_block_tables: dict[int, torch.Tensor] = {}
        self._shared_full_slot_mappings: dict[int, torch.Tensor] = {}
        self._shared_full_slot_mapping_source: torch.Tensor | None = None
        self._direct_full_slot_mapping: torch.Tensor | None = None
        self._shared_full_row_table: CacheRowTable | None = None
        self._shared_full_layer_ids: tuple[int, ...] = ()
        self._active_full_layer: int | None = None

        self._kv_caches: list[LayerCache] = []
        self._kpool_cache_triton_compatible: tuple[bool, ...] = ()
        self._page_size: int | None = None
        self._metadata: AttentionMetadata | _PreparedMlaAttention | None = None
        self._paged_graph_state: PagedAttentionGraphState | None = None
        self._paged_prefill = False
        self._block_table_i32: torch.Tensor | None = None
        self._fia_visibility = FiaVisibility()
        self._windowed_block_tables: dict[int | None, tuple[torch.Tensor, torch.Tensor]] = {}
        self._device_attention: _PreparedPagedAttention | None = None
        self._q_cu_seq_lens: list[int] = []
        self._kv_seq_lens: list[int] = []
        self._mla_q_cu_seq_lens: torch.Tensor | None = None
        self._mla_kv_seq_lens: torch.Tensor | None = None
        # Dense (FIA v2) MLA state: host cumulative seq-lens consumed by
        # npu_fused_infer_attention_score_v2, plus graph-mode workspace/output
        # buffers. Only populated when the dense path runs (topk is None), so
        # sparse MLA never pays the D2H or allocates these.
        self._mla_q_cu_seq_lens_host: list[int] | None = None
        self._mla_kv_seq_lens_host: list[int] | None = None
        # CP MLA index contexts are requested once per decoder layer. Keep the
        # segment-row block-table view for the current forward so every layer
        # reuses the same contiguous tensor instead of launching another
        # index_select and allocation.
        # Linear-state IO indices are request-level metadata: resolve once per
        # step here so every per-layer KPool specialized() context reuses them.
        self._kpool_linear_state_io_indices: tuple[torch.Tensor | None, torch.Tensor | None] | None = None
        self._mla_cp_block_tables: dict[tuple[int, int], torch.Tensor] = {}
        self._mla_quant_indexer_metadata: dict[tuple[object, ...], torch.Tensor] = {}
        self._mla_max_seqlen_q = 0
        self._mla_max_seqlen_k = 0
        self._kv_shard: _KvShardPlan | None = None
        self._graph_index_history_max_kv: int | None = None

    @property
    def page_size(self) -> int:
        if self._page_size is None:
            raise RuntimeError("full-attention KV caches are not bound")
        return self._page_size

    @property
    def shared_kv_layout(self) -> SharedKVCacheLayout | None:
        """Physical geometry for a shared Full/Linear cache arena, if bound."""
        return self._shared_kv_layout

    def indexer_block_table(self) -> torch.Tensor:
        """Return the required paged index-cache table, expanded by DCP backends."""
        block_table = self._block_table_i32
        if block_table is None and self._metadata is not None:
            block_table = self._metadata.block_table
        if block_table is None:
            raise RuntimeError("indexer_block_table needs a paged block_table")
        return block_table

    @property
    def graph_index_history_max_kv(self) -> int | None:
        # Indexed GQA scores pages in place and never materializes kPool history.
        if self._prepare_indexed_gqa is not None:
            return None
        if self._graph_index_history_max_kv is None:
            self._graph_index_history_max_kv = int(os.environ.get("XLLM_GRAPH_INDEX_HISTORY_MAX_KV", "32768"))
        return self._graph_index_history_max_kv

    @property
    def is_mla(self) -> bool:
        return self._is_mla

    @property
    def requires_host_kv_lengths(self) -> bool:
        """Whether ACL Graph replay must update FIA's host KV-length list."""
        return self._is_mla and not self._uses_sparse_mla

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        full_attention_caches = [(cache.key, cache.value) for cache in kv_caches if cache.key is not None]
        if not full_attention_caches:
            raise RuntimeError("no full-attention KV cache is bound")

        page_sizes = {key.shape[1] for key, _ in full_attention_caches}
        if len(page_sizes) != 1:
            raise RuntimeError("full-attention layers use inconsistent page sizes")

        page_size = page_sizes.pop()
        if page_size <= 0:
            raise RuntimeError("full-attention KV page size must be positive")

        num_kv_blocks = {key.shape[0] for key, _ in full_attention_caches}
        if len(num_kv_blocks) != 1:
            raise RuntimeError("full-attention layers use inconsistent KV block counts")

        self._kv_caches = kv_caches
        self._shared_kv_layout = detect_shared_kv_cache_layout(kv_caches)
        self._shared_full_row_table = None
        self._shared_full_layer_ids = ()
        self._kpool_cache_triton_compatible = tuple(_is_compact_kpool_cache_compatible(cache) for cache in kv_caches)
        self._page_size = page_size
        if self._shared_kv_layout is not None:
            if self._shared_kv_layout.page_size_tokens != self._page_size:
                raise RuntimeError("shared KV layout page size does not match Full cache views")
            self._kda_checkpoint_stride = self._shared_kv_layout.checkpoint_stride
        else:
            checkpoint_strides: set[int] = set()
            for cache in kv_caches:
                if cache.conv is None or cache.ssm is None:
                    continue
                if cache.conv.shape[0] <= 0 or cache.ssm.shape[0] % cache.conv.shape[0] != 0:
                    raise RuntimeError("linear SSM cache does not align with state slots")
                checkpoint_strides.add(cache.ssm.shape[0] // cache.conv.shape[0])
            if len(checkpoint_strides) > 1:
                raise RuntimeError("linear-attention layers use inconsistent checkpoint capacities")
            self._kda_checkpoint_stride = checkpoint_strides.pop() if checkpoint_strides else None
        indexed = next((cache for cache in kv_caches if cache.index is not None), None)
        has_latent_only_cache = any(
            cache.key is not None and cache.value is None and cache.conv is None for cache in kv_caches
        )
        if self._prepare_indexed_gqa is not None:
            # Indexed GQA uses full K/V pools. Its index alone does not imply MLA.
            if self._is_mla or has_latent_only_cache:
                raise ValueError("indexed GQA requires separate K and V caches, not MLA")
            if indexed is None:
                raise ValueError("indexed GQA requires an index cache")
            self._prepare_indexed_gqa(indexed)
        elif has_latent_only_cache or indexed is not None:
            self._is_mla = True
        self._uses_sparse_mla = self._is_mla and indexed is not None

    def prepare_metadata(
        self,
        metadata: AttentionMetadata,
        *,
        device_kv_lengths: bool = False,
    ) -> _PreparedPagedAttention | _PreparedMlaAttention:
        """Borrow final metadata views; dummy warmup may allocate padding views."""
        if getattr(metadata, "has_kv_shard", False):
            raise ValueError("prepared paged metadata requires unsharded attention")
        block_table = metadata.block_table
        q_offsets = execution_q_cu_seq_lens(metadata)
        batch_size = len(q_offsets) - 1
        kv_lengths = getattr(metadata, "kv_seq_lens_host_values", None)
        kv_seq_lens = []
        if block_table is not None:
            if block_table.dtype != torch.int32 or not block_table.is_contiguous():
                raise ValueError("prepared block table must already be contiguous int32")
            if block_table.shape[0] != batch_size:
                raise ValueError("prepared block table must match the batch")
            if kv_lengths is None or len(kv_lengths) != batch_size:
                raise ValueError("prepared host KV lengths must match the batch")
            kv_seq_lens = list(kv_lengths)
        if self._is_mla:
            if block_table is None:
                raise ValueError("prepared MLA requires a block table for every forward type")
            query_tensor = metadata.q_cu_seq_lens
            kv_tensor = metadata.kv_seq_lens
            slot_mapping = metadata.slot_mapping
            if kv_tensor is None:
                raise ValueError("prepared MLA requires device KV lengths")
            for tensor in (query_tensor, kv_tensor, slot_mapping):
                if tensor.dtype != torch.int32 or not tensor.is_contiguous() or tensor.device != block_table.device:
                    raise ValueError("prepared MLA requires contiguous int32 final input views")
            if query_tensor.shape != (batch_size + 1,) or kv_tensor.shape != (batch_size,):
                raise ValueError("prepared MLA requires B+1 query offsets and B KV lengths for B sequences")
            if not batch_size or slot_mapping.shape != (q_offsets[-1],):
                raise ValueError("prepared MLA query ends must describe all input tokens")
            if not (metadata.is_prefill or metadata.is_chunked_prefill) and not uniform_q_len(q_offsets):
                raise ValueError("MLA block attention requires fixed-width queries")
            return _PreparedMlaAttention(
                block_table=block_table,
                slot_mapping=slot_mapping,
                q_cu_seq_lens=query_tensor,
                kv_seq_lens=kv_tensor,
                q_offsets_host=list(q_offsets),
                kv_lengths=kv_seq_lens,
                is_prefill=metadata.is_prefill,
                is_chunked_prefill=metadata.is_chunked_prefill,
            )
        lengths = None
        kv_capacity = 0
        if device_kv_lengths:
            lengths = metadata.kv_seq_lens
            if (
                block_table is None
                or lengths is None
                or lengths.shape != (batch_size,)
                or lengths.dtype != torch.int32
                or lengths.device != block_table.device
                or not lengths.is_contiguous()
            ):
                raise ValueError("prepared block attention requires device KV lengths and a block table")
            if not uniform_q_len(q_offsets):
                raise ValueError("block draft queries must have a fixed positive width")
            page_count = block_table.shape[1]
            if metadata.is_prefill or metadata.is_chunked_prefill:
                page_count = (max(kv_seq_lens) + self.page_size - 1) // self.page_size
            if not 0 < page_count <= block_table.shape[1]:
                raise ValueError("prepared block attention exceeds block-table capacity")
            kv_capacity = page_count * self.page_size
        shared_full_table, shared_full_slots = self._direct_full_addresses(metadata, block_table)
        return _PreparedPagedAttention(
            block_table,
            kv_seq_lens,
            device_kv_lengths=lengths,
            kv_capacity=kv_capacity,
            shared_full_block_table=shared_full_table,
            shared_full_slot_mapping=shared_full_slots,
        )

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        self._prepare(metadata, graph_mode=graph_mode)

    def prepare_graph_replay(self, metadata: AttentionMetadata) -> None:
        context = get_forward_context_or_none()
        prepared = getattr(metadata, "prepared_attention_state", None)
        graph_owns_full_tables = (
            isinstance(prepared, _PreparedPagedAttention)
            and prepared.device_kv_lengths is not None
            and context is not None
            and context.execution_state is not None
        )
        # Device-length graphs retain prepared metadata inside capture and
        # calculate physical tables there. Ordinary decode does not retain
        # prepared metadata, so replay must continue updating on the Host.
        self._prepare(metadata, graph_mode=True, update_shared_full_tables=not graph_owns_full_tables)

    @property
    def prepares_graph_step(self) -> bool:
        # Shared KV layouts rewrite tables per step, and MLA keeps its lengths on the backend.
        return not self._is_mla and self._shared_kv_layout is None

    def prepare_graph_step(self, metadata: AttentionMetadata, execution_state: AclGraphExecutionState) -> None:
        graph_batch_size = metadata.block_table.shape[0]
        # Task closures hold this list from capture; the query lengths of a decode entry never change.
        execution_state.paged_attention[graph_batch_size].kv[:] = metadata.kv_seq_lens_host_values[:graph_batch_size]

    def _prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool,
        update_shared_full_tables: bool = True,
    ) -> None:
        prepared = getattr(metadata, "prepared_attention_state", None)
        # Device KV lengths can change between forwards while the prepared
        # Slot binding stays the same. Masks are shared only within a forward.
        self._fia_visibility.reset()
        self._windowed_block_tables.clear()
        self._device_attention = None
        self._kda_validated_query_shape = None
        self._active_full_layer = None
        # Unbind the previous entry without clearing its cached layer views.
        self._shared_full_block_tables = {}
        self._shared_full_slot_mappings = {}
        self._shared_full_slot_mapping_source = None
        self._direct_full_slot_mapping = None
        q_offsets = execution_q_cu_seq_lens(metadata)
        if self._is_mla:
            self._mla_cp_block_tables.clear()
            self._mla_quant_indexer_metadata.clear()
            self._kpool_linear_state_io_indices = None
        else:
            self._paged_prefill = (
                metadata.is_prefill
                or metadata.is_chunked_prefill
                or not (self.causal and getattr(metadata, "is_causal", True))
                or (
                    ((not graph_mode and prepared is None) or (self.sliding_window > 0 and prepared is not None))
                    and max_query_len(q_offsets) > 1
                )
            )
            if (
                self.sliding_window > 0
                and self._paged_prefill
                and metadata.block_table is not None
                and (not getattr(metadata, "is_causal", True) or (q_offsets and q_offsets[-1] != len(q_offsets) - 1))
                and (
                    prepared is None
                    or (isinstance(prepared, _PreparedPagedAttention) and prepared.device_kv_lengths is None)
                )
            ):
                self._device_attention = cast(
                    "_PreparedPagedAttention", self.prepare_metadata(metadata, device_kv_lengths=True)
                )
        if isinstance(prepared, _PreparedMlaAttention):
            if not self._is_mla or (graph_mode and (prepared.is_prefill or prepared.is_chunked_prefill)):
                raise ValueError("prepared MLA graph state requires decode")
            self._metadata = prepared
            self._block_table_i32 = self._translate_full_block_table(prepared.block_table)
            self._mla_q_cu_seq_lens = prepared.q_cu_seq_lens
            self._mla_kv_seq_lens = prepared.kv_seq_lens
            self._set_mla_host_lengths(prepared.q_offsets_host, prepared.kv_lengths, graph_mode=graph_mode)
            self._mla_max_seqlen_q = (
                max_query_len(q_offsets) if prepared.is_prefill or prepared.is_chunked_prefill else q_offsets[1]
            )
            self._mla_max_seqlen_k = (
                _mla_graph_max_seqlen_k(prepared.block_table, self.logical_page_size)
                if graph_mode
                else max(prepared.kv_lengths)
            )
            self._kv_shard = None
            return
        q_offsets_host = list(q_offsets)
        if prepared is not None:
            if self._is_mla or not isinstance(prepared, _PreparedPagedAttention):
                raise ValueError("prepared paged state requires ordinary attention")
            if graph_mode and (metadata.is_prefill or metadata.is_chunked_prefill):
                raise ValueError("prepared graph attention requires decode")
            # Keep the static metadata available to execute().  The graph
            # task-update closures retain the backend, but this metadata only
            # owns tensors and the prepared state; it does not retain the
            # graph entry, so keeping it here does not create an ownership
            # cycle.
            self._metadata = metadata
            self._block_table_i32 = self._translate_full_block_table(self._prepared_full_block_table(prepared))
            if self._shared_kv_layout is not None and self._shared_kv_layout.bank_bytes:
                self._direct_full_slot_mapping = prepared.shared_full_slot_mapping
            if prepared.device_kv_lengths is not None:
                self._device_attention = prepared
                if not graph_mode:
                    self._block_table_i32 = self._block_table_i32[
                        :, : prepared.kv_capacity // self.page_size
                    ].contiguous()
            self._prepare_shared_full_tables(update=update_shared_full_tables)
            self._q_cu_seq_lens = q_offsets_host
            self._kv_seq_lens = prepared.kv_seq_lens
            context = get_forward_context_or_none() if graph_mode else None
            execution_state = None if context is None else context.execution_state
            if execution_state is not None and prepared.device_kv_lengths is not None:
                # Shared slabs retain one bounded FIA state per Full layer.
                # Only refresh the current row geometry's capture-time Host
                # lists, including the ordinary row-keyed state.
                row_count = len(prepared.kv_seq_lens)
                for state_key, bounded in execution_state.paged_attention.items():
                    state_rows = state_key[0] if isinstance(state_key, tuple) else state_key
                    if state_rows == row_count and bounded.kv is not prepared.kv_seq_lens:
                        bounded.kv[:] = prepared.kv_seq_lens
            if graph_mode and prepared.device_kv_lengths is None:
                self._prepare_paged_graph()
            else:
                # Device-length attention captures the BNSD operator directly.
                # It never consumes the TND .out buffers or task-update state;
                # retaining that unused workspace for every tier wastes HBM.
                self._paged_graph_state = None
            return None
        graph_prefill = graph_mode and (metadata.is_prefill or metadata.is_chunked_prefill)
        block_table = metadata.block_table
        direct_table, direct_slots = self._direct_full_addresses(metadata, block_table)
        if direct_table is not None:
            block_table = direct_table
        kv_seq_lens = metadata.kv_seq_lens
        kv_seq_lens_host_values: list[int] | None = getattr(metadata, "kv_seq_lens_host_values", None)
        paged_seq_kv = []
        q_cu_seq_lens = metadata.q_cu_seq_lens
        if self._is_mla:
            if kv_seq_lens is not None and q_cu_seq_lens.numel() != kv_seq_lens.numel() + 1:
                raise RuntimeError("query offsets must match the batch")
        elif block_table is not None:
            num_requests = block_table.shape[0]
            paged_seq_kv = (kv_seq_lens_host_values or [])[:num_requests]
            if len(paged_seq_kv) != num_requests or (not graph_prefill and len(q_offsets_host) != num_requests + 1):
                raise RuntimeError("host query ends and KV lengths must match the block table")
        self._metadata = metadata
        self._direct_full_slot_mapping = direct_slots
        self._q_cu_seq_lens = q_offsets_host if not self._is_mla else []
        self._kv_seq_lens = paged_seq_kv
        if block_table is not None:
            self._block_table_i32 = (
                block_table
                if direct_table is not None
                else self._translate_full_block_table(block_table.to(torch.int32))
            )
            if graph_prefill and not self._is_mla:
                self._block_table_i32 = copy_into_execution_buffer(
                    ("PREFILL_GRAPH_BLOCK_TABLE", tuple(self._block_table_i32.shape)), self._block_table_i32
                )
        else:
            self._block_table_i32 = None
        self._prepare_shared_full_tables(update=update_shared_full_tables)

        if graph_mode and self._block_table_i32 is not None and not self._is_mla:
            if graph_prefill:
                # Direct prefill FIA does not use decode's .out workspace.
                self._paged_graph_state = None
            else:
                # Live lengths can grow after the warmup capture. Size the
                # workspace for the graph's bound without changing task lengths.
                self._prepare_paged_graph(workspace_kv_length=getattr(metadata, "fia_workspace_kv_length", None))

        if self._is_mla and kv_seq_lens is not None:
            mla_device = kv_seq_lens.device
            kv_seq_lens = kv_seq_lens.to(torch.int32)
            q_cu_seq_lens = q_cu_seq_lens.to(device=mla_device, dtype=torch.int32)
            if graph_mode:
                batch = kv_seq_lens.numel()
                q_cu_seq_lens = copy_into_execution_buffer(("MLA_Q_OFFSETS", batch, mla_device), q_cu_seq_lens)
                kv_seq_lens = copy_into_execution_buffer(("MLA_KV_LENGTHS", batch, mla_device), kv_seq_lens)
            self._mla_q_cu_seq_lens = q_cu_seq_lens
            self._mla_kv_seq_lens = kv_seq_lens
            self._set_mla_host_lengths(q_offsets_host, kv_seq_lens_host_values, graph_mode=graph_mode)
            self._mla_max_seqlen_q = max(max_query_len(q_offsets), 1)
            if graph_mode and self._block_table_i32 is not None:
                # Scalar tiling metadata must remain valid across graph replay.
                self._mla_max_seqlen_k = _mla_graph_max_seqlen_k(
                    self._block_table_i32,
                    self.logical_page_size,
                )
            elif kv_seq_lens_host_values:
                self._mla_max_seqlen_k = max(kv_seq_lens_host_values)
            else:
                self._mla_max_seqlen_k = int(kv_seq_lens.max().item())
        else:
            self._mla_q_cu_seq_lens = None
            self._mla_kv_seq_lens = None
            self._mla_q_cu_seq_lens_host = None
            self._mla_kv_seq_lens_host = None
            self._mla_max_seqlen_q = 0
            self._mla_max_seqlen_k = 0

        self._prepare_kv_shard_materialization(metadata)

    def _set_mla_host_lengths(self, query: list[int], kv: list[int] | None, *, graph_mode: bool) -> None:
        if not self.requires_host_kv_lengths:
            self._mla_q_cu_seq_lens_host = self._mla_kv_seq_lens_host = None
            return
        if kv is None:
            kv = cast("torch.Tensor", self._mla_kv_seq_lens).cpu().tolist()
        context = get_forward_context_or_none() if graph_mode else None
        if context is not None and context.execution_state is not None:
            # Deferred task updates keep these lists even when another entry
            # prepares the same backend. Refresh contents on entry activation.
            host_query, host_kv = context.execution_state.mla_fia_lengths
            host_query[:] = query
            host_kv[:] = kv
            query, kv = host_query, host_kv
        elif not isinstance(self._metadata, _PreparedMlaAttention):
            kv = list(kv)
        self._mla_q_cu_seq_lens_host = query
        self._mla_kv_seq_lens_host = kv

    def _prepare_paged_graph(self, *, workspace_kv_length: int | None = None) -> None:
        if self._block_table_i32 is None:
            raise ValueError("paged graph attention requires a block table")
        graph_batch_size = self._block_table_i32.shape[0]
        graph_state = get_forward_context().execution_state
        if graph_state is None:
            raise RuntimeError("paged graph attention requires an execution entry")
        state = graph_state.paged_attention.get(graph_batch_size)
        if state is None:
            workspace_kv_seq_lens = self._kv_seq_lens
            if workspace_kv_length is None and self._prepare_indexed_gqa is not None:
                # A dummy first capture can grow to a full table on replay.
                workspace_kv_length = self._block_table_i32.shape[1] * self.page_size
            if workspace_kv_length is not None:
                workspace_kv_seq_lens = [workspace_kv_length] * graph_batch_size
            num_query_tokens = self._q_cu_seq_lens[-1]
            shape = (num_query_tokens, self.num_heads, self.head_dim)
            output = None
            if graph_state.serial_buffers is None:
                output = get_execution_buffer(
                    ("FIA_OUTPUT", graph_batch_size),
                    lambda: torch.empty(shape, dtype=self.dtype, device=self.device),
                    shared=True,
                )

            def allocate_workspace() -> torch.Tensor:
                cache = next(cache for cache in self._kv_caches if cache.key is not None and cache.value is not None)
                query = output if output is not None else torch.empty(shape, dtype=self.dtype, device=self.device)
                return self._paged_fia.workspace(
                    query,
                    cache.key,
                    cache.value,
                    block_table=self._block_table_i32,
                    q_cu_seq_lens=self._q_cu_seq_lens,
                    kv_seq_lens=workspace_kv_seq_lens,
                    **self._attention_options(),
                )

            state = PagedAttentionGraphState(
                workspace=get_execution_workspace(
                    ("FIA_WORKSPACE", graph_batch_size, tuple(self._q_cu_seq_lens), tuple(workspace_kv_seq_lens)),
                    allocate_workspace,
                ),
                output=output,
                lse=get_execution_buffer(
                    ("FIA_LSE", graph_batch_size),
                    lambda: torch.empty(0, dtype=self.dtype, device=self.device),
                    shared=True,
                ),
                block_table=self._block_table_i32,
                query=[],
                kv=[],
            )
            graph_state.paged_attention[graph_batch_size] = state
        elif self._shared_kv_layout is not None and not self._shared_kv_layout.bank_bytes:
            if state.block_table.shape != self._block_table_i32.shape:
                raise RuntimeError("shared KV graph block-table shape changed during replay")
            state.block_table.copy_(self._block_table_i32)
            self._block_table_i32 = state.block_table
        # Replace values, not list identities: capture-time task closures hold
        # these exact objects, including when another Slot prepares this backend.
        state.query[:] = self._q_cu_seq_lens
        state.kv[:] = self._kv_seq_lens
        self._paged_graph_state = state
        self._q_cu_seq_lens = state.query
        self._kv_seq_lens = state.kv

    def _attention_options(self) -> dict[str, object]:
        causal = bool(self._q_cu_seq_lens) and self._q_cu_seq_lens[-1] != len(self._q_cu_seq_lens) - 1
        return {
            "causal": causal,
            "sliding_window": self.sliding_window if causal else 0,
            "scale": self.scale,
        }

    def _prepare_kv_shard_materialization(self, metadata: AttentionMetadata) -> None:
        self._kv_shard = None
        if not self._is_mla or not (metadata.is_prefill or metadata.is_chunked_prefill):
            return
        if not metadata.has_kv_shard or metadata.kv_split_size <= 1:
            return
        if self._block_table_i32 is None:
            raise RuntimeError("sharded MLA prefill requires a block table")
        cp_size = distributed.cp_world_size(self.device)
        if cp_size <= 1 or cp_size % metadata.kv_split_size:
            raise RuntimeError("KV split must be a positive divisor of the active CP group")

        local_owner = torch.tensor([metadata.kv_split_rank], dtype=torch.int64, device=self.device)
        owner_by_cp_rank = distributed.all_gather(local_owner, 0, cp_size, "cp")
        if torch.any((owner_by_cp_rank < 0) | (owner_by_cp_rank >= metadata.kv_split_size)).item():
            raise RuntimeError("KV split rank must be within the active KV split")
        expected_replicas = cp_size // metadata.kv_split_size
        owner_counts = torch.bincount(owner_by_cp_rank, minlength=metadata.kv_split_size)
        expected_counts = torch.full_like(owner_counts, expected_replicas)
        if not torch.equal(owner_counts, expected_counts):
            raise RuntimeError("KV owner distribution does not match the active CP/KV topology")
        representatives = [
            torch.argmax((owner_by_cp_rank == owner).to(torch.int64)) for owner in range(metadata.kv_split_size)
        ]

        block_table = self._block_table_i32
        entry_ids = torch.arange(
            block_table.numel(),
            dtype=block_table.dtype,
            device=block_table.device,
        ).view_as(block_table)
        owner_offsets = torch.arange(metadata.kv_split_size, dtype=block_table.dtype, device=block_table.device)
        expanded = entry_ids.unsqueeze(-1) * metadata.kv_split_size + owner_offsets
        expanded = torch.where(block_table.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1))
        table = expanded.flatten(1)
        self._kv_shard = _KvShardPlan(
            cp_size,
            torch.stack(representatives),
            block_table.reshape(-1).clamp_min(0).long(),
            table,
            _build_stable_sfa_page_layout(table),
        )

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
    ) -> torch.Tensor:
        metadata = cast("AttentionMetadata | None", self._metadata)
        assert metadata is not None

        layer_id = layer.layer_id
        layer_cache = self._kv_caches[layer_id]
        k_cache, v_cache = layer_cache.key, layer_cache.value
        if k_cache is None or v_cache is None:
            raise RuntimeError(f"KV cache is missing for layer {layer_id}")
        if (
            self._shared_kv_layout is not None
            and self._shared_kv_layout.num_slabs
            and not self._shared_kv_layout.bank_bytes
        ):
            self._active_full_layer = layer_id
            if layer_id in self._shared_full_block_tables:
                self._block_table_i32 = self._shared_full_block_tables[layer_id]
                if self._paged_graph_state is not None:
                    self._paged_graph_state = replace(self._paged_graph_state, block_table=self._block_table_i32)
            # The final arena row can only hold V. Its paired K row is the
            # preceding row, so both FIA operands expose the same row count.
            k_cache = k_cache[: v_cache.shape[0]]
        num_tokens = q.shape[0]

        k_3d = k.view(num_tokens, self.num_kv_heads, self.head_dim).contiguous()
        v_3d = v.view(num_tokens, self.num_kv_heads, self.head_dim).contiguous()
        q_3d = q.view(num_tokens, self.num_heads, self.head_dim).contiguous()

        # Context-Parallel prefill: q/k/v are this rank's sequence shard while
        # the slot_mapping/metadata still describe the full global sequence
        # (C++ does not pre-shard the Python path). All-gather K/V to the full
        # sequence, persist this rank's KV shard, and attend over its causal
        # prefix.
        cp_context = get_forward_context().cp_context
        if cp_context is not None:
            if not (self.causal and getattr(metadata, "is_causal", True)):
                raise NotImplementedError("non-causal draft attention does not support context parallelism")
            if cp_context.has_prefix:
                raise NotImplementedError(
                    "non-MLA Python CP does not support chunked prefill with an existing KV prefix"
                )
            return self._prefill_cp(q_3d, k_3d, v_3d, metadata, cp_context, k_cache, v_cache)

        reshape_paged_cache(self._full_slot_mapping(metadata), k_3d, v_3d, k_cache, v_cache)

        if self._paged_prefill and self._device_attention is None:
            paged = metadata.block_table is not None
            output, _ = self._fused_attention(
                q_3d,
                k_cache if paged else k_3d,
                v_cache if paged else v_3d,
                causal=self.causal and getattr(metadata, "is_causal", True),
                sliding_window=self.sliding_window,
                block_table=self._block_table_i32 if paged else None,
                q_cu_seq_lens=self._q_cu_seq_lens,
                kv_seq_lens=self._kv_seq_lens if paged else None,
                scale=self.scale,
            )
            return output.reshape(num_tokens, self.num_heads * self.head_dim)
        return self._paged_attention(q_3d, k_cache, v_cache)

    def execute_mla(
        self,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor | None,
        k_latent_3d: torch.Tensor | None,
        k_pe_3d: torch.Tensor | None,
        layer: Attention,
        topk: torch.Tensor | None = None,
        cache_is_preprocessed: bool = False,
    ) -> torch.Tensor:
        """Absorbed-MLA attention. Returns [T, H, kv_lora]; caller bmm's W_UV."""
        metadata = self._metadata
        assert metadata is not None, "execute_mla called before prepare()"
        layer_id = layer.layer_id
        layer_cache = self._kv_caches[layer_id]
        # Packed C8 aliases key/value as [int8 NoPE | bf16 RoPE | fp32 scales].
        nope_cache, rope_cache = layer_cache.key, layer_cache.value
        if nope_cache is None:
            raise RuntimeError(f"MLA latent cache is missing for layer {layer_id}")
        if self._block_table_i32 is None:
            raise RuntimeError("MLA requires a block table")
        if self._mla_q_cu_seq_lens is None or self._mla_kv_seq_lens is None:
            raise RuntimeError("MLA requires query and KV sequence lengths")

        c8_enabled = nope_cache.dtype == torch.int8 and nope_cache.size(-1) > q_latent.size(-1)
        if c8_enabled and topk is None:
            raise RuntimeError(
                "SFA C8 packed KV cache only supports sparse (topk) MLA; "
                "dense MLA in this configuration has no C8 kernel."
            )

        cp_context = get_forward_context().cp_context
        if cp_context is None:
            if has_rope_dim(q_pe):
                if rope_cache is None:
                    raise RuntimeError(f"MLA rope cache is missing for layer {layer_id}")
                if topk is None:
                    if self._fia_with_rope is None:
                        raise RuntimeError("dense MLA requires FIA v2 with separate RoPE support")
                    offsets = self._mla_q_cu_seq_lens_host
                    if offsets is None or (layer.causal and self._mla_kv_seq_lens_host is None):
                        raise RuntimeError("dense MLA requires host sequence lengths")
                    if not layer.causal and not uniform_q_len(offsets):
                        raise ValueError("MLA block attention requires fixed-width queries")
                if not cache_is_preprocessed:
                    if k_latent_3d is None or k_pe_3d is None:
                        raise RuntimeError("MLA cache inputs are required")
                    if c8_enabled:
                        kernels.write_mla_c8_kv_cache(
                            metadata.slot_mapping,
                            k_latent_3d,
                            k_pe_3d,
                            nope_cache,
                        )
                    else:
                        write_mla_paged_cache(
                            metadata.slot_mapping,
                            k_latent_3d,
                            k_pe_3d,
                            nope_cache,
                            rope_cache,
                        )
                if topk is None:
                    return self._mla_dense_fia_v2(q_latent, q_pe, nope_cache, rope_cache, layer)
                if c8_enabled:
                    output: torch.Tensor = kernels.kv_quant_sparse_flash_attention(
                        q_latent,
                        q_pe,
                        nope_cache,
                        topk,
                        self._block_table_i32,
                        self._mla_q_cu_seq_lens,
                        self._mla_kv_seq_lens,
                        layer.scale,
                    )
                    return output
            else:
                if topk is None:
                    raise RuntimeError("NoPE MLA requires sparse index output")
                if not cache_is_preprocessed:
                    if k_latent_3d is None:
                        raise RuntimeError("MLA cache inputs are required")
                    write_mla_paged_cache(metadata.slot_mapping, k_latent_3d, k_pe_3d, nope_cache, rope_cache)
                q_pe = rope_cache = None
            return self._mla_sparse(q_latent, q_pe, nope_cache, rope_cache, topk, self._block_table_i32)

        if cache_is_preprocessed:
            raise RuntimeError("CP prefill does not support preprocessed MLA cache inputs")
        if topk is None:
            raise RuntimeError("CP prefill requires sparse MLA index output")
        if k_latent_3d is None:
            raise RuntimeError("CP prefill requires MLA cache inputs")
        if c8_enabled:
            raise RuntimeError("CP prefill does not support SFA C8 packed KV cache")
        if layer.supports_cp_nope_prefill:
            reshape_paged_cache(metadata.slot_mapping, k_latent_3d, k_latent_3d, nope_cache, nope_cache)
            attention_nope, block_table = self._materialize_cp_cache(nope_cache)
            return self._mla_sparse(q_latent, None, attention_nope, None, topk, block_table)

        if k_pe_3d is None or q_pe is None or rope_cache is None:
            raise RuntimeError("CP prefill requires MLA RoPE inputs")
        cache_slots = _cache_slots(metadata)
        global_latent = cp_gather_kv(k_latent_3d, cp_context).contiguous()
        global_rope = cp_gather_kv(k_pe_3d, cp_context).contiguous()
        reshape_paged_cache(
            cache_slots,
            global_latent,
            global_rope,
            nope_cache,
            rope_cache,
        )
        attention_nope, block_table = self._materialize_cp_cache(nope_cache)
        attention_rope, _ = self._materialize_cp_cache(rope_cache)
        query_index = cp_context.query_index
        if query_index.numel() == 0:
            return q_latent.new_zeros(q_latent.shape)
        if self._kv_shard is not None:
            attention_nope, attention_rope, block_table = self._materialize_sfa_layout(
                attention_nope,
                attention_rope,
            )
        q_real = q_latent.index_select(0, query_index)
        q_pe_real = q_pe.index_select(0, query_index)
        topk_real = topk.index_select(0, query_index)
        output = self._mla_sparse(
            q_real,
            q_pe_real,
            attention_nope,
            attention_rope,
            topk_real,
            block_table,
            cp_context=cp_context,
        )
        return torch.zeros_like(q_latent).index_copy_(0, query_index, output)

    def mla_preprocess_context(
        self,
        layer: Attention,
    ) -> MlaPreprocessContext | None:
        metadata = self._metadata
        if metadata is None or metadata.is_prefill or metadata.is_chunked_prefill:
            return None
        layer_cache = self._kv_caches[layer.layer_id]
        kv_cache, rope_cache = layer_cache.key, layer_cache.value
        if kv_cache is None or rope_cache is None:
            raise RuntimeError(f"MLA latent cache is missing for layer {layer.layer_id}")
        # Fused MLA preprocessing writes separate latent and RoPE caches.
        # Packed C8 needs quantization and byte packing in execute_mla instead.
        if kv_cache.dtype == torch.int8 and kv_cache.size(-1) > layer.kv_lora_rank:
            return None
        return MlaPreprocessContext(
            kv_cache=kv_cache,
            rope_cache=rope_cache,
            slot_mapping=metadata.slot_mapping,
        )

    def mla_index_context(self, layer: Attention) -> MlaIndexContext:
        metadata = self._metadata
        assert metadata is not None, "mla_index_context called before prepare()"
        index_table = self.indexer_block_table()
        layer_cache = self._kv_caches[layer.layer_id]
        index_cache = layer_cache.index
        if index_cache is None:
            raise RuntimeError(f"MLA index cache is missing for layer {layer.layer_id}")
        index_cache_scale = layer_cache.indexer_scale
        slot_mapping = _cache_slots(metadata)
        forward = get_forward_context()
        cp_context = forward.cp_context
        # NoPE-prefill CP layers run their indexer against the full logical
        # stream (resharding happens in the MLA path), so drop the CP view.
        index_cp_context = None if cp_context is not None and layer.supports_cp_nope_prefill else cp_context
        if index_cp_context is not None:
            block_table = self._segment_block_table(index_table, index_cp_context)
            q_cu_seq_lens = index_cp_context.q_cu_seqlens_tensor
            kv_seq_lens = index_cp_context.segment_kv_seq_lens_tensor
        else:
            block_table = index_table
            q_cu_seq_lens = cast("torch.Tensor", self._mla_q_cu_seq_lens)
            kv_seq_lens = cast("torch.Tensor", self._mla_kv_seq_lens)

        def get_quant_indexer_metadata(query: torch.Tensor, sparse_count: int) -> torch.Tensor:
            # Capture the tiling producer even if warmup populated the eager cache.
            is_graph_capture = forward.acl_graph is not None
            entry_scope = (
                (q_cu_seq_lens.data_ptr(), kv_seq_lens.data_ptr()) if forward.execution_state is not None else ()
            )
            cache_key = (*query.shape[-2:], sparse_count, index_cache.size(2), is_graph_capture, *entry_scope)
            metadata = self._mla_quant_indexer_metadata.get(cache_key)
            if metadata is None:
                max_seqlen_q, max_seqlen_k = self._mla_max_seqlen_q, self._mla_max_seqlen_k
                if index_cp_context is not None:
                    max_seqlen_q = max_query_len(index_cp_context.q_cu_seqlens)
                    max_seqlen_k = max(index_cp_context.segment_kv_seq_lens, default=0)
                metadata = kernels.quant_lightning_indexer_metadata(
                    query, index_cache, q_cu_seq_lens, kv_seq_lens, max_seqlen_q, max_seqlen_k, sparse_count
                )
                self._mla_quant_indexer_metadata[cache_key] = metadata
            return metadata

        def materialize_index_cache() -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            if cp_context is None or self._kv_shard is None:
                return index_cache, index_cache_scale, block_table
            cache, table = self._materialize_cp_cache(index_cache)
            scale = None
            if index_cache_scale is not None:
                scale, _ = self._materialize_cp_cache(index_cache_scale)
            if index_table is not self._block_table_i32:
                table = block_table
            elif index_cp_context is not None:
                table = self._segment_block_table(table, index_cp_context)
            return cache, scale, table

        context = MlaIndexContext(
            index_cache=index_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            q_cu_seq_lens=q_cu_seq_lens,
            kv_seq_lens=kv_seq_lens,
            index_cache_scale=index_cache_scale,
            get_quant_indexer_metadata=get_quant_indexer_metadata,
            update_index_cache=lambda values, scales: self._update_mla_index_cache(
                index_cache, index_cache_scale, slot_mapping, values, scales
            ),
            materialize_index_cache=materialize_index_cache,
            cp_context=cp_context,
        )
        context_builder = getattr(layer, "mla_index_context_builder", None)
        if context_builder is None:
            return context
        io_indices = self._kpool_linear_state_io_indices
        if io_indices is None:
            io_indices = resolve_linear_state_io_indices(metadata)
            self._kpool_linear_state_io_indices = io_indices
        cap = self.graph_index_history_max_kv if forward.execution_state is not None else None
        return context_builder.build(
            context,
            cap or self._mla_max_seqlen_k,
            layer_cache.kpool_tail,
            io_indices,
            self._kpool_cache_triton_compatible[layer.layer_id],
        )

    def _segment_block_table(
        self,
        block_table: torch.Tensor,
        cp_context: CpContext,
    ) -> torch.Tensor:
        cache = self._mla_cp_block_tables
        cache_key = (id(cp_context), id(block_table))
        segmented = cache.get(cache_key)
        if segmented is None:
            segmented = block_table.index_select(0, cp_context.segment_seq_indices)
            cache[cache_key] = segmented
        return segmented

    @staticmethod
    def _update_mla_index_cache(
        index_cache: torch.Tensor,
        index_cache_scale: torch.Tensor | None,
        slot_mapping: torch.Tensor,
        values: torch.Tensor,
        scales: torch.Tensor | None,
    ) -> None:
        if slot_mapping.numel() == 0:
            return
        cache_view = index_cache.view(-1, index_cache.size(-1))
        # ScatterNdUpdateV2 skips negative slots on device. Keep the row count
        # static: nonzero would synchronize the captured ACLGraph stream.
        scatter_indices = slot_mapping.reshape(-1, 1)
        kernels.scatter_nd_update(cache_view, scatter_indices, values)
        if index_cache_scale is not None and scales is not None:
            scale_view = index_cache_scale.view(-1, index_cache_scale.size(-1))
            kernels.scatter_nd_update(
                scale_view,
                scatter_indices,
                scales,
            )

    def _materialize_cp_cache(self, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self._kv_shard
        if plan is None:
            assert self._block_table_i32 is not None
            return cache, self._block_table_i32
        local = cache.index_select(0, plan.local_blocks)
        gathered = distributed.all_gather(local, 0, plan.cp_size, "cp").view(plan.cp_size, *local.shape)
        blocks = gathered.index_select(0, plan.owners).transpose(0, 1)
        return blocks.flatten(0, 1).contiguous(), plan.block_table

    def _materialize_sfa_layout(
        self,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._kv_shard is not None
        layout = self._kv_shard.layout
        target_nope = nope_cache.new_zeros((layout.page_count, *nope_cache.shape[1:]))
        target_rope = rope_cache.new_zeros((layout.page_count, *rope_cache.shape[1:]))
        target_nope.index_copy_(
            0,
            layout.target_page_ids,
            nope_cache.index_select(0, layout.source_page_ids),
        )
        target_rope.index_copy_(
            0,
            layout.target_page_ids,
            rope_cache.index_select(0, layout.source_page_ids),
        )
        return target_nope, target_rope, layout.block_table

    def _mla_sparse(
        self,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor | None,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor | None,
        topk: torch.Tensor,
        block_table: torch.Tensor,
        *,
        cp_context: CpContext | None = None,
    ) -> torch.Tensor:
        if cp_context is None:
            q_cu_seq_lens = self._mla_q_cu_seq_lens
            kv_seq_lens = self._mla_kv_seq_lens
        else:
            block_table = self._segment_block_table(block_table, cp_context)
            q_cu_seq_lens = cp_context.q_cu_seqlens_tensor
            kv_seq_lens = cp_context.segment_kv_seq_lens_tensor
        output: torch.Tensor
        output, _ = kernels.sparse_flash_attention(
            q_latent,
            nope_cache,
            topk,
            block_table,
            q_cu_seq_lens,
            kv_seq_lens,
            q_pe,
            rope_cache,
            self.scale,
        )
        return output

    def _mla_dense_fia_v2(
        self,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor,
        layer: Attention,
    ) -> torch.Tensor:
        fia = cast(FusedAttention, self._fia_with_rope)
        table = cast("torch.Tensor", self._block_table_i32)
        offsets = cast("list[int]", self._mla_q_cu_seq_lens_host)
        common_kwargs = {
            "query_rope": q_pe,
            "key_rope": rope_cache.flatten(2),
            "q_cu_seq_lens": offsets,
            "block_table": table,
            "scale": layer.scale,
        }
        if not layer.causal:
            capacity = table.shape[1] * nope_cache.shape[1]
            output, _ = fia.run(
                q_latent,
                nope_cache,
                nope_cache,
                atten_mask=self._fia_visibility.live(q_latent, cast("torch.Tensor", self._mla_kv_seq_lens), capacity),
                kv_seq_lens=[capacity] * table.shape[0],
                **common_kwargs,
            )
            return output

        common_kwargs.update(causal=offsets[-1] > len(offsets) - 1, kv_seq_lens=self._mla_kv_seq_lens_host)
        context = get_forward_context()
        if context.execution_state is None:
            if context.acl_graph is not None:
                raise RuntimeError("dense MLA graph attention requires an execution entry")
            output, _ = fia.run(q_latent, nope_cache, nope_cache, **common_kwargs)
            return output

        key = (layer.layer_id, q_latent.device, q_latent.dtype, *q_latent.shape)
        output = get_execution_buffer(("MLA_DENSE_OUTPUT", *key), lambda: torch.empty_like(q_latent), shared=True)
        softmax_lse = get_execution_buffer(("MLA_DENSE_LSE", *key), lambda: q_latent.new_empty(0), shared=True)
        workspace = get_execution_buffer(
            ("MLA_DENSE_WORKSPACE", *key),
            lambda: fia.workspace(q_latent, nope_cache, nope_cache, **common_kwargs),
            shared=True,
        )
        if context.acl_graph is None:
            fia.out(q_latent, nope_cache, nope_cache, workspace=workspace, out=[output, softmax_lse], **common_kwargs)
        else:
            context.acl_graph.capture_task(
                fia.out,
                q_latent,
                nope_cache,
                nope_cache,
                workspace=workspace,
                out=[output, softmax_lse],
                **common_kwargs,
            )
        return output

    # ------------------------------------------------------------------
    # Prefill: packed TND with causal mask
    # ------------------------------------------------------------------

    def _windowed_block_table(self, prepared: _PreparedPagedAttention) -> tuple[torch.Tensor, torch.Tensor]:
        layout = self._shared_kv_layout
        translate = layout is not None and not layout.bank_bytes
        cache_key = self._active_full_layer if translate else None
        table = self._windowed_block_tables.get(cache_key)
        if table is None:
            source = cast("torch.Tensor", self._prepared_full_block_table(prepared))
            lengths = cast("torch.Tensor", prepared.device_kv_lengths)
            width = self._q_cu_seq_lens[1]
            page_size = self.page_size
            window_tokens = self.sliding_window + width - 1
            pages = min((window_tokens + 2 * (page_size - 1)) // page_size, source.shape[1])
            first_page = (lengths - window_tokens).clamp_min(0) // page_size
            columns = first_page[:, None] + torch.arange(pages, device=source.device, dtype=first_page.dtype)
            valid = (columns * page_size < lengths[:, None]) & (columns < source.shape[1])
            indices = columns.clamp_max(source.shape[1] - 1).to(torch.int64)
            block_table = torch.where(valid, source.gather(1, indices), source[:, :1]).contiguous()
            if translate:
                block_table = self._translate_full_block_table(block_table)
            key_positions = first_page.view(-1, 1, 1, 1) * page_size + torch.arange(
                pages * page_size, device=source.device, dtype=lengths.dtype
            ).view(1, 1, 1, -1)
            table = block_table, key_positions
            self._windowed_block_tables[cache_key] = table
        return table

    def _bounded_paged_graph_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        prepared: _PreparedPagedAttention,
    ) -> torch.Tensor:
        context = get_forward_context()
        graph_context = context.acl_graph
        assert context.execution_state is not None
        translated_table = self._translate_full_block_table(self._prepared_full_block_table(prepared))

        state_key = (
            (query.shape[0], self._active_full_layer)
            if self._shared_kv_layout is not None
            and self._shared_kv_layout.num_slabs
            and not self._shared_kv_layout.bank_bytes
            else query.shape[0]
        )
        state = context.execution_state.paged_attention.get(state_key)
        if state is None:
            state = PagedAttentionGraphState(
                workspace=None,
                output=None
                if context.execution_state.serial_buffers is not None
                else get_execution_buffer(("BOUNDED_FIA_OUTPUT", query.shape[0]), lambda: torch.empty_like(query)),
                lse=get_execution_buffer(
                    ("BOUNDED_FIA_LSE", query.shape[0]),
                    lambda: torch.empty(0, device=query.device, dtype=query.dtype),
                ),
                block_table=translated_table,
                query=[],
                kv=prepared.kv_seq_lens,
            )
            context.execution_state.paged_attention[state_key] = state
        elif self._shared_kv_layout is not None and not self._shared_kv_layout.bank_bytes:
            if state.block_table.shape != translated_table.shape:
                raise RuntimeError("shared bounded graph block-table shape changed during replay")
            state.block_table.copy_(translated_table)

        output = state.output
        if output is None:
            output = torch.empty_like(query)
        # Serial graphs reuse their capture pool. Keep owners alive through
        # this call, but do not pin each shape's mask and activations in tasks.
        borrow_buffers = graph_context is not None and state.output is None
        captured_query = borrow_acl_graph_tensor(query) if borrow_buffers else query
        captured_output = borrow_acl_graph_tensor(output) if borrow_buffers else output

        fia_out = self._fused_attention.out
        options = {
            "atten_mask": self._fia_visibility.live(
                query,
                cast("torch.Tensor", prepared.device_kv_lengths),
                prepared.kv_capacity,
                causal=self.causal and getattr(self._metadata, "is_causal", True),
                decode_workspace=not self._paged_prefill,
                borrow=borrow_buffers,
            ),
            "block_table": state.block_table,
            "kv_seq_lens": state.kv,
            "scale": self.scale,
            "workspace": state.workspace,
            "out": [captured_output, state.lse],
        }
        if graph_context is None:
            # Capture warmup acquires the scratch here: a workspace first
            # requested during capture stays pinned in that graph's pool.
            fia_out(query, key, value, **options)
        else:
            graph_context.capture_task(fia_out, captured_query, key, value, **options)
        return output

    def _device_paged_attention(
        self, q: torch.Tensor, key: torch.Tensor, value: torch.Tensor, prepared: _PreparedPagedAttention
    ) -> torch.Tensor:
        batch = len(prepared.kv_seq_lens)
        query = q.view(batch, self._q_cu_seq_lens[1], self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        window = self.sliding_window if self._paged_prefill else 0
        if not window and shares_execution_workspace() and not getattr(self._metadata, "fixed_graph_kv_bound", False):
            output = self._bounded_paged_graph_attention(query, key, value, prepared)
        else:
            table: torch.Tensor | None
            positions: torch.Tensor | int
            if window:
                table, positions = self._windowed_block_table(prepared)
                lengths = [positions.shape[-1]] * batch
            else:
                table, positions = self._block_table_i32, prepared.kv_capacity
                context = get_forward_context_or_none() if self._paged_prefill else None
                lengths = (
                    [prepared.kv_capacity] * batch
                    if not self._paged_prefill or (context is not None and context.acl_graph is not None)
                    else prepared.kv_seq_lens
                )
            output, _ = self._fused_attention(
                query,
                key,
                value,
                atten_mask=self._fia_visibility.live(
                    query,
                    cast("torch.Tensor", prepared.device_kv_lengths),
                    positions,
                    causal=self.causal and getattr(self._metadata, "is_causal", True),
                    sliding_window=window,
                    decode_workspace=not self._paged_prefill,
                ),
                block_table=table,
                kv_seq_lens=lengths,
                scale=self.scale,
            )
        return output.transpose(1, 2).reshape(q.size(0), self.num_heads * self.head_dim)

    # ------------------------------------------------------------------
    # Context-Parallel prefill: all-gather KV, attend over causal prefix
    # ------------------------------------------------------------------

    def _prefill_cp(
        self,
        q_3d: torch.Tensor,
        k_3d: torch.Tensor,
        v_3d: torch.Tensor,
        metadata: AttentionMetadata,
        cp_context: CpContext,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill attention for this rank's zigzag sequence shard.

        q/k/v hold this rank's ``total_local`` rows (two owned chunks per
        sequence, padding rows zeroed). We all-gather K/V back to the full
        global-order sequence, write the complete KV into the paged cache (so a
        later non-CP decode sees every position), then run one FIA over this
        rank's real queries. Each owned (sequence, half) segment is a packed
        sub-sequence: its ``real_count`` queries attend the causal prefix
        ``[0, segment_start + real_count)`` selected by ``kv_gather_index``.
        """
        local_tokens = q_3d.shape[0]

        kv_global_k = cp_gather_kv(k_3d, cp_context)
        kv_global_v = cp_gather_kv(v_3d, cp_context)

        # Persist the full global-order KV into this rank's paged cache.
        reshape_paged_cache(
            self._full_slot_mapping(metadata),
            kv_global_k.contiguous(),
            kv_global_v.contiguous(),
            k_cache,
            v_cache,
        )

        # A CP rank can own only padding chunks when every sequence in the batch
        # is shorter than the zigzag chunk grid (e.g. a 1-token prompt with
        # cp_size > 1). It then has no real queries. The KV all-gather above
        # already ran (collectives must stay in lockstep across ranks) and the
        # full global KV is now in this rank's paged cache, so skip the FIA:
        # calling it with a 0-row query and empty actual_seq_lengths is rejected
        # by npu_fused_infer_attention. Return the all-zero shard directly.
        if cp_context.query_index.numel() == 0:
            return q_3d.new_zeros(local_tokens, self.num_heads * self.head_dim)

        # Real queries this rank owns, packed per (sequence, half) segment.
        q_real = q_3d.index_select(0, cp_context.query_index).contiguous()
        # Each segment's causal KV prefix, packed in the same segment order.
        kv_prefix_k = kv_global_k.index_select(0, cp_context.kv_gather_index).contiguous()
        kv_prefix_v = kv_global_v.index_select(0, cp_context.kv_gather_index).contiguous()

        output, _ = self._fused_attention(
            q_real,
            kv_prefix_k,
            kv_prefix_v,
            causal=True,
            q_cu_seq_lens=cp_context.q_cu_seqlens,
            kv_seq_lens=cp_context.segment_kv_seq_lens,
            scale=self.scale,
        )
        output = output.reshape(-1, self.num_heads * self.head_dim)

        # Scatter real-query outputs back into the padded [total_local] layout;
        # padding rows stay zero (they are never selected by restore_index in
        # the subsequent all-gather merge).
        out_local = q_3d.new_zeros(local_tokens, self.num_heads * self.head_dim)
        out_local.index_copy_(0, cp_context.query_index, output)
        return out_local

    # ------------------------------------------------------------------
    # Decode: FIA with block_table (paged KV, no gather)
    # ------------------------------------------------------------------

    def _paged_attention(
        self,
        q_3d: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = q_3d.size(0)
        if self._device_attention is not None:
            return self._device_paged_attention(q_3d, k_cache, v_cache, self._device_attention)

        context = get_forward_context()
        graph_context = context.acl_graph
        state = self._paged_graph_state
        options = self._attention_options()
        if graph_context is not None or (context.execution_state is not None and state is not None):
            if state is None:
                raise RuntimeError("ACL graph output buffer is not prepared")
            output = state.output
            if output is None:
                output = torch.empty(q_3d.shape, dtype=self.dtype, device=self.device)
            borrow_buffers = graph_context is not None and state.output is None
            captured_query = borrow_acl_graph_tensor(q_3d) if borrow_buffers else q_3d
            captured_output = borrow_acl_graph_tensor(output) if borrow_buffers else output
            graph_options = {
                **options,
                "q_cu_seq_lens": state.query,
                "kv_seq_lens": state.kv,
                "block_table": state.block_table,
                "workspace": state.workspace,
                "out": [captured_output, state.lse],
            }
            if graph_context is None:
                self._paged_fia.out(q_3d, k_cache, v_cache, **graph_options)
                return output.reshape(num_tokens, self.num_heads * self.head_dim)
            rebind = None
            # A rebound executor carries no mask, so it serves the plain decode call only.
            if self._rebinds_graph_tasks and not options["causal"]:
                # The binding flattens head-major pages itself; a rebind calls the operator directly.
                flat_key, flat_value = flat_pages(k_cache, v_cache)
                rebind = FIARebindInputs(
                    query=captured_query,
                    key=flat_key,
                    value=flat_value,
                    attention_out=captured_output,
                    softmax_lse=state.lse,
                    block_table=state.block_table,
                    q_cu_seq_lens=state.query,
                    kv_seq_lens=state.kv,
                    scale=self.scale,
                    workspace=state.workspace,
                )
            graph_context.capture_task(
                self._paged_fia.out,
                captured_query,
                k_cache,
                v_cache,
                rebind=rebind,
                **graph_options,
            )
            return output.reshape(num_tokens, self.num_heads * self.head_dim)

        output, _ = self._paged_fia.run(
            q_3d,
            k_cache,
            v_cache,
            q_cu_seq_lens=self._q_cu_seq_lens,
            kv_seq_lens=self._kv_seq_lens,
            block_table=self._block_table_i32,
            **options,
        )
        return output.reshape(num_tokens, self.num_heads * self.head_dim)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _direct_full_addresses(
        self, metadata: AttentionMetadata, logical_table: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        layout = self._shared_kv_layout
        if layout is None or not layout.bank_bytes:
            return None, None
        table = getattr(metadata, "shared_full_block_table", None)
        slots = getattr(metadata, "shared_full_slot_mapping", None)
        if table is None and slots is None and len(metadata.q_cu_seq_lens_host_values) == 1:
            if logical_table is None:
                raise ValueError("mirrored shared Full warmup requires a paged table shape")
            table = torch.full_like(logical_table, layout.full_read_padding_row, dtype=torch.int32)
            slots = torch.full_like(metadata.slot_mapping, -1, dtype=torch.int32)
        if table is None or slots is None:
            raise ValueError("mirrored shared Full attention requires native final block tables and token slots")
        if (
            table.ndim != 2
            or slots.ndim != 1
            or table.dtype != torch.int32
            or slots.dtype != torch.int32
            or table.device != slots.device
            or table.device != metadata.slot_mapping.device
            or not table.is_contiguous()
            or not slots.is_contiguous()
            or slots.shape != metadata.slot_mapping.shape
            or (logical_table is not None and table.shape != logical_table.shape)
        ):
            raise ValueError("shared Full addresses must be final contiguous int32 views aligned with the batch")
        return table, slots

    def _prepared_full_block_table(self, prepared: _PreparedPagedAttention) -> torch.Tensor | None:
        layout = self._shared_kv_layout
        if layout is not None and layout.bank_bytes:
            if prepared.shared_full_block_table is None or prepared.shared_full_slot_mapping is None:
                raise ValueError("prepared mirrored Full attention requires native final addresses")
            return prepared.shared_full_block_table
        return prepared.block_table

    def _translate_full_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        layout = self._shared_kv_layout
        if layout is None or layout.bank_bytes:
            return block_table
        if layout.num_slabs:
            if self._active_full_layer is None:
                return block_table
            return layout.full_block_table(block_table, self._kv_caches[self._active_full_layer].full_block_rows)
        return layout.full_block_table(block_table)

    def _prepare_shared_full_tables(self, *, update: bool = True) -> None:
        layout = self._shared_kv_layout
        if layout is None or not layout.num_slabs or layout.bank_bytes:
            return
        if self._shared_full_row_table is None:
            full_caches = [(layer_id, cache) for layer_id, cache in enumerate(self._kv_caches) if cache.key is not None]
            self._shared_full_layer_ids = tuple(layer_id for layer_id, _ in full_caches)
            self._shared_full_row_table = CacheRowTable([cache.full_block_rows for _, cache in full_caches])
        rows = self._shared_full_row_table.rows() if update else None
        block_table = self._block_table_i32
        context = get_forward_context_or_none()
        execution_state = None if context is None else context.execution_state

        def _layer_buffers(
            kind: str, source: torch.Tensor, shape: tuple[int, ...]
        ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
            key = (kind, self._shared_full_layer_ids, shape)
            if not update and (execution_state is None or key not in execution_state.persistent_buffers):
                raise RuntimeError("shared Full replay requires metadata buffers owned by a captured graph entry")
            buffer = (
                get_execution_buffer(key, lambda: source.new_empty(shape))
                if context is not None
                else source.new_empty(shape)
            )
            if execution_state is None:
                return buffer, dict(zip(self._shared_full_layer_ids, buffer.unbind(0)))
            views = execution_state.shared_full_layer_views.get(key)
            if views is None:
                views = dict(zip(self._shared_full_layer_ids, buffer.unbind(0)))
                execution_state.shared_full_layer_views[key] = views
            return buffer, views

        metadata = self._metadata
        slot_mapping = (
            getattr(metadata, "local_slot_mapping", None)
            if getattr(metadata, "has_kv_shard", False)
            else getattr(metadata, "slot_mapping", None)
        )
        tables = None
        if block_table is not None:
            shape = (len(self._shared_full_layer_ids), *block_table.shape)
            tables, self._shared_full_block_tables = _layer_buffers("SHARED_FULL_BLOCK_TABLES", block_table, shape)
        if slot_mapping is None:
            if update and tables is not None:
                layout.full_block_table(block_table, rows, out=tables)
            return
        shape = (len(self._shared_full_layer_ids), *slot_mapping.shape)
        mappings, self._shared_full_slot_mappings = _layer_buffers("SHARED_FULL_SLOT_MAPPINGS", slot_mapping, shape)
        if update:
            if (
                tables is not None
                and has_shared_full_indices_out()
                and tables.numel() + mappings.numel() <= _SHARED_FULL_MAPPING_MAX_FUSED_ELEMENTS
                and block_table.device.type == "npu"
                and block_table.dtype == torch.int32
                and slot_mapping.dtype == torch.int32
                and block_table.is_contiguous()
                and slot_mapping.is_contiguous()
                and rows.dtype == torch.int32
                and rows.stride(1) == 1
                and rows.stride(0) >= rows.shape[1]
            ):
                shared_full_indices_out(
                    block_table,
                    slot_mapping,
                    rows,
                    layout.page_size_tokens,
                    layout.full_read_padding_row,
                    tables,
                    mappings,
                )
            else:
                if tables is not None:
                    layout.full_block_table(block_table, rows, out=tables)
                layout.full_slot_mapping(slot_mapping, rows, out=mappings)
        self._shared_full_slot_mapping_source = slot_mapping

    def _full_slot_mapping(self, metadata: AttentionMetadata) -> torch.Tensor:
        slot_mapping = _cache_slots(metadata)
        if self._direct_full_slot_mapping is not None:
            return self._direct_full_slot_mapping
        layout = self._shared_kv_layout
        if layout is None:
            return slot_mapping
        if slot_mapping is self._shared_full_slot_mapping_source:
            prepared = self._shared_full_slot_mappings.get(self._active_full_layer)
            if prepared is not None:
                return prepared
        rows = (
            self._kv_caches[self._active_full_layer].full_block_rows
            if layout.num_slabs and self._active_full_layer is not None
            else None
        )
        translated = layout.full_slot_mapping(slot_mapping, rows)
        return copy_into_execution_buffer(
            ("SHARED_FULL_SLOT_MAPPING", self._active_full_layer, tuple(translated.shape)), translated
        )
