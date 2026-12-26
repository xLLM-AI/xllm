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

"""DeepSeek-V4 compressed-attention backend.

Orchestrates the model's sliding attention, Compressed Sparse Attention (CSA),
and Heavily Compressed Attention (HCA) layers. It consumes the legacy xLLM
runtime :class:`DsaMetadata` contract built by :mod:`dsa_metadata` and drives
``sparse_attn_sharedkv``, KV compression, and the CSA lightning indexer. This is
the Python counterpart of C++ ``DSAttentionImpl``
(``core/layers/npu_torch/deepseek_sparse_attention.cpp``).

The backend owns no KV storage: caches are bound from the C++ executor's
``LayerCache`` 11-tuple. Per step it builds current-forward metadata, resolves
the per-layer cache mapping, writes new KV into the sliding-window cache, runs
the CSA/HCA compressor, runs the indexer for CSA, and dispatches the sparse
attention kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention import dsv4, max_query_length
from xllm_kernel.ops.attention.dsa import indexer as dsa_indexer

from xllm.python.attention.backend import AttentionBackend, LayerCache
from xllm.python.attention.dsa_metadata import (
    DSA_CACHE_SLIDING_WINDOW,
    DSA_CACHE_TOKEN,
    DsaMetadata,
    DsaMetadataBuilder,
    build_cache_specs,
)
from xllm.python.layers.rotary_embedding import expand_half_rope_cos_sin
from xllm.python.model_executor.forward_context import get_forward_context

if TYPE_CHECKING:
    from collections.abc import Callable

    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.attention.dsa_metadata import DSACacheInfo
    from xllm.python.layers.attention import AttentionLayer
    from xllm.python.model_executor.v4_cp_context import DeepseekV4CpContext

_PACKED_FIELDS = ("kv_seq_lens", "q_cu_seq_lens", "c4_cos", "c4_sin", "c128_cos", "c128_sin")
_GRAPH_FIELDS = (*_PACKED_FIELDS, "c1_metadata", "c4_metadata", "c128_metadata", "qli_metadata")


@dataclass
class _CompressedAttentionCacheMapping:
    """Per-layer resolved cache indices (mirrors C++ ``DsaCacheMapping``)."""

    cmp_cache_idx: int
    ori_cache_idx: int

    @classmethod
    def from_layer_caches(cls, caches: list[DSACacheInfo]) -> tuple[int, _CompressedAttentionCacheMapping]:
        swa = next(i for i, cache in enumerate(caches) if cache.cache_type == DSA_CACHE_SLIDING_WINDOW)
        return caches[0].ratio, cls(0 if swa else -1, swa)


class DsaAttentionBackend(AttentionBackend):
    """Unified backend for DeepSeek-V4 sliding, CSA, and HCA layers on NPU.

    The same backend dispatches C1, C4, and C128 layers, selected from each
    layer's compression ratio.
    """

    def __init__(
        self,
        compress_ratios: list[int],
        sliding_window: int,
        n_layers: int,
        num_heads: int,
        index_topk: int,
        index_n_heads: int,
        rope_head_dim: int,
        device: torch.device,
        max_swa_kv_len: int | None = None,
        block_size: int = 128,
        history_ratios: list[int] | None = None,
    ) -> None:
        self.caches_info, self.group_infos = build_cache_specs(compress_ratios, block_size, n_layers, history_ratios)
        self._cache_mappings = [
            _CompressedAttentionCacheMapping.from_layer_caches(caches) for caches in self.caches_info
        ]
        self._layer_ratios = tuple(dict.fromkeys(ratio for ratio, _ in self._cache_mappings))
        self._builder = DsaMetadataBuilder(self.caches_info, self.group_infos)
        self.sliding_window = sliding_window
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.rope_head_dim = rope_head_dim
        self.num_heads = num_heads
        self.device = device
        self._kv_caches: list[LayerCache] = []
        self._max_swa_kv_len = max_swa_kv_len

    # -- AttentionBackend interface -----------------------------------------

    @property
    def uses_executor_cp_context(self) -> bool:
        return False

    def create_graph_block_tables(
        self,
        batch_size: int,
        max_model_len: int,
        max_block_columns: int,
    ) -> tuple[torch.Tensor, ...]:
        tables: list[torch.Tensor] = []
        for group in self.group_infos:
            columns = max_block_columns
            if group.cache_type == DSA_CACHE_TOKEN:
                tokens_per_block = group.ratio * group.block_size
                columns = max((max_model_len + tokens_per_block - 1) // tokens_per_block, 1)
            # Only native CSA2 consumes the grouped tables directly on device.
            device = self.device if getattr(self, "uses_full_kv_graph_tables", False) else "cpu"
            tables.append(torch.zeros((batch_size, columns), dtype=torch.int32, device=device))
        return tuple(tables)

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        index_cache = None
        if self.index_topk > 0:
            for layer_id, ((ratio, _), cache) in enumerate(zip(self._cache_mappings, kv_caches, strict=False)):
                if ratio == 4 and cache.index is not None:
                    index_cache = cache.index
                    scale = cache.indexer_scale
                    if scale is None or scale.numel() == 0:
                        message = f"DeepSeek-V4 C4 layer {layer_id} requires an indexer scale cache"
                        raise ValueError(message)
        self._index_cache = index_cache
        self._kv_caches = kv_caches

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        if graph_mode:
            metadata.dsa_graph_mode = True

    def prepare_graph_replay(self, metadata: AttentionMetadata) -> None:
        persistent = cast("DsaMetadata | None", metadata.dsa_metadata)
        if persistent is None:
            raise RuntimeError("ACL graph DSA metadata must be captured before replay")
        self.prepare(metadata, graph_mode=True)
        refreshed = self._build_dsa_metadata_for_forward(metadata)
        self._build_inverse_input_sin(refreshed)
        self._build_precomputed_metadata(refreshed)
        self._copy_graph_dsa_metadata(persistent, refreshed)

    def reset_forward(self, metadata: AttentionMetadata) -> None:
        """Drop request-owned DSA state before attaching the next request.

        The model calls this immediately before attaching its current RoPE
        tables.  Keeping reset separate from :meth:`prepare` preserves the
        required attach-then-build ordering for compressed positions.
        """
        metadata.dsa_metadata = None
        metadata.dsa_positions = None
        metadata.dsa_cos_sin = None
        metadata.dsa_c4_cos_sin = None
        metadata.dsa_c128_cos_sin = None
        metadata.dsa_graph_mode = False

    def prepare_dsa_metadata_for_forward(
        self, metadata: AttentionMetadata, *, cp_context: DeepseekV4CpContext | None = None
    ) -> None:
        dsa = self._build_dsa_metadata_for_forward(metadata)
        if cp_context is not None:
            dsa.v4_cp_context = cp_context
            cp_context.global_lengths = dsa.q_cu_seq_lens, dsa.kv_seq_lens
            cp_context.global_rope_by_ratio = dsa.input_rope_by_ratio
            local_rope = {
                pair: (cp_context.shard_rows(pair[0]), cp_context.shard_rows(pair[1]))
                for pair in dict.fromkeys(dsa.input_rope_by_ratio.values())
            }
            dsa.input_rope_by_ratio = {ratio: local_rope[pair] for ratio, pair in dsa.input_rope_by_ratio.items()}

            local_kv = cp_context.local_kv_seq_lens
            dsa.q_cu_seq_lens = torch.tensor(cp_context.local_q_cu_seq_lens, dtype=torch.int32, device=self.device)
            dsa.kv_seq_lens = torch.tensor(local_kv, dtype=torch.int32, device=self.device)
            dsa.max_seq_len = max(local_kv, default=0)
        self._build_inverse_input_sin(dsa)
        self._build_precomputed_metadata(dsa)
        metadata.dsa_metadata = dsa

    def _build_dsa_metadata_for_forward(
        self,
        metadata: AttentionMetadata,
    ) -> DsaMetadata:
        q_cu_seq_lens = getattr(metadata, "graph_q_cu_seq_lens_host_values", None) or metadata.q_cu_seq_lens_host_values
        multi_block_tables = metadata.multi_block_tables
        if len(self.group_infos) == 1:
            # SWA-only layers never consume compressed tables.
            multi_block_tables = multi_block_tables[:1]
        max_seq_len = int(getattr(metadata, "max_seq_len", 0))
        kv_seq_lens_host = getattr(metadata, "kv_seq_lens_host", None)
        if kv_seq_lens_host is not None and kv_seq_lens_host.numel() > 0:
            kv_seq_lens = kv_seq_lens_host.cpu().tolist()
        else:
            kv_seq_lens = list(getattr(metadata, "kv_seq_lens_host_values", None) or [])
        new_cache_slots = getattr(metadata, "new_cache_slots_host_values", None)
        # The dsa_* fields are legacy C++/pybind contract names. Their tensors
        # are model-owned and scoped to the current forward.
        positions = getattr(metadata, "dsa_positions", None)
        if positions is None:
            positions = torch.empty(0, dtype=torch.int64)
        enable_graph = bool(getattr(metadata, "dsa_graph_mode", False))
        graph_capacity_cols = int(getattr(metadata, "dsa_graph_block_table_cols", 0))
        if len(metadata.q_cu_seq_lens_host_values) == 1:
            if kv_seq_lens_host is not None and kv_seq_lens_host.numel():
                max_seq_len = max(max_seq_len, *kv_seq_lens)
            row_count = max(len(kv_seq_lens), len(q_cu_seq_lens) - 1, 1)
            if len(q_cu_seq_lens) == 1:
                q_cu_seq_lens = range(row_count + 1)
            dummy_kv_len = max(self.index_topk, self.sliding_window, max_query_length(q_cu_seq_lens))
            kv_seq_lens = [dummy_kv_len] * row_count
            host_device = kv_seq_lens_host.device if kv_seq_lens_host is not None else torch.device("cpu")
            multi_block_tables = self._build_empty_dp_block_tables(
                multi_block_tables,
                row_count,
                dummy_kv_len,
                host_device,
                graph_mode=enable_graph,
                graph_block_table_capacity_cols=graph_capacity_cols,
            )
        compressed_metadata = self._builder.build(
            multi_block_tables=multi_block_tables,
            kv_seq_lens=kv_seq_lens,
            q_cu_seq_lens=q_cu_seq_lens,
            positions=positions,
            new_cache_slots=new_cache_slots,
            enable_graph=enable_graph,
            graph_block_table_capacity_cols=graph_capacity_cols,
            max_seq_len=max_seq_len,
        )
        compressed_metadata.uses_packed_queries = getattr(metadata, "is_chunked_prefill", False) or (
            getattr(metadata, "is_prefill", False) and len(metadata.q_cu_seq_lens_host_values) > 1
        )
        compressed_metadata.graph_token_capacity = int(getattr(metadata, "dsa_graph_token_capacity", 0) or 0)
        if getattr(metadata, "dsa_cos_sin", None) is not None:
            self._build_dsa_rope_metadata(compressed_metadata, metadata, positions)
        captured = getattr(metadata, "dsa_metadata", None) if enable_graph else None
        self._move_metadata_to_device(compressed_metadata, captured)
        return compressed_metadata

    def _build_empty_dp_block_tables(
        self,
        block_tables: list[torch.Tensor],
        batch_size: int,
        dummy_kv_len: int,
        fallback_device: torch.device,
        *,
        graph_mode: bool,
        graph_block_table_capacity_cols: int,
    ) -> list[torch.Tensor]:
        """Use reserved block 0 while preserving each cache manager's graph capacity."""
        normalized: list[torch.Tensor] = []
        for group_id, group_info in enumerate(self.group_infos):
            if group_info.cache_type == DSA_CACHE_TOKEN:
                cache_slot_count = dummy_kv_len // group_info.ratio
            elif group_info.cache_type == DSA_CACHE_SLIDING_WINDOW:
                cache_slot_count = group_info.block_size
            else:
                cache_slot_count = dummy_kv_len
            required_columns = max(
                (cache_slot_count + group_info.block_size - 1) // group_info.block_size,
                1,
            )

            device = fallback_device
            captured_columns = 0
            if graph_mode and group_id < len(block_tables):
                table = block_tables[group_id]
                device = table.device
                captured_columns = int(table.size(1))
            if group_info.cache_type == DSA_CACHE_SLIDING_WINDOW:
                required_storage_columns = max(
                    (dummy_kv_len + group_info.block_size - 1) // group_info.block_size,
                    1,
                )
                if graph_mode and graph_block_table_capacity_cols < required_storage_columns:
                    raise ValueError(
                        "ACL graph SWA block table capacity is too small for "
                        f"empty-DP history: requires {required_storage_columns} "
                        f"columns, capacity is {graph_block_table_capacity_cols}"
                    )
                block_count = required_columns
            else:
                block_count = max(required_columns, captured_columns)
            normalized.append(
                torch.zeros(
                    (batch_size, block_count),
                    dtype=torch.int32,
                    device=device,
                )
            )
        return normalized

    @classmethod
    def _copy_graph_dsa_metadata(
        cls,
        persistent: DsaMetadata,
        refreshed: DsaMetadata,
    ) -> None:
        """Copy replay values into the tensors retained by ACL graph capture."""
        if len(persistent.block_tables) != len(refreshed.block_tables):
            raise RuntimeError("ACL graph DSA block-table layer count changed")
        if len(persistent.slot_mappings) != len(refreshed.slot_mappings):
            raise RuntimeError("ACL graph DSA slot-mapping layer count changed")
        if persistent.input_rope_by_ratio.keys() != refreshed.input_rope_by_ratio.keys():
            raise RuntimeError("ACL graph DSA RoPE ratio set changed")

        copied_fields: dict[int, int] = {}
        for field_name in _GRAPH_FIELDS:
            target, source = getattr(persistent, field_name, None), getattr(refreshed, field_name, None)
            target_id, source_id = id(target), id(source)
            if copied_fields.get(target_id) != source_id:
                cls._copy_graph_tensor(target, source, field_name)
                copied_fields[target_id] = source_id
        copied: dict[int, int] = {}
        for field_name in ("block_tables", "slot_mappings"):
            for layer_id, (persistent_layer, refreshed_layer) in enumerate(
                zip(getattr(persistent, field_name), getattr(refreshed, field_name), strict=True)
            ):
                name = f"{field_name}[{layer_id}]"
                if len(persistent_layer) != len(refreshed_layer):
                    raise RuntimeError(f"ACL graph DSA {name} count changed")
                for index, (target, source) in enumerate(zip(persistent_layer, refreshed_layer, strict=True)):
                    target_id, source_id = id(target), id(source)
                    if copied.get(target_id) != source_id:
                        cls._copy_graph_tensor(target, source, f"{name}[{index}]", pad_value=-1)
                        copied[target_id] = source_id
        for field_name, pad_value in (
            ("ori_sparse_indices", -1),
            ("ori_topk_length", 0),
        ):
            cls._copy_graph_tensor(
                getattr(persistent, field_name),
                getattr(refreshed, field_name),
                field_name,
                pad_value=pad_value,
            )

        for ratio, persistent_pair in persistent.input_rope_by_ratio.items():
            refreshed_pair = refreshed.input_rope_by_ratio[ratio]
            for name, target, source in zip(
                ("cos", "sin", "inverse_sin"),
                (*persistent_pair, persistent.inverse_input_sin_by_ratio[ratio]),
                (*refreshed_pair, refreshed.inverse_input_sin_by_ratio[ratio]),
                strict=True,
            ):
                target_id, source_id = id(target), id(source)
                if copied_fields.get(target_id) != source_id:
                    cls._copy_graph_tensor(target, source, f"input_rope[{ratio}].{name}")
                    copied_fields[target_id] = source_id

        persistent.q_cu_seq_lens_host_values = refreshed.q_cu_seq_lens_host_values
        persistent.kv_seq_lens_host_values = refreshed.kv_seq_lens_host_values
        persistent.max_seq_len = refreshed.max_seq_len
        persistent.is_acl_graph = refreshed.is_acl_graph
        persistent.graph_token_capacity = refreshed.graph_token_capacity
        persistent.precomputed_metadata_inputs = refreshed.precomputed_metadata_inputs

    @staticmethod
    def _copy_graph_tensor(
        persistent: torch.Tensor | None,
        refreshed: torch.Tensor | None,
        name: str,
        *,
        pad_value: int = 0,
    ) -> None:
        if persistent is None and refreshed is None:
            return
        if persistent is None or refreshed is None:
            raise RuntimeError(f"ACL graph DSA tensor availability changed for {name}")
        if persistent.dtype != refreshed.dtype or persistent.device != refreshed.device:
            raise RuntimeError(f"ACL graph DSA tensor type changed for {name}")
        if persistent.shape == refreshed.shape:
            if persistent.data_ptr() != refreshed.data_ptr():
                persistent.copy_(refreshed, non_blocking=True)
            return
        prefix_compatible = (
            persistent.dim() == refreshed.dim()
            and refreshed.dim() > 0
            and refreshed.shape[0] <= persistent.shape[0]
            and persistent.shape[1:] == refreshed.shape[1:]
        )
        if not prefix_compatible:
            raise RuntimeError(
                f"ACL graph DSA tensor shape changed for {name}: {tuple(persistent.shape)} != {tuple(refreshed.shape)}"
            )
        persistent.fill_(pad_value)
        persistent[: refreshed.shape[0]].copy_(refreshed, non_blocking=True)

    def _build_dsa_rope_metadata(
        self,
        dsa: DsaMetadata,
        metadata: AttentionMetadata,
        query_positions: torch.Tensor,
    ) -> None:
        query_rope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        indexed_queries: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for ratio in self._layer_ratios:
            cache = metadata.dsa_cos_sin if ratio == 1 else getattr(metadata, f"dsa_c{ratio}_cos_sin")
            if cache is None or cache.shape[1:] != (self.rope_head_dim,) or cache.size(0) == 0:
                message = f"DeepSeek-V4 RoPE cache for ratio {ratio} must have width {self.rope_head_dim}"
                raise ValueError(message)
            if id(cache) not in indexed_queries:
                query_indices = query_positions.to(device=cache.device, dtype=torch.int64)
                indexed_queries[id(cache)] = expand_half_rope_cos_sin(cache.index_select(0, query_indices))
            query_rope[ratio] = indexed_queries[id(cache)]
            if ratio != 1:
                positions = dsa.compressed_positions[ratio] if query_positions.numel() else query_positions
                async_copy = (
                    dsa.is_acl_graph
                    and metadata.dsa_metadata is not None
                    and positions.device.type == "cpu"
                    and cache.device.type == "npu"
                )
                if async_copy:
                    positions = positions.pin_memory()
                indices = positions.to(device=cache.device, dtype=torch.int64, non_blocking=async_copy)
                cos, sin = expand_half_rope_cos_sin(cache.index_select(0, indices))
                setattr(dsa, f"c{ratio}_cos", cos)
                setattr(dsa, f"c{ratio}_sin", sin)
        dsa.input_rope_by_ratio = query_rope

    @staticmethod
    def _build_inverse_input_sin(dsa: DsaMetadata) -> None:
        query_rope = dsa.input_rope_by_ratio
        inverse_sines = {sin: -sin for sin in dict.fromkeys(sin for _, sin in query_rope.values())}
        dsa.inverse_input_sin_by_ratio = {ratio: inverse_sines[sin] for ratio, (_, sin) in query_rope.items()}

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionLayer,
        *,
        compressor: Callable[[LayerCache, DsaMetadata, torch.Tensor | None], torch.Tensor | None] | None = None,
        indexer: Callable[
            [LayerCache, DsaMetadata, torch.Tensor | None, torch.Tensor, torch.Tensor | None], torch.Tensor
        ]
        | None = None,
    ) -> torch.Tensor:
        """Run one sliding-attention, CSA, or HCA layer.

        ``q``/``k``/``v`` here are the model-projected, RoPE-applied tensors the
        DeepseekV4 attention layer hands in; the backend only owns cache writes
        and the kernel dispatch.
        """
        metadata = get_forward_context().metadata
        compressed_metadata = getattr(metadata, "dsa_metadata", None)
        assert compressed_metadata is not None
        layer_id = layer.layer_id
        compress_ratio, mapping = self._cache_mappings[layer_id]
        sparse_meta = getattr(compressed_metadata, f"c{compress_ratio}_metadata")
        if sparse_meta is None:
            message = f"sparse metadata is missing for C{compress_ratio}"
            raise RuntimeError(message)
        layer_cache = self._kv_caches[layer_id]
        cmp_kv = layer_cache.key if compress_ratio > 1 else None
        cmp_slot = _get_layer_cache_tensor(compressed_metadata.slot_mappings, layer_id, mapping.cmp_cache_idx)
        cmp_block_table = _get_layer_cache_tensor(compressed_metadata.block_tables, layer_id, mapping.cmp_cache_idx)
        if cmp_kv is None or cmp_slot is None:
            compressor = None
        elif compressor is None:
            raise RuntimeError(f"C{compress_ratio} compressor is required")
        if compress_ratio != 4 or cmp_kv is None:
            indexer = None
        elif indexer is None:
            message = "CSA indexer is required for compressed_sparse_attention"
            raise RuntimeError(message)
        elif cmp_block_table is None:
            raise RuntimeError("missing index block table")
        use_workspace = compressed_metadata.uses_packed_queries and not metadata.is_chunked_prefill
        ori_kv = layer_cache.swa
        ori_slot = _get_layer_cache_tensor(compressed_metadata.slot_mappings, layer_id, mapping.ori_cache_idx)
        ori_block_table = _get_layer_cache_tensor(compressed_metadata.block_tables, layer_id, mapping.ori_cache_idx)
        cp_ctx = compressed_metadata.v4_cp_context
        if use_workspace:
            # A full prompt can overwrite its earlier tokens in the persistent SWA ring.
            if compressed_metadata.swa_workspace is None:
                dst_lens = compressed_metadata.kv_seq_lens_host_values if cp_ctx is None else cp_ctx.local_kv_seq_lens
                block_size = self.page_size
                block_counts = [(length + block_size - 1) // block_size for length in dst_lens]
                table_cols = max(
                    max(block_counts, default=0), ori_block_table.size(1) if ori_block_table is not None else 0
                )
                block_table: list[list[int]] = []
                slots: list[int] = []
                source_token_indices = None
                next_block = 1
                for (source_offset, end), dst_len, blocks in zip(
                    pairwise(compressed_metadata.q_cu_seq_lens_host_values), dst_lens, block_counts, strict=True
                ):
                    block_table.append(list(range(next_block, next_block + blocks)) + [0] * (table_cols - blocks))
                    copy_len = min(end - source_offset, dst_len)
                    dst_end = next_block * block_size + dst_len
                    slots.extend(range(dst_end - copy_len, dst_end))
                    if source_token_indices is None and cp_ctx is not None and source_offset + copy_len < end:
                        source_token_indices = list(range(source_offset))
                    if source_token_indices is not None:
                        source_token_indices.extend(range(source_offset, source_offset + copy_len))
                    next_block += blocks
                compressed_metadata.swa_workspace = (
                    k.new_zeros((next_block, block_size, *k.shape[1:])),
                    torch.tensor(block_table, dtype=torch.int32, device=k.device).view(len(dst_lens), table_cols),
                    torch.tensor(slots, dtype=torch.long, device=k.device),
                    torch.tensor(source_token_indices, dtype=torch.long, device=k.device)
                    if source_token_indices is not None
                    else None,
                )
            ori_kv_for_attn, ori_block_table_for_attn, workspace_slots, source_indices = (
                compressed_metadata.swa_workspace
            )
            values = k if source_indices is None else k.index_select(0, source_indices)
            scatter_by_slot(ori_kv_for_attn, workspace_slots, values)
        else:
            if ori_kv is not None and ori_slot is not None:
                scatter_by_slot(ori_kv, ori_slot, k)
            ori_kv_for_attn = ori_kv
            ori_block_table_for_attn = ori_block_table

        if compressor is not None:
            compressed = compressor(layer_cache, compressed_metadata, ori_block_table)
            scatter_by_slot(cmp_kv, cmp_slot, compressed)

        compress_topk_idxs = (
            indexer(layer_cache, compressed_metadata, ori_block_table, cast("torch.Tensor", cmp_block_table), cmp_slot)
            if indexer is not None
            else None
        )

        sinks = getattr(layer, "attn_sink", None) if getattr(layer, "attn_sink_loaded", False) else None
        if sinks is not None:
            sinks = sinks.to(q.device, dtype=torch.float32).contiguous()
        from xllm.python import kernels

        seq_q = compressed_metadata.q_cu_seq_lens
        seq_kv = compressed_metadata.kv_seq_lens
        if compress_ratio == 1 and compressed_metadata.ori_topk_length is not None:
            return kernels.sparse_flash_mla_swa(
                q,
                ori_kv_for_attn,
                ori_block_table_for_attn,
                seq_q,
                seq_kv,
                compressed_metadata.ori_sparse_indices,
                compressed_metadata.ori_topk_length,
                sinks,
                sparse_meta,
            )
        out = dsv4.sparse_attn_sharedkv(
            q=q,
            ori_kv=ori_kv_for_attn,
            cmp_kv=cmp_kv,
            cmp_sparse_indices=compress_topk_idxs,
            ori_block_table=ori_block_table_for_attn,
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=seq_q,
            cu_seqlens_ori_kv=compressed_metadata.precomputed_metadata_inputs[2],
            seqused_kv=seq_kv,
            sinks=sinks,
            metadata=sparse_meta,
            cmp_ratio=compress_ratio,
            sliding_window=self.sliding_window,
        )
        if use_workspace and ori_kv is not None and ori_slot is not None:
            scatter_by_slot(ori_kv, ori_slot, k)
        return out

    @property
    def page_size(self) -> int:
        if self._kv_caches and self._kv_caches[0].swa is not None and self._kv_caches[0].swa.dim() > 1:
            return self._kv_caches[0].swa.size(1)
        return self.group_infos[0].block_size

    # -- internals ----------------------------------------------------------

    def _build_precomputed_metadata(self, compressed_metadata: DsaMetadata) -> None:
        from xllm.python import kernels

        seq_q = compressed_metadata.q_cu_seq_lens
        seq_kv = compressed_metadata.kv_seq_lens
        cp = compressed_metadata.v4_cp_context
        query_offsets = cp.local_q_cu_seq_lens if cp is not None else compressed_metadata.q_cu_seq_lens_host_values
        max_q = max_query_length(query_offsets)
        max_kv = compressed_metadata.max_seq_len
        swa_cache = cast("torch.Tensor", self._kv_caches[0].swa)
        if (
            self._max_swa_kv_len is not None
            and self._layer_ratios == (1,)
            and not compressed_metadata.uses_packed_queries
            and seq_q.device.type == "npu"
            and max_q == 1
            and swa_cache.size(-1) == 512
            and kernels.supports_sparse_flash_mla_swa()
        ):
            (
                compressed_metadata.ori_sparse_indices,
                compressed_metadata.ori_topk_length,
                compressed_metadata.c1_metadata,
            ) = kernels.sparse_flash_mla_swa_metadata(
                seq_q,
                seq_kv,
                compressed_metadata.block_tables[0][0],
                max_kv,
                self.num_heads,
                page_size=swa_cache.size(1),
                max_swa_kv_len=self._max_swa_kv_len,
            )
            return
        empty_int32 = seq_kv.new_empty(0)
        cu_seqlens_ori_kv = seq_q if compressed_metadata.uses_packed_queries else None
        if cp is not None:
            cu_seqlens_ori_kv = dsv4.cp_kv_offsets(seq_kv, cp.local_kv_seq_lens)
        compressed_metadata.precomputed_metadata_inputs = (
            seq_q,
            seq_kv,
            cu_seqlens_ori_kv,
            empty_int32,
        )
        for ratio in self._layer_ratios:
            sparse_metadata = dsv4.sparse_attn_sharedkv_metadata(
                num_heads_q=self.num_heads,
                cache=swa_cache,
                empty=empty_int32,
                cu_seqlens_q=seq_q,
                cu_seqlens_ori_kv=cu_seqlens_ori_kv,
                seqused_kv=seq_kv,
                max_seqlen_q=max_q,
                max_seqlen_kv=max_kv,
                cmp_topk=self.index_topk if ratio == 4 else 0,
                cmp_ratio=ratio,
                sliding_window=self.sliding_window,
            )
            setattr(compressed_metadata, f"c{ratio}_metadata", sparse_metadata)
        if self._index_cache is None:
            return
        compressed_metadata.qli_metadata = dsa_indexer.quant_lightning_indexer_metadata(
            num_heads_q=max(self.index_n_heads, 1),
            key=self._index_cache,
            q_cu_seq_lens=seq_q,
            kv_seq_lens=seq_kv,
            max_seqlen_q=max(max_q, 1),
            max_seqlen_k=max(max_kv, 1),
            sparse_count=self.index_topk,
            cmp_ratio=4,
        )

    def _move_metadata_to_device(self, compressed_metadata: DsaMetadata, captured: DsaMetadata | None) -> None:
        fields = {name: tensor for name in _PACKED_FIELDS if (tensor := getattr(compressed_metadata, name)) is not None}
        layers = compressed_metadata.block_tables + compressed_metadata.slot_mappings
        tensors = dict.fromkeys(fields.values())
        tensors.update(dict.fromkeys(tensor for layer in layers for tensor in layer))
        device_tensors = {}
        offsets: dict[torch.Tensor, int] = {}
        size = 0
        alignment = 16  # Keep 64-byte alignment between int32 tensor views.
        pack = self.device.type == "npu"
        for tensor in tensors:
            if pack and tensor.device.type == "cpu" and tensor.dtype == torch.int32 and tensor.numel():
                size = (size + alignment - 1) // alignment * alignment
                offsets[tensor] = size
                size += tensor.numel()
            else:
                device_tensors[tensor] = tensor.to(self.device)

        if offsets:
            packed = torch.empty(size, dtype=torch.int32, pin_memory=True)
            for tensor, offset in offsets.items():
                packed[offset : offset + tensor.numel()].copy_(tensor.reshape(-1))
            layout = tuple(tensor.shape for tensor in offsets)
            if (
                captured is not None
                and captured.packed_metadata_layout == layout
                and captured.packed_metadata_buffer is not None
            ):
                device_buffer = captured.packed_metadata_buffer
                device_buffer.copy_(packed, non_blocking=True)
                captured.packed_metadata_host_buffer = packed
            else:
                device_buffer = packed.to(self.device)
            compressed_metadata.packed_metadata_buffer = device_buffer
            compressed_metadata.packed_metadata_layout = layout
            for tensor, offset in offsets.items():
                device_tensors[tensor] = device_buffer[offset : offset + tensor.numel()].view(tensor.shape)

        for name, tensor in fields.items():
            setattr(compressed_metadata, name, device_tensors[tensor])
        for name in ("block_tables", "slot_mappings"):
            setattr(
                compressed_metadata,
                name,
                [[device_tensors[tensor] for tensor in layer] for layer in getattr(compressed_metadata, name)],
            )


def _get_layer_cache_tensor(
    layer_tensors: list[list[torch.Tensor]],
    layer_id: int,
    cache_idx: int,
) -> torch.Tensor | None:
    """Python port of ``get_layer_cache_tensor`` (deepseek_sparse_attention.cpp:80)."""
    if layer_id < 0 or layer_id >= len(layer_tensors) or cache_idx < 0 or cache_idx >= len(layer_tensors[layer_id]):
        return None
    return layer_tensors[layer_id][cache_idx]


def scatter_by_slot(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    value: torch.Tensor | None,
) -> None:
    """Python port of ``scatter_by_slot`` (deepseek_sparse_attention.cpp:200).

    Writes ``value`` rows into the paged ``cache`` at the physical slots given by
    ``slot_mapping`` (= block_id * block_size + offset).
    """
    if value is None or value.numel() == 0 or cache.numel() == 0 or slot_mapping.numel() == 0:
        return
    value_2d = value.reshape(-1, value.size(-1))
    cache_2d = cache.view(-1, value_2d.size(1))
    slots = slot_mapping.reshape(-1).to(device=cache.device)
    update_rows = min(slots.size(0), value_2d.size(0))
    slots = slots[:update_rows]
    updates = value_2d[:update_rows]
    if cache.device.type == "npu":
        from xllm.python import kernels

        kernels.scatter_nd_update(cache_2d, slots.view(-1, 1), updates.to(cache.dtype))
        return
    valid = slots >= 0
    cache_2d.index_copy_(0, slots[valid].long(), updates[valid].to(cache.dtype))
