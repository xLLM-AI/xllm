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

"""DeepSeek-V4 DSA metadata construction (faithful Python port of the C++
``DSAMetadataBuilder`` in ``core/layers/common/dsa_metadata_builder.cpp``).

This is the Python-path counterpart of the C++ ``build_dsa_fields`` step: it
turns the framework-allocated ``multi_block_tables`` (per-manager block tables,
exposed through ``AttentionMetadataView``) plus the per-layer
``caches_info`` / ``group_infos`` (built from layer ratios, exported tables and the physical
block size) into the per-layer ``block_tables`` / ``slot_mappings`` the
DSA attention kernel consumes, along with the c4/c128 compressed positions,
sequence-length metadata.

The C++ model forward builds this inside ``DeepseekV4ModelImpl``; under
``--model_impl python`` the C++ forward never runs, so the Python DSA attention
backend builds it here from the same inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
    from xllm.python.model_executor.v4_cp_context import DeepseekV4CpContext

# ---------------------------------------------------------------------------
# Cache-type enum (mirrors ``DSACacheType`` in dsa_metadata.h).
# ---------------------------------------------------------------------------
DSA_CACHE_TOKEN = 0
DSA_CACHE_SLIDING_WINDOW = 2

READ_TABLE_LAYOUT_RIGHT_ALIGNED = "right_aligned"
READ_TABLE_LAYOUT_RING = "ring"


@dataclass
class DSACacheInfo:
    """Per-cache descriptor: which group it belongs to and its own shape."""

    group_id: int
    cache_type: int
    ratio: int
    block_size: int


@dataclass
class DSAGroupInfo:
    """Per-group descriptor: one block-manager pool."""

    cache_type: int
    ratio: int
    block_size: int


@dataclass
class DsaMetadata:
    """Per-forward DSA metadata, shared across all layers of one model."""

    # Sequence lengths (host, int32).
    seq_lens: torch.Tensor
    seq_lens_q: torch.Tensor
    seq_lens_kv_host: list[int] = field(default_factory=list[int], init=False)
    seq_lens_q_host: list[int] = field(default_factory=list[int], init=False)
    actual_seq_lengths_kv: torch.Tensor
    actual_seq_lengths_query: torch.Tensor
    kv_cu_seq_lens: torch.Tensor
    max_seq_len: int

    start_pos: torch.Tensor
    compressed_positions: dict[int, torch.Tensor] = field(default_factory=dict[int, torch.Tensor])

    c4_cos: torch.Tensor | None = None
    c4_sin: torch.Tensor | None = None
    c128_cos: torch.Tensor | None = None
    c128_sin: torch.Tensor | None = None
    input_rope_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    inverse_input_sin_by_ratio: dict[int, torch.Tensor] = field(default_factory=dict[int, torch.Tensor])

    # block_tables / slot_mappings: [n_layers][n_caches_per_layer]; caches in the
    # same group share the same underlying tensor (no copy).
    block_tables: list[list[torch.Tensor]] = field(default_factory=list)
    slot_mappings: list[list[torch.Tensor]] = field(default_factory=list)

    # Precomputed AICPU tiling metadata (filled by the backend, not the builder).
    c1_metadata: torch.Tensor | None = None
    c4_metadata: torch.Tensor | None = None
    c128_metadata: torch.Tensor | None = None
    qli_metadata: torch.Tensor | None = None
    ori_sparse_indices: torch.Tensor | None = None
    ori_topk_length: torch.Tensor | None = None

    # Keep AICPU metadata-builder inputs alive until all asynchronously
    # enqueued kernels (and, for ACL graph, the captured graph entry) are done.
    # C++ gets this lifetime from the owning DSAMetadata fields; Python creates
    # additional empty optional tensors and device copies while precomputing.
    precomputed_metadata_inputs: tuple[torch.Tensor, ...] = ()

    # Owns the NPU storage for request-shaped metadata packed in prepare().
    # Tensor fields above may be views into this buffer, matching C++
    # DSAMetadata::packed_metadata_buffer.
    packed_metadata_buffer: torch.Tensor | None = None
    # Retains the pinned source for the replay metadata H2D copy.
    packed_metadata_host_buffer: torch.Tensor | None = None
    packed_metadata_layout: tuple[torch.Size, ...] = ()

    is_acl_graph: bool = False

    graph_token_capacity: int = 0
    # Prepared V4.1 metadata keeps each token-cache slot aligned with its
    # query row, using -1 for queries that do not commit a compressed row.
    query_aligned_token_slots: bool = False

    # V4.1 prefill replay may leave older SWA positions unmaterialized.
    swa_history_floors: tuple[int, ...] = ()
    compressed_write_floors: tuple[int, ...] = ()

    swa_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

    # Per-forward DeepSeek-V4 context-parallel state. This is the Python
    # counterpart of DSAMetadata::v4_cp_context; it is populated only for
    # prefill when cp_size > 1 and must never survive into a later forward.
    v4_cp_context: DeepseekV4CpContext | None = None


def build_cache_specs(
    compress_ratios: Sequence[int],
    block_size: int,
    n_layers: int,
    history_ratios: Sequence[int] | None = None,
) -> tuple[list[list[DSACacheInfo]], list[DSAGroupInfo]]:
    """Map local layers to the SWA and compressed tables exported by the batch."""
    swa = (DSA_CACHE_SLIDING_WINDOW, 1, block_size)
    groups: dict[tuple[int, int, int], int] = {swa: 0}
    if history_ratios is None:
        history_ratios = [ratio for ratio in (4, 128) if ratio in compress_ratios[:n_layers]]
    elif list(history_ratios) != [ratio for ratio in (4, 128) if ratio in history_ratios]:
        # An MTP draft may inherit additional history tables from the target.
        raise ValueError(f"invalid DeepSeek-V4 history table order: {history_ratios}")
    for ratio in history_ratios:
        groups[(DSA_CACHE_TOKEN, ratio, block_size)] = len(groups)

    caches_info: list[list[DSACacheInfo]] = []
    for layer_id in range(n_layers):
        cr = max(compress_ratios[layer_id], 1) if layer_id < len(compress_ratios) else 1

        if cr == 1:
            entries = [swa]
        elif cr in (4, 128):
            token = (DSA_CACHE_TOKEN, cr, block_size)
            if token not in groups:
                raise ValueError(f"missing C{cr} block table for layer {layer_id}")
            # C4 also stores the index and indexer scale in its history table.
            entries = [token, token, *([swa] * 5), token] if cr == 4 else [token, swa, swa, swa]
        else:
            message = f"unsupported DeepSeek-V4 compression ratio for layer {layer_id}: {cr}"
            raise ValueError(message)

        caches_info.append([DSACacheInfo(groups[group_key], *group_key) for group_key in entries])

    return caches_info, [DSAGroupInfo(*group_key) for group_key in groups]


def last_ring_writes(
    slots: torch.Tensor, values: torch.Tensor, *, slot_capacity: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    slots = slots.reshape(-1)
    if slots.numel() != values.size(0):
        raise ValueError("cache slot and value row counts must match")
    if slots.numel() <= 1:
        keep = slots >= 0
        return slots[keep], values[keep]
    # NPU integer sorting falls back to AI CPU; these slots, including -1, are exact in FP32.
    sort_slots = slots
    if slots.device.type == "npu" and slot_capacity is not None and 0 < slot_capacity <= 2**24:
        sort_slots = slots.to(torch.float32)
    order = torch.argsort(sort_slots, stable=True)
    sorted_slots = slots[order]
    keep = sorted_slots >= 0
    keep[:-1] &= sorted_slots[:-1] != sorted_slots[1:]
    rows = order[keep]
    return slots[rows], values[rows]


def decoder_swa_start_layer(config: dict[str, Any], kv_source_layer_ids: Sequence[int]) -> int | None:
    # Native layouts explicitly export None for a single window. Only standalone
    # Python configs need to infer the replay boundary from the last KV source.
    if "decoder_swa_start_layer" in config:
        return config["decoder_swa_start_layer"]
    if config.get("enable_swa_bounded_replay"):
        return max(kv_source_layer_ids, default=None)
    return None


def build_deepseek_v41_cache_config(
    compress_ratios: Sequence[int],
    kv_source_layer_ids: Sequence[int],
    sliding_window: int,
    n_layers: int,
    decoder_swa_start_layer: int | None = None,
    history_ratios: Sequence[int] | None = None,
) -> tuple[list[list[DSACacheInfo]], list[DSAGroupInfo]]:
    base_block_size = 128
    swa = (DSA_CACHE_SLIDING_WINDOW, 1, sliding_window)
    groups: dict[tuple[int, int, int], int] = {swa: 0}
    source_ratios: dict[int, int] = {}
    for source in set(map(int, kv_source_layer_ids)):
        if not 0 <= source < n_layers:
            raise ValueError(f"kv source layer {source} is outside the model's {n_layers} layers")
        ratio = int(compress_ratios[source]) if source < len(compress_ratios) else 0
        if ratio not in (1, 2):
            raise ValueError(f"unsupported DeepSeek-V4.1 compression ratio for kv source layer {source}: {ratio}")
        source_ratios[source] = ratio
    expected_ratios = sorted(set(source_ratios.values()))
    if history_ratios is None:
        history_ratios = expected_ratios
    elif list(history_ratios) != expected_ratios:
        raise ValueError(f"expected DeepSeek-V4.1 history tables {expected_ratios}, got {history_ratios}")
    for ratio in history_ratios:
        groups[(DSA_CACHE_TOKEN, ratio, base_block_size)] = len(groups)

    group_infos = [DSAGroupInfo(*key) for key in groups]
    decoder_swa_group = len(group_infos)
    if decoder_swa_start_layer is not None:
        if not 0 <= decoder_swa_start_layer < n_layers:
            raise ValueError(
                f"decoder SWA start layer {decoder_swa_start_layer} is outside the model's {n_layers} layers"
            )
        group_infos.append(DSAGroupInfo(*swa))

    caches_info: list[list[DSACacheInfo]] = []
    for layer_id in range(n_layers):
        if source_ratio := source_ratios.get(layer_id):
            token = (DSA_CACHE_TOKEN, source_ratio, base_block_size)
            entries = [token, token, swa]
            if source_ratio > 1:
                entries.extend((swa, swa))
        else:
            entries = [swa]
        swa_group = (
            decoder_swa_group
            if decoder_swa_start_layer is not None and layer_id >= decoder_swa_start_layer
            else groups[swa]
        )
        caches_info.append([DSACacheInfo(swa_group if key == swa else groups[key], *key) for key in entries])
    return caches_info, group_infos


class DsaMetadataBuilder:
    """Faithful Python port of ``DSAMetadataBuilder`` (dsa_metadata_builder.cpp).

    Construct once per model (with the static ``caches_info`` / ``group_infos``),
    then call :meth:`build` every forward to expand the per-manager block tables
    into per-layer ``block_tables`` / ``slot_mappings``.
    """

    def __init__(
        self,
        caches_info: list[list[DSACacheInfo]],
        group_infos: list[DSAGroupInfo],
        read_table_layout: str = READ_TABLE_LAYOUT_RIGHT_ALIGNED,
        *,
        preserve_query_padding: bool = False,
    ) -> None:
        if read_table_layout not in (READ_TABLE_LAYOUT_RIGHT_ALIGNED, READ_TABLE_LAYOUT_RING):
            raise ValueError(
                f"unknown SWA read-table layout: {read_table_layout!r} "
                f"(expected {READ_TABLE_LAYOUT_RIGHT_ALIGNED!r} or {READ_TABLE_LAYOUT_RING!r})"
            )
        for group in group_infos:
            if group.cache_type not in (DSA_CACHE_TOKEN, DSA_CACHE_SLIDING_WINDOW):
                raise ValueError(f"unsupported DSA cache group type: {group.cache_type}")
        self.caches_info = caches_info
        self.group_infos = group_infos
        self._rope_ratios = tuple(
            dict.fromkeys(
                info.ratio
                for caches in caches_info
                for info in caches
                if info.cache_type == DSA_CACHE_TOKEN and info.ratio in (4, 128)
            )
        )
        # DSV4 readers expect right alignment; V4.1 readers require absolute ring columns.
        self.read_table_layout = read_table_layout
        self.preserve_query_padding = preserve_query_padding

    # -- public API ---------------------------------------------------------

    def build(
        self,
        multi_block_tables: Sequence[torch.Tensor],
        kv_seq_lens: Sequence[int],
        q_cu_seq_lens: Sequence[int],
        positions: torch.Tensor,
        new_cache_slots: Sequence[int] | None = None,
        enable_graph: bool = False,
        graph_block_table_capacity_cols: int = 0,
        max_seq_len: int = 0,
    ) -> DsaMetadata:
        batch_size = len(kv_seq_lens)
        if len(q_cu_seq_lens) != batch_size + 1:
            raise ValueError("DSA requires one query offset per KV row plus the leading zero")
        q_lens = [end - start for start, end in pairwise(q_cu_seq_lens)]

        active = multi_block_tables if self.caches_info else ()
        manager_num = len(active)
        if manager_num > len(self.group_infos):
            raise ValueError(f"manager count {manager_num} exceeds group count {len(self.group_infos)}")
        for manager_id, block_table in enumerate(active):
            if block_table.dim() != 2:
                raise ValueError(f"DSA block table for manager {manager_id} must be 2-D")
            if enable_graph and 0 < graph_block_table_capacity_cols < block_table.size(1):
                raise ValueError(
                    "ACL graph block table exceeds bucket capacity: "
                    f"manager {manager_id} requires {block_table.size(1)} "
                    f"columns, capacity is {graph_block_table_capacity_cols}"
                )
        if batch_size == 1 and len(active) == 1 and 1 < active[0].size(0) <= len(self.group_infos):
            active = torch.split(active[0].contiguous(), 1)
            manager_num = len(active)

        position_count = positions.numel()
        compressed_positions: dict[int, torch.Tensor] = {}
        if position_count:
            for ratio in self._rope_ratios:
                target = min(position_count, position_count // ratio + batch_size)
                compressed: list[int] = []
                for kv_len, q_len in zip(kv_seq_lens, q_lens, strict=False):
                    start = (max(kv_len - q_len, 0) // ratio) * ratio
                    compressed.extend(range(start, kv_len - ratio + 1, ratio))
                if enable_graph and len(compressed) > target:
                    message = "DSA compressed RoPE positions exceed the graph token capacity"
                    raise ValueError(message)
                del compressed[target:]
                compressed.extend([0] * (target - len(compressed)))
                compressed_positions[ratio] = torch.tensor(compressed, dtype=positions.dtype)

        kv = torch.tensor(kv_seq_lens, dtype=torch.int32, device="cpu")
        q = torch.tensor(q_lens, dtype=torch.int32, device="cpu")
        zero = q.new_zeros(1)
        dsa = DsaMetadata(
            seq_lens=kv,
            seq_lens_q=q,
            actual_seq_lengths_kv=kv,
            actual_seq_lengths_query=torch.tensor(q_cu_seq_lens, dtype=torch.int32, device="cpu"),
            kv_cu_seq_lens=torch.cat((zero, kv.cumsum(0, dtype=torch.int32))),
            max_seq_len=max(max_seq_len, max(kv_seq_lens, default=0)),
            start_pos=kv - q,
            compressed_positions=compressed_positions,
            is_acl_graph=enable_graph,
        )
        dsa.seq_lens_q_host = q_lens
        dsa.seq_lens_kv_host = list(kv_seq_lens)

        if not active:
            return dsa

        graph_slot_capacity = position_count if enable_graph else 0
        groups: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block_table, group in zip(active, self.group_infos, strict=False):
            if group.cache_type == DSA_CACHE_TOKEN:
                table_and_slots = self._process_token_group(
                    block_table,
                    group.ratio,
                    group.block_size,
                    kv_seq_lens,
                    q_lens,
                    graph_slot_capacity,
                    graph_block_table_capacity_cols,
                )
            else:
                table_and_slots = self._process_swa_group(
                    block_table,
                    group.block_size,
                    kv_seq_lens,
                    q_lens,
                    graph_slot_capacity,
                    graph_block_table_capacity_cols,
                    new_cache_slots if not groups else None,
                )
            groups.append(table_and_slots)
        for caches in self.caches_info:
            block_tables: list[torch.Tensor] = []
            slot_mappings: list[torch.Tensor] = []
            for cache in caches:
                if cache.group_id < manager_num:
                    table, slots = groups[cache.group_id]
                else:
                    table, slots = torch.empty(0), torch.empty(0)
                block_tables.append(table)
                slot_mappings.append(slots)
            dsa.block_tables.append(block_tables)
            dsa.slot_mappings.append(slot_mappings)
        return dsa

    @staticmethod
    def _append_page_slots(
        slots: list[int],
        table: torch.Tensor,
        seq: int,
        start: int,
        end: int,
        block_size: int,
        *,
        ring: bool,
    ) -> None:
        """Expand contiguous rows of each physical page with a single page lookup."""
        columns = table.size(1)
        if seq >= table.size(0) or columns == 0:
            slots.extend([-1] * (end - start))
            return
        while start < end:
            column, offset = divmod(start, block_size)
            if ring:
                column %= columns
            elif column >= columns:
                slots.extend([-1] * (end - start))
                return
            count = min(block_size - offset, end - start)
            page = int(table[seq, column].item())
            if page < 0:
                slots.extend([-1] * count)
            else:
                first = page * block_size + offset
                slots.extend(range(first, first + count))
            start += count

    # -- TOKEN group (process_token_group, cpp:364-464) --------------------
    # Commits only the compressed rows crossed by the current forward step.

    def _process_token_group(
        self,
        raw_bt: torch.Tensor,
        ratio: int,
        block_size: int,
        ctx_lens: Sequence[int],
        q_lens: Sequence[int],
        graph_slot_capacity: int,
        graph_block_table_capacity_cols: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, cols = raw_bt.shape
        slots: list[int] = []
        for seq, (ctx_len, q_len) in enumerate(zip(ctx_lens, q_lens, strict=False)):
            prev_ctx_len = ctx_len - max(0, min(q_len, ctx_len))
            self._append_page_slots(slots, raw_bt, seq, prev_ctx_len // ratio, ctx_len // ratio, block_size, ring=False)
        slots.extend([-1] * (graph_slot_capacity - len(slots)))
        out_slots = torch.tensor(slots, dtype=torch.int32, device=raw_bt.device)

        if graph_slot_capacity and graph_block_table_capacity_cols > 0:
            batch_size = len(ctx_lens)
            out_bt = torch.full(
                (batch_size, graph_block_table_capacity_cols), -1, dtype=torch.int32, device=raw_bt.device
            )
            request_count = min(batch_size, rows)
            out_bt[:request_count, :cols] = raw_bt[:request_count]
            return out_bt, out_slots
        return raw_bt, out_slots

    # -- SWA group (process_swa_group, cpp:466-572) ------------------------
    # Writes only the current forward's query tokens, ring-indexed by position.

    def _process_swa_group(
        self,
        raw_bt: torch.Tensor,
        block_size: int,
        ctx_lens: Sequence[int],
        q_lens: Sequence[int],
        graph_slot_capacity: int,
        graph_block_table_capacity_cols: int,
        new_cache_slots: Sequence[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(ctx_lens)
        query_total_tokens = 0
        valid_total_tokens = 0
        for seq in range(batch_size):
            q_len = max(0, int(q_lens[seq]))
            valid_q_len = min(q_len, max(0, int(ctx_lens[seq])))
            query_total_tokens += q_len if self.preserve_query_padding else valid_q_len
            valid_total_tokens += valid_q_len

        out_slot_rows = max(graph_slot_capacity, query_total_tokens)
        input_batch_size, semantic_cols = raw_bt.shape

        if (
            new_cache_slots is not None
            and len(new_cache_slots) == query_total_tokens
            and valid_total_tokens == query_total_tokens
        ):
            slots_list = list(new_cache_slots)
        else:
            slots_list = []
            for seq in range(batch_size):
                ctx_len = int(ctx_lens[seq])
                q_len = max(0, int(q_lens[seq]))
                valid_q_len = min(q_len, max(0, ctx_len))
                self._append_page_slots(slots_list, raw_bt, seq, ctx_len - valid_q_len, ctx_len, block_size, ring=True)
                if self.preserve_query_padding:
                    slots_list.extend([-1] * (q_len - valid_q_len))
        slots_list.extend([-1] * (out_slot_rows - len(slots_list)))
        out_slots = torch.tensor(slots_list, dtype=torch.int32, device=raw_bt.device)

        # V4.1 indexes absolute ring columns; V4 retains right-aligned history.
        dst_lens = [(max(int(ctx_lens[s]), 0) + block_size - 1) // block_size for s in range(batch_size)]
        max_dst_len = max(max(dst_lens, default=0), semantic_cols)
        if graph_slot_capacity > 0 and graph_block_table_capacity_cols > 0:
            max_dst_len = max(max_dst_len, graph_block_table_capacity_cols)
        new_bt = torch.full(
            (batch_size, max_dst_len),
            -1,
            dtype=torch.int32,
            device=raw_bt.device,
        )
        active_batch_size = min(batch_size, input_batch_size)
        if self.read_table_layout == READ_TABLE_LAYOUT_RING:
            if active_batch_size and semantic_cols:
                cols = torch.arange(max_dst_len, device=raw_bt.device) % semantic_cols
                new_bt[:active_batch_size] = raw_bt[:active_batch_size, cols]
        elif semantic_cols:
            for s in range(active_batch_size):
                end = dst_lens[s]
                retained = min(semantic_cols, end)
                if not retained:
                    continue
                start = end - retained
                physical = start % semantic_cols
                first = min(retained, semantic_cols - physical)
                new_bt[s, start : start + first] = raw_bt[s, physical : physical + first]
                if first < retained:
                    new_bt[s, start + first : end] = raw_bt[s, : retained - first]
        return new_bt, out_slots
