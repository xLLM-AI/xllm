# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""NPU MLA backend that shards decode KV across the DCP group."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch.distributed import ProcessGroup

from xllm.python.attention.backend import (
    AttentionMetadata,
    LayerCache,
    MlaPreprocessContext,
    has_rope_dim,
)
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.attention.npu_paged_attention import (
    NpuPagedAttentionBackend,
    _PreparedMlaAttention,
    write_mla_paged_cache,
)
from xllm.python.layers.sfa_dcp import (
    AscendSFADCPImpl,
    DCPContext,
)
from xllm.python.model_executor.cp_utils import cp_gather_kv
from xllm.python.model_executor.forward_context import (
    copy_into_execution_buffer,
    get_forward_context,
)

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention


class SfaDcpAttentionBackend(NpuPagedAttentionBackend):
    def __init__(
        self,
        layer: Attention,
        device: torch.device,
        dtype: torch.dtype,
        dcp_group: ProcessGroup,
    ) -> None:
        super().__init__(layer, device, dtype, is_mla=True)
        self._dcp_group = dcp_group
        self._index_topk = int(getattr(getattr(layer, "cfg", None), "index_topk", 2048))
        self._kv_layout: KVShardLayout | None = None
        self._impl: AscendSFADCPImpl | None = None
        self._expanded_indexer_block_table: torch.Tensor | None = None
        self._sfa_metadata: DCPContext | None = None

    @property
    def logical_page_size(self) -> int:
        return self.page_size * self._dcp_group.size()

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        super().bind_kv_caches(kv_caches)
        self._kv_layout = KVShardLayout(
            self.page_size,
            self._dcp_group.size(),
            self._dcp_group.rank(),
        )
        self._impl = AscendSFADCPImpl(
            self._dcp_group,
            scale=self.scale,
            index_topk=self._index_topk,
            layout=self._kv_layout,
            device=self.device,
        )

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        self._prepare(metadata, graph_mode=graph_mode)
        self._sfa_metadata = None
        if self._kv_layout is None or self._impl is None:
            return
        source = self._metadata
        assert source is not None
        slot_mapping = source.slot_mapping
        kv_seq_lens = self._mla_kv_seq_lens
        block_table = self._block_table_i32
        if block_table is None:
            raise RuntimeError("SFA DCP requires a block table.")
        if kv_seq_lens is None:
            raise RuntimeError("SFA DCP requires kv_seq_lens.")

        local_slots = self._kv_layout.localize_slots(slot_mapping)
        if graph_mode:
            local_slots = copy_into_execution_buffer(
                ("DCP_LOCAL_SLOTS", tuple(local_slots.shape)),
                local_slots,
            )

        # ACL graph padded lanes keep logical block 0 and kv_seq_len=1 so
        # sparse MLA tiling stays valid. Expanding that row yields pages
        # 0..dcp_size-1. Do not rewrite those pages to -1: LightningIndexer
        # treats -1 as a huge page id and MTE-OOB.
        expanded = self._kv_layout.expand_indexer_block_table(block_table)
        if graph_mode:
            expanded = copy_into_execution_buffer(
                ("DCP_INDEXER_BT", tuple(expanded.shape)),
                expanded,
            )
        self._expanded_indexer_block_table = expanded

        seq_lens = kv_seq_lens[: block_table.size(0)]
        if not graph_mode and (metadata.is_prefill or metadata.is_chunked_prefill):
            ids, table = self._impl.compact_kv_gather_metadata(block_table, seq_lens)
            self._sfa_metadata = DCPContext(local_slots, table, kv_seq_lens, ids)
            return
        local_seq_lens = self._kv_layout.local_seq_lens(seq_lens)
        if graph_mode:
            local_seq_lens = copy_into_execution_buffer(
                ("DCP_LOCAL_SEQ", tuple(local_seq_lens.shape)),
                local_seq_lens,
            )

        self._sfa_metadata = DCPContext(local_slots, block_table, local_seq_lens)

    def prepare_graph_replay(self, metadata: AttentionMetadata) -> None:
        prepared = getattr(metadata, "prepared_attention_state", None)
        if not isinstance(prepared, _PreparedMlaAttention):
            # Ordinary graphs must refresh the DCP-derived persistent buffers.
            # Prepared graphs capture these transforms and reuse their buffers below.
            self.prepare(metadata, graph_mode=True)
            return
        execution_state = get_forward_context().execution_state
        if execution_state is None:
            raise RuntimeError("prepared DCP graph replay requires an execution state")
        buffers = execution_state.persistent_buffers
        num_reqs, block_count = prepared.block_table.shape
        local_slots = buffers.get(("DCP_LOCAL_SLOTS", tuple(prepared.slot_mapping.shape)))
        local_seq_lens = buffers.get(("DCP_LOCAL_SEQ", (num_reqs,)))
        expanded_block_table = buffers.get(("DCP_INDEXER_BT", (num_reqs, block_count * self._dcp_group.size())))
        if local_slots is None or local_seq_lens is None or expanded_block_table is None:
            raise RuntimeError("prepared DCP graph replay requires captured metadata buffers")

        # The prepared parent branch only installs Host state and final views.
        # Captured Device operators refresh these entry-owned DCP buffers from
        # the live Slot inputs during replay; do not enqueue the same work here.
        super().prepare(metadata, graph_mode=True)
        self._expanded_indexer_block_table = expanded_block_table
        self._sfa_metadata = DCPContext(
            cast("torch.Tensor", local_slots), prepared.block_table, cast("torch.Tensor", local_seq_lens)
        )

    @property
    def _dcp_context(self) -> DCPContext:
        if self._sfa_metadata is None:
            raise RuntimeError("SFA DCP requires prepare()")
        return self._sfa_metadata

    def mla_preprocess_context(self, layer: Attention) -> MlaPreprocessContext | None:
        context = super().mla_preprocess_context(layer)
        if context is None:
            return None
        # Latent KV is sharded; the index cache still uses global logical slots.
        return replace(context, slot_mapping=self._dcp_context.slot_mapping)

    def indexer_block_table(self) -> torch.Tensor:
        if self._expanded_indexer_block_table is not None:
            return self._expanded_indexer_block_table
        return super().indexer_block_table()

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
        """Run sparse MLA, optionally reusing cache data prepared by the fused path."""
        if topk is None:
            raise NotImplementedError("dense MLA (topk=None) is not supported on SfaDcpAttentionBackend")
        if self._impl is None:
            raise RuntimeError("SFA DCP backend requires bind_kv_caches before execute_mla")
        attn_metadata = self._dcp_context
        if attn_metadata.kv_gather_block_ids is None and topk.size(-1) < self._index_topk:
            raise RuntimeError("sparse indices are narrower than the configured index_topk")
        if self._mla_q_cu_seq_lens is None:
            raise RuntimeError("SFA DCP execute_mla requires MLA sequence lengths from prepare()")
        ctx = get_forward_context()
        layer_cache = ctx.layer_caches[layer.layer_id]
        nope_cache, rope_cache = layer_cache.key, layer_cache.value
        if nope_cache is None:
            raise RuntimeError(f"MLA latent cache is missing for layer {layer.layer_id}")
        # Validate the rope story before touching any cache: query and KV decide
        # "NoPE?" independently, so a mixed state must not reach the SFA kernel.
        if has_rope_dim(q_pe) != has_rope_dim(rope_cache):
            raise RuntimeError(
                f"MLA rope cache and query disagree on layer {layer.layer_id}: "
                f"query rope dim={0 if q_pe is None else q_pe.shape[-1]}, "
                f"cache rope dim={0 if rope_cache is None else rope_cache.shape[-1]}"
            )

        cp_context = ctx.cp_context
        if cp_context is not None:
            if cache_is_preprocessed:
                raise RuntimeError("CP prefill requires unfused MLA cache inputs")
            if attn_metadata.kv_gather_block_ids is None:
                raise RuntimeError("CP prefill requires DCP KV gather metadata")
        if not cache_is_preprocessed:
            if k_latent_3d is None:
                raise RuntimeError("SFA DCP requires K tensors unless MLA preprocessing wrote the cache")
            if cp_context is not None:
                # Restore global token order before each owner writes its slots.
                k_latent_3d = cp_gather_kv(k_latent_3d, cp_context).contiguous()
                k_pe_3d = cp_gather_kv(k_pe_3d, cp_context).contiguous() if k_pe_3d is not None else None
            write_mla_paged_cache(
                attn_metadata.slot_mapping,
                k_latent_3d,
                k_pe_3d,
                nope_cache,
                rope_cache,
            )

        block_ids = attn_metadata.kv_gather_block_ids
        kv_gather = self._impl.start_gather(nope_cache, rope_cache, block_ids) if block_ids is not None else None
        block_table = attn_metadata.block_table
        query = q_latent
        q_offsets, kv_lengths = self._mla_q_cu_seq_lens, attn_metadata.kv_seq_lens
        if cp_context is not None:
            rows = cp_context.query_index
            query = q_latent.index_select(0, rows)
            q_pe = q_pe.index_select(0, rows) if q_pe is not None else None
            topk = topk.index_select(0, rows)
            block_table = self._segment_block_table(block_table, cp_context)
            q_offsets, kv_lengths = cp_context.q_cu_seqlens_tensor, cp_context.segment_kv_seq_lens_tensor
        output = self._impl.execute(
            query, q_pe, (nope_cache, rope_cache), topk, block_table, q_offsets, kv_lengths, kv_gather
        )
        if cp_context is None:
            return output
        return torch.zeros_like(q_latent).index_copy_(0, cp_context.query_index, output)
