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

from typing import TYPE_CHECKING, cast

import torch
from torch.distributed import ProcessGroup

from xllm.python.attention.backend import (
    AttentionMetadata,
    LayerCache,
    has_rope_dim,
)
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.attention.npu_paged_attention import (
    NpuPagedAttentionBackend,
    write_mla_paged_cache,
)
from xllm.python.kernels_npu.attention import PreparedMlaAttention
from xllm.python.layers.sfa_dcp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadataBuilder,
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
        *,
        index_topk: int,
    ) -> None:
        super().__init__(layer, is_mla=True, device=device, dtype=dtype)
        self._dcp_group = dcp_group
        self._index_topk = index_topk
        self._kv_layout: KVShardLayout | None = None
        self._impl: AscendSFADCPImpl | None = None
        self._builder: AscendSFADCPMetadataBuilder | None = None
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
        )
        self._builder = AscendSFADCPMetadataBuilder(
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
        if self._kv_layout is None or self._builder is None:
            return
        prepared = getattr(metadata, "prepared_attention_state", None)
        slot_mapping = prepared.slot_mapping if isinstance(prepared, PreparedMlaAttention) else metadata.slot_mapping
        kv_seq_lens = self._mla_actual_seq_kv
        block_table = self._block_table_i32
        if block_table is None:
            raise RuntimeError("SFA DCP requires a block table.")
        if kv_seq_lens is None:
            raise RuntimeError("SFA DCP requires kv_seq_lens.")

        if graph_mode and isinstance(prepared, PreparedMlaAttention):
            self._mla_max_seqlen_k = block_table.shape[1] * self.logical_page_size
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

        num_reqs = block_table.shape[0]
        if self._mla_preprocess_slots is not None:
            self._mla_preprocess_slots = local_slots
        self._sfa_metadata = self._builder.build(
            local_slots,
            block_table,
            kv_seq_lens[:num_reqs],
            graph_mode=graph_mode,
            gather_kv=not graph_mode and self._mla_preprocess_slots is None,
        )

    def prepare_graph_replay(self, metadata: AttentionMetadata) -> None:
        prepared = getattr(metadata, "prepared_attention_state", None)
        if not isinstance(prepared, PreparedMlaAttention):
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
        self._mla_max_seqlen_k = block_count * self.logical_page_size
        self._mla_preprocess_slots = cast("torch.Tensor", local_slots)
        self._expanded_indexer_block_table = expanded_block_table
        self._sfa_metadata = DCPContext(
            slot_mapping=self._mla_preprocess_slots,
            block_table=prepared.block_table,
            seq_lens=cast("torch.Tensor", local_seq_lens),
        )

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
        attn_metadata = self._sfa_metadata
        if attn_metadata is None or self._mla_actual_seq_q is None:
            raise RuntimeError("SFA DCP execute_mla requires prepare()")
        ctx = get_forward_context()
        layer_cache = ctx.layer_caches[layer.layer_id]
        nope_cache, rope_cache = layer_cache.key, layer_cache.value
        if nope_cache is None:
            raise RuntimeError(f"MLA latent cache is missing for layer {layer.layer_id}")
        cp_context = ctx.cp_context
        ids = attn_metadata.kv_gather_block_ids
        if cp_context is not None:
            if ids is None:
                raise RuntimeError("CP prefill requires DCP KV gather metadata")
            if cache_is_preprocessed:
                raise RuntimeError("CP prefill requires unfused MLA cache inputs")
        q_pe = q_pe if has_rope_dim(q_pe) else None
        rope_cache = rope_cache if has_rope_dim(rope_cache) else None
        if (q_pe is None) != (rope_cache is None):
            raise RuntimeError("MLA rope cache and query disagree")
        data, rope = (q_latent, q_pe) if ids is None else (nope_cache, rope_cache)
        if rope is not None and (data.shape[:-1] != rope.shape[:-1] or data.dtype != rope.dtype):
            raise RuntimeError("DCP gather requires matching NoPE and RoPE shapes and dtypes")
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

        kv_cache = (nope_cache, rope_cache)
        gather = self._impl.start_kv_gather(kv_cache, ids) if ids is not None else None
        table = attn_metadata.block_table
        if cp_context is None:
            return self._impl.execute(
                q_latent, q_pe, kv_cache, topk, table, self._mla_actual_seq_q, attn_metadata.seq_lens, gather
            )

        query_index = cp_context.query_index
        output = self._impl.execute(
            q_latent.index_select(0, query_index),
            q_pe.index_select(0, query_index) if q_pe is not None else None,
            kv_cache,
            topk.index_select(0, query_index),
            self._segment_block_table(table, cp_context),
            cp_context.q_cu_seqlens_tensor,
            cp_context.segment_kv_seq_lens_tensor,
            gather,
        )
        return torch.zeros_like(q_latent).index_copy_(0, query_index, output)
