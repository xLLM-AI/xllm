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
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from torch.distributed import ProcessGroup

from xllm.python.attention.backend import AttentionMetadata, LayerCache, MlaPreprocessContext
from xllm.python.attention.npu_paged_attention import (
    NpuPagedAttentionBackend,
    _PreparedMlaAttention,
    write_mla_paged_cache,
)
from xllm.python.layers.sfa_dcp import AscendSFADCPImpl
from xllm.python.model_executor.cp_utils import cp_gather_kv
from xllm.python.model_executor.forward_context import (
    copy_into_execution_buffer,
    get_forward_context,
    get_forward_context_or_none,
)

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention


class _DcpMetadata(NamedTuple):
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    kv_seq_lens: torch.Tensor
    indexer_block_table: torch.Tensor
    kv_gather_block_ids: torch.Tensor | None = None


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
        self._sfa_metadata: _DcpMetadata | None = None

    @property
    def logical_page_size(self) -> int:
        return self.page_size * self._dcp_group.size()

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        super().bind_kv_caches(kv_caches)
        self._impl = AscendSFADCPImpl(self._dcp_group, scale=self.scale, page_size=self.page_size, device=self.device)

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        self._prepare(metadata, graph_mode=graph_mode)
        self._sfa_metadata = None
        if not self._kv_caches:
            return
        kv_seq_lens = self._mla_kv_seq_lens
        block_table = self._block_table_i32
        if block_table is None:
            raise RuntimeError("SFA DCP requires a block table.")
        if kv_seq_lens is None:
            raise RuntimeError("SFA DCP requires kv_seq_lens.")

        source = cast("AttentionMetadata | _PreparedMlaAttention", self._metadata)
        local_slots = self._impl.layout.localize_slots(source.slot_mapping)
        if graph_mode:
            local_slots = copy_into_execution_buffer(
                ("DCP_LOCAL_SLOTS", tuple(local_slots.shape)),
                local_slots,
            )

        # ACL graph padded lanes keep logical block 0 and kv_seq_len=1 so
        # sparse MLA tiling stays valid. Expanding that row yields pages
        # 0..dcp_size-1. Do not rewrite those pages to -1: LightningIndexer
        # treats -1 as a huge page id and MTE-OOB.
        expanded = self._impl.layout.expand_indexer_block_table(block_table)
        if graph_mode:
            expanded = copy_into_execution_buffer(
                ("DCP_INDEXER_BT", tuple(expanded.shape)),
                expanded,
            )

        seq_lens = kv_seq_lens[: block_table.size(0)]
        if not graph_mode and (source.is_prefill or source.is_chunked_prefill):
            ids, table = self._impl.compact_kv_gather_metadata(block_table, seq_lens)
            self._sfa_metadata = _DcpMetadata(local_slots, table, kv_seq_lens, expanded, ids)
            return
        local_seq_lens = self._impl.layout.local_seq_lens(seq_lens)
        if graph_mode:
            local_seq_lens = copy_into_execution_buffer(
                ("DCP_LOCAL_SEQ", tuple(local_seq_lens.shape)),
                local_seq_lens,
            )

        self._sfa_metadata = _DcpMetadata(local_slots, block_table, local_seq_lens, expanded)

        if graph_mode and isinstance(source, _PreparedMlaAttention):
            ctx = get_forward_context_or_none()
            if ctx is not None and ctx.execution_state is not None:
                key = (_DcpMetadata, local_slots.shape, block_table.shape)
                ctx.execution_state.persistent_buffers[key] = self._sfa_metadata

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
        key = (_DcpMetadata, prepared.slot_mapping.shape, prepared.block_table.shape)
        captured = execution_state.persistent_buffers.get(key)
        if not isinstance(captured, _DcpMetadata):
            raise RuntimeError("prepared DCP graph replay requires captured metadata buffers")
        super().prepare(metadata, graph_mode=True)
        self._sfa_metadata = captured
        if captured.block_table is not prepared.block_table:
            self._sfa_metadata = captured._replace(block_table=prepared.block_table)

    @property
    def _dcp_context(self) -> _DcpMetadata:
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
        return self._dcp_context.indexer_block_table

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
        dcp = self._dcp_context
        block_ids = dcp.kv_gather_block_ids
        if block_ids is None and topk.size(-1) < self._index_topk:
            raise RuntimeError("sparse indices are narrower than the configured index_topk")
        layer_cache = self._kv_caches[layer.layer_id]
        nope_cache, rope_cache = layer_cache.key, layer_cache.value
        if nope_cache is None:
            raise RuntimeError(f"MLA latent cache is missing for layer {layer.layer_id}")
        if (q_pe.size(-1) if q_pe is not None else 0) != (rope_cache.size(-1) if rope_cache is not None else 0):
            raise RuntimeError(f"MLA rope cache and query disagree on layer {layer.layer_id}")

        cp_context = get_forward_context().cp_context
        cache = nope_cache, rope_cache
        if cp_context is not None and (cache_is_preprocessed or block_ids is None):
            raise RuntimeError("CP prefill requires unfused MLA cache inputs and DCP KV gather metadata")
        if not cache_is_preprocessed:
            if k_latent_3d is None:
                raise RuntimeError("SFA DCP requires K tensors unless MLA preprocessing wrote the cache")
            if cp_context is not None:
                # Restore global token order before each owner writes its slots.
                k_latent_3d = cp_gather_kv(k_latent_3d, cp_context).contiguous()
                k_pe_3d = cp_gather_kv(k_pe_3d, cp_context).contiguous() if k_pe_3d is not None else None
            write_mla_paged_cache(dcp.slot_mapping, k_latent_3d, k_pe_3d, *cache)

        kv = self._impl.start_gather(*cache, block_ids) if block_ids is not None else cache
        if cp_context is None:
            q_cu = cast("torch.Tensor", self._mla_q_cu_seq_lens)
            return self._impl.execute(q_latent, q_pe, kv, topk, dcp.block_table, q_cu, dcp.kv_seq_lens)
        rows = cp_context.query_index
        output = self._impl.execute(
            q_latent.index_select(0, rows),
            q_pe.index_select(0, rows) if q_pe is not None else None,
            kv,
            topk.index_select(0, rows),
            *self._mla_layout(dcp.block_table, cp_context),
        )
        return torch.zeros_like(q_latent).index_copy_(0, rows, output)
