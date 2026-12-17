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
"""DCP sparse-flash-attention decode path."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from xllm_kernel.ops.attention.dsa import (
    SFA_DCP_REMAP_MAX_TOKENS,
    SFA_DCP_REMAP_TOPK,
    has_sfa_dcp_remap_out,
    sfa_dcp_remap_out,
)

from xllm.python.attention.backend import normalize_attention_lse
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.distributed import (
    AllGatherContext,
    finish_all_gather,
    start_all_gather,
)
from xllm.python.kernels_npu.sparse_attention import sparse_flash_attention_lse
from xllm.python.layers.sfa_dcp_ref import remap_sparse_indices
from xllm.python.model_executor.forward_context import copy_into_execution_buffer


def _fill_wide_remap(
    *,
    out: torch.Tensor,
    packed_prefix: torch.Tensor,
    tail_slots: torch.Tensor,
    layout: KVShardLayout,
) -> None:
    """Join the packed top-k prefix and the kPool tail into one valid run.

    SFA walks ``sparse_indices`` until the first ``INVALID_SLOT``, so the owned
    tail slots have to continue the owned prefix run. Parking them behind the
    prefix's ``-1`` padding drops the newest force-selected tokens from every
    decode step.
    """
    index_topk = int(packed_prefix.shape[-1])
    owned_prefix = (packed_prefix >= 0).sum(dim=-1, keepdim=True)
    tail_offsets = owned_prefix + torch.arange(
        tail_slots.shape[-1],
        device=out.device,
    )
    out.fill_(layout.INVALID_SLOT)
    out[..., :index_topk].copy_(packed_prefix)
    out.scatter_(-1, tail_offsets, layout.pack_owned_slots(tail_slots))


@dataclass
class DCPContext:
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    kv_gather_block_ids: torch.Tensor | None = None


class AscendSFADCPMetadataBuilder:
    def __init__(
        self,
        *,
        layout: KVShardLayout,
        device: torch.device,
    ) -> None:
        self.layout = layout
        self.dcp_rank_arange = torch.arange(
            layout.dcp_size,
            dtype=torch.int32,
            device=device,
        )

    def _build_compact_kv_gather_metadata(
        self,
        dcp_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Request rows can contain padded -1 or stale page IDs. Gather only
        # pages visible to a request, then retain its original table shape.
        page_counts = torch.div(
            seq_lens.to(device=dcp_block_table.device, dtype=torch.int64) + self.layout.logical_block_size - 1,
            self.layout.logical_block_size,
            rounding_mode="floor",
        )
        columns = torch.arange(dcp_block_table.shape[1], device=dcp_block_table.device)
        valid = (columns.unsqueeze(0) < page_counts.unsqueeze(1)) & (dcp_block_table >= 0)
        valid_block_ids, compact_ids = torch.unique(dcp_block_table[valid], sorted=True, return_inverse=True)
        compact_block_table = torch.zeros_like(dcp_block_table, dtype=torch.int64)
        compact_block_table[valid] = compact_ids
        num_blocks = valid_block_ids.shape[0]
        remapped_block_table = (
            compact_block_table.unsqueeze(-1) + (self.dcp_rank_arange * num_blocks).view(1, 1, -1).to(dcp_block_table)
        ).reshape(dcp_block_table.shape[0], -1)
        return valid_block_ids, remapped_block_table.to(torch.int32)

    def build(
        self,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        graph_mode: bool = False,
        gather_kv: bool = False,
    ) -> DCPContext:
        if gather_kv:
            ids, table = self._build_compact_kv_gather_metadata(block_table, seq_lens)
            return DCPContext(slot_mapping, table, seq_lens, ids)
        local_lengths = self.layout.local_seq_lens(seq_lens)
        if graph_mode:
            local_lengths = copy_into_execution_buffer(("DCP_LOCAL_SEQ", tuple(local_lengths.shape)), local_lengths)
        return DCPContext(slot_mapping, block_table, local_lengths)


class AscendSFADCPImpl:
    def __init__(
        self,
        dcp_group: ProcessGroup | None,
        *,
        scale: float,
        index_topk: int,
        layout: KVShardLayout,
    ) -> None:
        self.dcp_group = dcp_group
        self.layout = layout
        self.scale = float(scale)
        self._dcp_index_topk = index_topk

    def start_kv_gather(
        self,
        kv_cache: tuple[torch.Tensor, torch.Tensor | None],
        valid_block_ids: torch.Tensor,
    ) -> AllGatherContext:
        nope, rope = kv_cache
        kv = nope.index_select(0, valid_block_ids)
        if rope is not None:
            kv = torch.cat((kv, rope.index_select(0, valid_block_ids)), dim=-1)
        return start_all_gather(kv, dim=0, group=self.dcp_group)

    def _remap_sparse_indices(self, topk_indices: torch.Tensor) -> torch.Tensor:
        index_topk = self._dcp_index_topk
        last_dim = topk_indices.shape[-1]
        layout = self.layout
        if (
            index_topk != SFA_DCP_REMAP_TOPK
            or last_dim < index_topk
            or topk_indices.device.type != "npu"
            or topk_indices.dtype != torch.int32
            or not 0 < topk_indices.numel() // last_dim <= SFA_DCP_REMAP_MAX_TOKENS
            or layout.physical_block_size & (layout.physical_block_size - 1)
            or layout.dcp_size & (layout.dcp_size - 1)
            or not has_sfa_dcp_remap_out()
        ):
            return remap_sparse_indices(topk_indices, layout, index_topk=index_topk)

        prefix = topk_indices if last_dim == index_topk else topk_indices[..., :index_topk]
        prefix = prefix.contiguous()
        fused = sfa_dcp_remap_out(
            prefix,
            layout.physical_block_size,
            layout.dcp_size,
            layout.dcp_rank,
            torch.empty_like(prefix),
            prefix.new_empty((prefix.numel(),)),
        )
        if last_dim == index_topk:
            return fused
        out = torch.empty_like(topk_indices)
        _fill_wide_remap(
            out=out,
            packed_prefix=fused,
            tail_slots=topk_indices[..., index_topk:],
            layout=self.layout,
        )
        return out

    def execute(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, torch.Tensor | None],
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        query_ends: torch.Tensor,
        kv_lengths: torch.Tensor,
        kv_gather: AllGatherContext | None = None,
    ) -> torch.Tensor:
        kv, key_rope = kv_cache
        if kv_gather is None:
            query = torch.cat((ql_nope, q_pe), dim=-1) if q_pe is not None else ql_nope
            handle = start_all_gather(query, dim=1, group=self.dcp_group)
            topk_indices = self._remap_sparse_indices(topk_indices)
            gathered = finish_all_gather(handle)
            if q_pe is not None:
                ql_nope, q_pe = torch.split(gathered, [ql_nope.shape[-1], q_pe.shape[-1]], dim=-1)
            else:
                ql_nope = gathered
        else:
            gathered = finish_all_gather(kv_gather)
            if ql_nope.shape[0] == 0:
                return torch.zeros_like(ql_nope)
            if key_rope is not None:
                kv, key_rope = torch.split(gathered, [kv.shape[-1], key_rope.shape[-1]], dim=-1)
            else:
                kv = gathered

        sfa_output: torch.Tensor
        sfa_output, softmax_lse = sparse_flash_attention_lse(
            query=ql_nope,
            key=kv,
            sparse_indices=topk_indices,
            block_table=block_table,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=kv_lengths,
            query_rope=q_pe,
            key_rope=key_rope,
            scale_value=self.scale,
            return_softmax_lse=kv_gather is None,
        )
        if softmax_lse is None:
            return sfa_output
        from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
            fused_dcp_lse_combine,
            pack_dcp_output_lse,
        )

        softmax_lse = normalize_attention_lse(softmax_lse, sfa_output)
        send = pack_dcp_output_lse(sfa_output, softmax_lse, self.layout.dcp_size, scatter_dim=1)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.dcp_group)
        return fused_dcp_lse_combine(recv, scatter_dim=1)
