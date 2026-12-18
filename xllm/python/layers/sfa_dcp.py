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
from typing import cast

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from xllm_kernel.ops.attention.dsa import (
    SFA_DCP_REMAP_MAX_TOKENS,
    SFA_DCP_REMAP_TOPK,
    has_sfa_dcp_remap_out,
    sfa_dcp_remap_out,
)

from xllm.python.attention.backend import has_rope_dim, normalize_attention_lse
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.distributed import (
    AllGatherContext,
    finish_all_gather,
    start_all_gather,
)
from xllm.python.kernels_npu.sparse_attention import sparse_flash_attention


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
    kv_seq_lens: torch.Tensor
    kv_gather_block_ids: torch.Tensor | None = None


class AscendSFADCPImpl:
    def __init__(
        self,
        dcp_group: ProcessGroup | None,
        *,
        scale: float,
        index_topk: int,
        layout: KVShardLayout,
        device: torch.device,
    ) -> None:
        self.dcp_group = dcp_group
        self.layout = layout
        self.scale = float(scale)
        self._dcp_index_topk = index_topk
        self._fused_remap = (
            index_topk == SFA_DCP_REMAP_TOPK
            and layout.physical_block_size.bit_count() == 1
            and layout.dcp_size.bit_count() == 1
        )
        self.dcp_rank_arange = torch.arange(layout.dcp_size, dtype=torch.int32, device=device)

    def compact_kv_gather_metadata(
        self,
        dcp_block_table: torch.Tensor,
        kv_seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Request rows can contain padded -1 or stale page IDs. Gather only
        # pages visible to a request, then retain its original table shape.
        page_counts = torch.div(
            kv_seq_lens.to(device=dcp_block_table.device, dtype=torch.int64) + self.layout.logical_block_size - 1,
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

    def start_gather(
        self, latent: torch.Tensor, rope: torch.Tensor | None, block_ids: torch.Tensor | None = None
    ) -> AllGatherContext:
        if block_ids is not None:
            latent = latent.index_select(0, block_ids)
        if has_rope_dim(rope):
            if block_ids is not None:
                rope = rope.index_select(0, block_ids)
            if latent.shape[:-1] != rope.shape[:-1] or latent.dtype != rope.dtype:
                raise RuntimeError("DCP gather requires matching latent and RoPE shapes and dtypes")
            latent = torch.cat((latent, rope), dim=-1)
        return start_all_gather(latent, dim=1 if block_ids is None else 0, group=self.dcp_group)

    def _remap_sparse_indices(self, topk_indices: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        index_topk = self._dcp_index_topk
        last_dim = topk_indices.size(-1)
        if not (
            self._fused_remap
            and topk_indices.device.type == "npu"
            and topk_indices.dtype == torch.int32
            and 0 < topk_indices.numel() <= SFA_DCP_REMAP_MAX_TOKENS * last_dim
            and has_sfa_dcp_remap_out()
        ):
            return layout.pack_owned_slots(topk_indices)

        prefix = topk_indices[..., :index_topk].contiguous() if last_dim > index_topk else topk_indices.contiguous()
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
        q_cu_seq_lens: torch.Tensor,
        kv_seq_lens: torch.Tensor,
        kv_gather: AllGatherContext | None = None,
    ) -> torch.Tensor:
        key, key_rope = kv_cache
        if kv_gather is None:
            query_gather = self.start_gather(ql_nope, q_pe)
            topk_indices = self._remap_sparse_indices(topk_indices)
            gathered = finish_all_gather(query_gather)
            ql_nope, q_pe = (
                torch.split(gathered, [ql_nope.size(-1), q_pe.size(-1)], dim=-1)
                if has_rope_dim(q_pe)
                else (gathered, None)
            )
        else:
            gathered = finish_all_gather(kv_gather)
            if ql_nope.size(0) == 0:
                return torch.zeros_like(ql_nope)
            key, key_rope = (
                torch.split(gathered, [key.size(-1), key_rope.size(-1)], dim=-1)
                if has_rope_dim(key_rope)
                else (gathered, None)
            )
        sfa_output, softmax_lse = sparse_flash_attention(
            ql_nope,
            key,
            topk_indices,
            block_table,
            q_cu_seq_lens,
            kv_seq_lens,
            q_pe if has_rope_dim(q_pe) else None,
            key_rope if has_rope_dim(key_rope) else None,
            self.scale,
            return_softmax_lse=kv_gather is None,
        )
        if kv_gather is not None:
            return sfa_output
        from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
            fused_dcp_lse_combine,
            pack_dcp_output_lse,
            packed_send_shape,
        )

        num_tokens, num_heads, head_dim = (int(x) for x in sfa_output.shape)
        softmax_lse = normalize_attention_lse(cast("torch.Tensor", softmax_lse), num_tokens, num_heads)
        dcp_size = self.layout.dcp_size
        send_shape = packed_send_shape(num_tokens, num_heads, head_dim, dcp_size, scatter_dim=1, dtype=sfa_output.dtype)
        send = torch.empty(send_shape, dtype=sfa_output.dtype, device=sfa_output.device)
        recv = torch.empty(send_shape, dtype=sfa_output.dtype, device=sfa_output.device)
        pack_dcp_output_lse(sfa_output, softmax_lse, dcp_size, scatter_dim=1, send=send)
        dist.all_to_all_single(recv, send, group=self.dcp_group)
        return fused_dcp_lse_combine(recv, head_dim, scatter_dim=1)
