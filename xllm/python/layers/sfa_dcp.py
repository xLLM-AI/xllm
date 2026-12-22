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

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from xllm_kernel.ops.attention.dsa import (
    SFA_DCP_REMAP_MAX_TOKENS,
    SFA_DCP_REMAP_TOPK,
    has_sfa_dcp_remap_out,
    sfa_dcp_remap_out,
)
from xllm_kernel.ops.attention.dsa.npu import sparse_flash_attention

from xllm.python.attention.backend import has_rope_dim, normalize_attention_lse
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.distributed import (
    AllGatherContext,
    finish_all_gather,
    start_all_gather,
)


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


class AscendSFADCPImpl:
    def __init__(
        self,
        dcp_group: ProcessGroup,
        *,
        scale: float,
        page_size: int,
        device: torch.device,
    ) -> None:
        self.dcp_group = dcp_group
        self.layout = layout = KVShardLayout(page_size, dcp_group.size(), dcp_group.rank())
        self.scale = float(scale)
        self._fused_remap = layout.physical_block_size.bit_count() == 1 and layout.dcp_size.bit_count() == 1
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
        offsets = self.dcp_rank_arange * valid_block_ids.size(0)
        return valid_block_ids, (compact_block_table.int().unsqueeze(-1) + offsets).flatten(1)

    def start_gather(
        self, latent: torch.Tensor, rope: torch.Tensor | None, block_ids: torch.Tensor | None = None
    ) -> AllGatherContext:
        if has_rope_dim(rope):
            if latent.shape[:-1] != rope.shape[:-1] or latent.dtype != rope.dtype:
                raise RuntimeError("DCP gather requires matching latent and RoPE shapes and dtypes")
            if block_ids is not None:
                latent = latent.index_select(0, block_ids)
                rope = rope.index_select(0, block_ids)
            latent = torch.cat((latent, rope), dim=-1)
        elif block_ids is not None:
            latent = latent.index_select(0, block_ids)
        return start_all_gather(latent, dim=1 if block_ids is None else 0, group=self.dcp_group)

    def _remap_sparse_indices(self, topk_indices: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        last_dim = topk_indices.size(-1)
        if not (
            self._fused_remap
            and last_dim >= SFA_DCP_REMAP_TOPK
            and topk_indices.device.type == "npu"
            and topk_indices.dtype == torch.int32
            and 0 < topk_indices.numel() <= SFA_DCP_REMAP_MAX_TOKENS * last_dim
            and has_sfa_dcp_remap_out()
        ):
            return layout.pack_owned_slots(topk_indices)

        prefix = topk_indices[..., :SFA_DCP_REMAP_TOPK].contiguous()
        fused = torch.empty_like(prefix)
        scratch = prefix.new_empty((prefix.numel(),))
        sfa_dcp_remap_out(prefix, layout.physical_block_size, layout.dcp_size, layout.dcp_rank, fused, scratch)
        if last_dim == SFA_DCP_REMAP_TOPK:
            return fused
        out = torch.empty_like(topk_indices)
        _fill_wide_remap(
            out=out,
            packed_prefix=fused,
            tail_slots=topk_indices[..., SFA_DCP_REMAP_TOPK:],
            layout=layout,
        )
        return out

    def execute(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor | None,
        kv: AllGatherContext | tuple[torch.Tensor, torch.Tensor | None],
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        q_cu_seq_lens: torch.Tensor,
        kv_seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(kv, AllGatherContext):
            key = finish_all_gather(kv)
            key_cache = rope_cache = None
            if not ql_nope.size(0):
                return torch.zeros_like(ql_nope)
        else:
            key_cache, rope_cache = kv
            gather = self.start_gather(ql_nope, q_pe)
            topk_indices = self._remap_sparse_indices(topk_indices)
            key = finish_all_gather(gather)
        if has_rope_dim(q_pe):
            key, key_rope = torch.split(key, [key.size(-1) - q_pe.size(-1), q_pe.size(-1)], dim=-1)
        else:
            q_pe = key_rope = None
        if key_cache is not None:
            ql_nope, q_pe = key, key_rope
            key, key_rope = key_cache, rope_cache if q_pe is not None else None
        sfa_output, softmax_lse = sparse_flash_attention(
            ql_nope,
            key,
            topk_indices,
            block_table,
            q_cu_seq_lens,
            kv_seq_lens,
            q_pe,
            key_rope,
            self.scale,
            return_softmax_lse=key_cache is not None,
        )
        if softmax_lse is None:
            return sfa_output
        from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
            fused_dcp_lse_combine,
            pack_dcp_output_lse,
        )

        softmax_lse = normalize_attention_lse(softmax_lse, *sfa_output.shape[:2])
        send = pack_dcp_output_lse(sfa_output, softmax_lse, self.layout.dcp_size)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.dcp_group)
        return fused_dcp_lse_combine(recv)
