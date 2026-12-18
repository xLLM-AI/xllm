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

"""DeepSeek-V4 compressed KV and shared sparse attention kernels."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from xllm_kernel.ops.attention import dsv4
from xllm_kernel.ops.attention.dsa import indexer

from xllm.python.model_executor.forward_context import get_forward_context

if TYPE_CHECKING:
    from xllm.python.attention.dsa_metadata import DsaMetadata

_sparse_flash_mla_swa_metadata = torch.ops.xllm_ops.sparse_flash_mla_swa_metadata
_supports_sparse_flash_mla_swa = torch.ops.xllm_ops.supports_sparse_flash_mla_swa
_sparse_flash_mla_swa = torch.ops.xllm_ops.sparse_flash_mla_swa


class SparseAttentionInputs(NamedTuple):
    query: torch.Tensor
    kv: torch.Tensor
    original_kv_offsets: torch.Tensor | None
    empty: torch.Tensor


def compressor(
    hidden: torch.Tensor,
    *,
    kv_state: torch.Tensor | None,
    score_state: torch.Tensor | None,
    dsa: DsaMetadata,
    state_table: torch.Tensor | None,
    wkv: torch.Tensor | None,
    wgate: torch.Tensor | None,
    ape: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor | None:
    if kv_state is None or score_state is None:
        return None
    if wkv is None or wgate is None or norm_weight is None:
        raise RuntimeError("compressor weights must be processed before forward")

    compress_ratio = ape.size(0)
    cos_table, sin_table = (dsa.c4_cos, dsa.c4_sin) if compress_ratio == 4 else (dsa.c128_cos, dsa.c128_sin)
    if cos_table is None or sin_table is None:
        return None

    cp_ctx = dsa.v4_cp_context
    seq_q, seq_kv = cp_ctx.global_lengths if cp_ctx is not None else (dsa.q_cu_seq_lens, dsa.kv_seq_lens)
    cache = get_forward_context().layer_shared_cache
    start_pos = cache.get((compressor, seq_q))
    if start_pos is None:
        start_pos = seq_kv - torch.diff(seq_q)
        cache[compressor, seq_q] = start_pos
    compressed_kv, _, _, _, _ = dsv4.compressor(
        x=hidden.to(torch.bfloat16).contiguous(),
        wkv=wkv,
        wgate=wgate,
        kv_state=kv_state,
        score_state=score_state,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=sin_table.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        rope_cos=cos_table.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        kv_block_table=state_table,
        score_block_table=state_table,
        cu_seqlens=seq_q.contiguous(),
        seqused=None,
        start_pos=cast("torch.Tensor", start_pos),
        rope_head_dim=cos_table.size(-1),
        cmp_ratio=compress_ratio,
        coff=2 if compress_ratio == 4 else 1,
        norm_eps=norm_eps,
        rotary_mode=2,
        enable_grad=False,
    )
    return compressed_kv


def sparse_attn_sharedkv(
    q: torch.Tensor,
    ori_kv: torch.Tensor | None,
    cmp_kv: torch.Tensor | None,
    cmp_sparse_indices: torch.Tensor | None,
    ori_block_table: torch.Tensor | None,
    cmp_block_table: torch.Tensor | None,
    dsa: DsaMetadata,
    sinks: torch.Tensor | None,
    cmp_ratio: int,
    sliding_window: int,
) -> torch.Tensor:
    if cmp_ratio == 1 and dsa.ori_topk_length is not None:
        output: torch.Tensor = _sparse_flash_mla_swa(
            q,
            ori_kv,
            ori_block_table,
            dsa.q_cu_seq_lens,
            dsa.kv_seq_lens,
            dsa.ori_sparse_indices,
            dsa.ori_topk_length,
            sinks,
            dsa.c1_metadata,
        )
        return output
    output, _ = dsv4.sparse_attn_sharedkv(
        q=q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=None,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=dsa.q_cu_seq_lens,
        cu_seqlens_ori_kv=cast("SparseAttentionInputs", dsa.precomputed_metadata_inputs).original_kv_offsets,
        cu_seqlens_cmp_kv=None,
        seqused_q=None,
        seqused_kv=dsa.kv_seq_lens,
        sinks=sinks,
        metadata=getattr(dsa, f"c{cmp_ratio}_metadata"),
        softmax_scale=q.size(-1) ** -0.5,
        cmp_ratio=cmp_ratio,
        sliding_window=sliding_window,
    )
    return output


def prepare_sparse_attention(
    dsa: DsaMetadata,
    swa_cache: torch.Tensor,
    ratios: tuple[int, ...],
    num_heads: int,
    sliding_window: int,
    index_n_heads: int,
    index_head_dim: int,
    index_topk: int,
    max_swa_kv_len: int | None,
) -> None:
    seq_q = dsa.q_cu_seq_lens
    seq_kv = dsa.kv_seq_lens
    if (
        max_swa_kv_len is not None
        and ratios == (1,)
        and not dsa.uses_packed_queries
        and seq_q.device.type == "npu"
        and dsa.max_query_len == 1
        and swa_cache.size(-1) == 512
        and _supports_sparse_flash_mla_swa()
    ):
        dsa.ori_sparse_indices, dsa.ori_topk_length, dsa.c1_metadata = _sparse_flash_mla_swa_metadata(
            seq_q,
            seq_kv,
            dsa.block_tables[0][0],
            dsa.max_seq_len,
            num_heads,
            page_size=swa_cache.size(1),
            max_swa_kv_len=max_swa_kv_len,
        )
        return
    empty = seq_q.new_empty(0)
    offsets = seq_q if dsa.uses_packed_queries else None
    if dsa.v4_cp_context is not None:
        offsets = seq_kv.new_tensor(list(accumulate(dsa.v4_cp_context.local_kv_seq_lens, initial=0)))
    dsa.precomputed_metadata_inputs = SparseAttentionInputs(seq_q, seq_kv, offsets, empty)
    for ratio in ratios:
        tiling = dsv4.sparse_attn_sharedkv_metadata(
            num_heads_q=num_heads,
            num_heads_kv=1,
            head_dim=swa_cache.size(-1),
            cu_seqlens_q=seq_q,
            cu_seqlens_ori_kv=offsets if offsets is not None else empty,
            cu_seqlens_cmp_kv=empty,
            seqused_q=empty,
            seqused_kv=seq_kv,
            batch_size=max(seq_kv.numel(), 1),
            max_seqlen_q=dsa.max_query_len,
            max_seqlen_kv=dsa.max_seq_len,
            ori_topk=0,
            cmp_topk=index_topk if ratio == 4 else 0,
            cmp_ratio=ratio,
            sliding_window=sliding_window,
        )
        setattr(dsa, f"c{ratio}_metadata", tiling)
    if 4 not in ratios:
        return
    dsa.qli_metadata = indexer.quant_lightning_indexer_metadata(
        num_heads_q=max(index_n_heads, 1),
        num_heads_k=1,
        head_dim=max(index_head_dim, 1),
        q_cu_seq_lens=seq_q,
        actual_seq_lengths_key=seq_kv,
        max_seqlen_q=max(dsa.max_query_len, 1),
        max_seqlen_k=max(dsa.max_seq_len, 1),
        sparse_count=index_topk,
        cmp_ratio=4,
    )
