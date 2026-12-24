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

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python.attention.backend import LayerCache
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding
from xllm.python.model_executor.forward_context import get_forward_context, in_acl_graph
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader

if TYPE_CHECKING:
    from xllm.python.models.qwen4 import Qwen4Config


@dataclass(frozen=True, slots=True)
class _RequestPages:
    start: int
    end: int
    length: int
    slots: torch.Tensor
    group_starts: torch.Tensor


@dataclass(frozen=True, slots=True)
class _IndexBatch:
    groups: torch.Tensor
    resets: torch.Tensor
    requests: tuple[_RequestPages, ...]


def _index_batch(ratio: int, budget: int, page_size: int, scratch: int) -> _IndexBatch:
    ctx = get_forward_context()
    cached = ctx.layer_shared_cache.get(_IndexBatch)
    if isinstance(cached, _IndexBatch):
        return cached
    meta = ctx.metadata
    slots = meta.slot_mapping.long()
    groups = (slots // ratio).masked_fill(slots < 0, scratch)
    resets = groups.masked_fill(slots % ratio != 0, scratch)
    requests: list[_RequestPages] = []
    if not in_acl_graph():
        lengths = meta.kv_seq_lens_host_values
        if max(lengths or (), default=meta.max_seq_len) > budget:
            offsets = meta.q_cu_seq_lens_host_values
            if not lengths or len(offsets) != len(lengths) + 1 or offsets[-1] != slots.numel():
                raise ValueError("QSA requires packed query offsets and KV lengths")
            table = meta.block_table
            for request, (start, end) in enumerate(pairwise(offsets)):
                length = lengths[request]
                logical = torch.arange(length, device=slots.device)
                page_ids = logical // page_size
                if table is not None:
                    pages = table[request, page_ids]
                else:
                    indptr, indices = meta.paged_kv_indptr, meta.paged_kv_indices
                    if indptr.numel() != len(offsets) or not indices.numel():
                        raise ValueError("QSA requires paged KV metadata")
                    pages = indices[indptr[request] + page_ids]
                physical = pages.long() * page_size + logical % page_size
                starts = logical[: length // ratio * ratio : ratio]
                requests.append(_RequestPages(start, end, length, physical, starts))
    batch = _IndexBatch(groups, resets, tuple(requests))
    ctx.layer_shared_cache[_IndexBatch] = batch
    return batch


def _select_tokens(
    scores: torch.Tensor, lengths: torch.Tensor, ratio: int, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    complete = lengths[:, None] // ratio
    groups = torch.arange(scores.size(1), device=scores.device)
    scores.masked_fill_(groups >= complete, -torch.inf)
    chosen = (
        scores.topk(min(scores.size(1), budget // ratio), sorted=False).indices
        if scores.size(1)
        else groups.expand(scores.size(0), 0)
    )
    offsets = torch.arange(ratio, device=scores.device)
    tokens = (chosen.unsqueeze(-1) * ratio + offsets).flatten(1)
    # The unfinished group is always visible but never competes for top-k.
    tail = complete * ratio + offsets[:-1]
    valid = torch.cat((tokens < complete * ratio, tail < lengths[:, None]), dim=1)
    return torch.cat((tokens, tail), dim=1).masked_fill_(~valid, 0), valid


class Qwen4Attention(NpuQwen3_5Attention):
    def __init__(self, cfg: Qwen4Config, layer_id: int, device: torch.device, rotary: PartialRotaryEmbedding) -> None:
        super().__init__(cfg, layer_id, cfg.dtype, device, rotary)
        self.ratio = cfg.indexer_compress_ratio
        self.budget = cfg.indexer_budget
        self.dim = cfg.indexer_head_dim
        self.index_qk = nn.Linear(
            cfg.hidden_size, (cfg.indexer_n_heads + 1) * self.dim, bias=False, dtype=cfg.dtype, device=device
        )
        self.index_q_norm = NpuGemmaRMSNorm(self.dim, cfg.rms_norm_eps, cfg.dtype, device)
        self.index_k_norm = NpuGemmaRMSNorm(self.dim, cfg.rms_norm_eps, cfg.dtype, device)
        self.sums: torch.Tensor

    def load_weights(self, state: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        super().load_weights(state, context)
        state.load_tensor(self.index_qk.weight, "indexer.index_qk_proj.weight")
        state.load_tensor(self.index_q_norm.weight, "indexer.q_layernorm.weight")
        state.load_tensor(self.index_k_norm.weight, "indexer.k_layernorm.weight")

    def bind_cache(self, cache: LayerCache) -> None:
        key = cache.key
        if key is None or cache.value is None or key.ndim != 4 or key.dtype != self.index_qk.weight.dtype:
            raise ValueError("Qwen4 requires unquantized paged K/V")
        self.nz = key.size(-1) != self.head_dim
        self.page_size = key.size(2 if self.nz else 1)
        if self.page_size % self.ratio:
            raise ValueError("QSA compression groups must fit within a page")
        if hasattr(self, "sums"):
            return
        self.sums = key.new_empty((key.size(0) * self.page_size // self.ratio + 1, self.dim), dtype=torch.float32)

    def _gather(self, cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        if self.nz:
            return cache[slots // self.page_size, :, slots % self.page_size, :].reshape(
                *slots.shape, self.num_kv_heads, self.head_dim
            )
        return cache.view(-1, self.num_kv_heads, self.head_dim)[slots]

    def _sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        requests: tuple[_RequestPages, ...],
    ) -> torch.Tensor:
        ctx = get_forward_context()
        meta = ctx.metadata
        cache = ctx.layer_caches[self.layer_id]
        keys, values = cache.key, cache.value
        assert keys is not None and values is not None
        reshape_paged_cache(
            meta.slot_mapping,
            k.view(-1, self.num_kv_heads, self.head_dim).contiguous(),
            v.view(-1, self.num_kv_heads, self.head_dim).contiguous(),
            keys,
            values,
        )
        output = torch.empty_like(q)
        queries = q.view(q.size(0), self.num_kv_heads, -1, self.head_dim)
        for request in requests:
            start, end, length = request.start, request.end, request.length
            slots, starts = request.slots, request.group_starts
            complete = starts.numel()
            pooled = self.sums.index_select(0, slots[starts] // self.ratio) / self.ratio
            compressed = (
                self.rotary(starts, self.index_k_norm(pooled.to(q.dtype)).unsqueeze(1)).squeeze(1)
                if complete
                else pooled.to(q.dtype)
            )
            # Bound gather memory by query tile size even for a million-token prefix.
            for first in range(start, end, 32):
                stop = min(first + 32, end)
                query_slice = slice(first, stop)
                visible = torch.arange(first, stop, device=q.device) + length - end + 1
                scores = (
                    (index_q[query_slice] @ compressed.T).float().relu_().sum(1)
                    if complete
                    else q.new_empty((stop - first, 0))
                )
                token_ids, valid = _select_tokens(scores, visible, self.ratio, self.budget)
                physical = slots[token_ids]
                key = self._gather(keys, physical).transpose(1, 2)
                value = self._gather(values, physical).transpose(1, 2)
                logits = (queries[query_slice] @ key.transpose(-1, -2)).float() * self.attn.scale
                weights = logits.masked_fill_(~valid[:, None, None], -torch.inf).softmax(-1)
                output[query_slice] = (weights.to(value.dtype) @ value).reshape(stop - first, -1)
        return output

    def forward(
        self, positions: torch.Tensor, hidden: torch.Tensor, mrope_cos_sin: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch = _index_batch(self.ratio, self.budget, self.page_size, self.sums.size(0) - 1)
        projected = self.index_qk(hidden) if batch.requests else F.linear(hidden, self.index_qk.weight[-self.dim :])
        # Reset only at group starts so a continuation can finish a partial group.
        self.sums.index_fill_(0, batch.resets, 0)
        self.sums.index_add_(0, batch.groups, projected[:, -self.dim :].float())
        if not batch.requests:
            return super().forward(positions, hidden, mrope_cos_sin)
        index_q = projected[:, : -self.dim].reshape(hidden.size(0), -1, self.dim)
        index_q = self.rotary(positions, self.index_q_norm(index_q.contiguous()))
        q, k, v, gate = self._project_qkv(positions, hidden, mrope_cos_sin)
        assert gate is not None
        output = self._sparse(q, k, v, index_q, batch.requests)
        return cast("torch.Tensor", self.o_proj(output * gate.sigmoid()))
