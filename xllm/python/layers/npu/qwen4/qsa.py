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
from functools import cache
from importlib import import_module
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import torch
from xllm_kernel.ops.kv_cache import reshape_paged_cache
from xllm_kernel.ops.positional_encoding import partial_rotary_embedding

from scripts.logger import logger
from xllm.python.attention.backend import max_query_length
from xllm.python.model_executor.forward_context import get_forward_context, in_acl_graph

if TYPE_CHECKING:
    from collections.abc import Callable

    from xllm.python.attention.backend import AttentionMetadata, LayerCache
    from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding, RotaryInput
    from xllm.python.models.qwen4 import Qwen4Config


@dataclass(frozen=True, slots=True)
class _RequestPages:
    start: int
    end: int
    slots: torch.Tensor
    groups: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _PagedBatch:
    slots: torch.Tensor
    requests: list[_RequestPages]
    visible: torch.Tensor
    complete: torch.Tensor
    logical: torch.Tensor


_RATIO = 4
_BUDGET = 2048
_INDEX_DIM = 128
_INDEX_HEADS = 4
_TOPK = _BUDGET // _RATIO
# BF16 spacing at 1 / sqrt(128) is 2**-11.
_INDEX_WEIGHT = round(_INDEX_DIM**-0.5 * 2**11) / 2**11
_CANN_GEOMETRY = (_RATIO, _BUDGET, _INDEX_DIM, _INDEX_HEADS, 256, 128)


@cache
def _has_qsa_ops(geometry: tuple[int, ...] | None) -> bool:
    if geometry != _CANN_GEOMETRY:
        logger.warning(
            "Qwen4 QSA using paged fallback for %s, CANN requires %s", geometry or "NZ cache", _CANN_GEOMETRY
        )
        return False
    root = "cann_ops_transformer.ops.attention"
    modules = (f"{root}.lightning_indexer_v2", f"{root}.generic_block_sparse_attention")
    try:
        for module in modules:
            import_module(module)
    except ModuleNotFoundError as error:
        missing = error.name
        if missing and any(module == missing or module.startswith(missing + ".") for module in modules):
            logger.warning("Qwen4 QSA using paged fallback because %s is unavailable", missing)
            return False
        raise
    return True


class _CannBatch:
    def __init__(
        self,
        table: torch.Tensor,
        meta: AttentionMetadata,
        token_positions: torch.Tensor | None,
    ) -> None:
        self.slots = meta.slot_mapping
        offsets = meta.q_cu_seq_lens
        lengths = cast("torch.Tensor", meta.kv_seq_lens).int()
        self.table = table.int().contiguous()
        compressed = lengths // _RATIO
        self.complete = compressed if token_positions is None else ((token_positions + 1) // _RATIO).int()
        self.weights = torch.full(
            (self.slots.numel(), _INDEX_HEADS), _INDEX_WEIGHT, dtype=torch.float32, device=table.device
        )
        self.index_args: dict[str, Any] = dict(
            cu_seqlens_q=offsets.int(),
            seqused_k=compressed,
            cmp_residual_k=lengths % _RATIO,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=_RATIO,
        )
        self.attn_args: dict[str, Any] = dict(
            cu_seqlens_q=offsets.long(),
            seqused_kv=lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            softmax_precision=0,
            residual_block_mode=1,
        )
        self.max_query = max_query_length(meta.q_cu_seq_lens_host_values)
        self.index_metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            _INDEX_HEADS, 1, _INDEX_DIM, _TOPK, batch_size=lengths.numel(), **self.index_args
        )
        self.attention_metadata: torch.Tensor | None = None

    def attend(self, qsa: Qsa, query: torch.Tensor, index_q: torch.Tensor) -> torch.Tensor:
        ops = torch.ops.cann_ops_transformer
        groups, _ = ops.lightning_indexer(
            index_q.contiguous(),
            qsa.compressed,
            self.weights,
            _TOPK,
            return_value=0,
            block_table=self.table,
            metadata=self.index_metadata,
            **self.index_args,
        )
        groups = groups.squeeze(1)
        valid = (groups >= 0) & (groups < self.complete[:, None])
        kv_heads = qsa.keys.size(2)
        counts = valid.sum(-1, dtype=torch.int32).expand(kv_heads, -1).contiguous()
        ordered: torch.Tensor = torch.ops.npu.npu_sort_v2(groups.float().masked_fill_(~valid, torch.inf))
        ordered.masked_fill_(ordered == torch.inf, -1)
        indices = ordered.int().expand(kv_heads, -1, -1).contiguous()
        if self.attention_metadata is None:
            self.attention_metadata = ops.generic_block_sparse_attention_metadata(
                indices,
                counts,
                query.size(1),
                kv_heads,
                query.size(2),
                [1, _RATIO],
                max_seqlen_q=self.max_query,
                max_seqlen_kv=self.table.size(1) * qsa.page_size,
                **self.attn_args,
            )
        output: torch.Tensor
        output, _ = ops.generic_block_sparse_attention(
            query.contiguous(),
            qsa.keys,
            qsa.values,
            indices,
            counts,
            [1, _RATIO],
            metadata=self.attention_metadata,
            block_table=self.table,
            softmax_scale=qsa.scale,
            **self.attn_args,
        )
        return output.flatten(1)


@dataclass(frozen=True, slots=True)
class _QsaBatch:
    groups: torch.Tensor
    pages: torch.Tensor
    reset: torch.Tensor | None
    key_rope: tuple[torch.Tensor, torch.Tensor]
    query_rope: RotaryInput
    prefill: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    sparse: _CannBatch | _PagedBatch | None


class Qsa:
    def __init__(self, cfg: Qwen4Config) -> None:
        self.cfg = cfg
        self.ratio, self.budget = cfg.indexer_compress_ratio, cfg.indexer_budget
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5

    def bind_cache(self, cache: LayerCache) -> None:
        key, value = cache.key, cache.value
        cfg = self.cfg
        if key is None or value is None or key.ndim != 4 or key.dtype != cfg.dtype:
            raise ValueError("Qwen4 requires unquantized paged K/V")
        self.nz = key.size(-1) != self.head_dim
        self.page_size = key.size(2 if self.nz else 1)
        if self.page_size % self.ratio:
            raise ValueError("QSA compression groups must fit within a page")
        self.keys, self.values = key, value
        self.use_cann = _has_qsa_ops(
            None
            if self.nz
            else (self.ratio, self.budget, cfg.indexer_head_dim, cfg.indexer_n_heads, self.head_dim, self.page_size)
        )

        pages = key.size(0) + 1
        shape = (pages, self.page_size // self.ratio, 1, cfg.indexer_head_dim)
        if hasattr(self, "compressed") and self.compressed.shape == shape and self.compressed.device == key.device:
            return
        self.partial = key.new_empty((pages, cfg.indexer_head_dim), dtype=torch.float32)
        self.compressed: torch.Tensor = key.new_empty(shape)

    def prepare(self, embedding: PartialRotaryEmbedding) -> _QsaBatch:
        ctx = get_forward_context()
        cached = ctx.layer_shared_cache.get(_QsaBatch)
        if isinstance(cached, _QsaBatch):
            return cached
        meta = ctx.metadata
        page_size, ratio = self.page_size, self.ratio
        kv = meta.kv_seq_lens
        if kv is None:
            raise ValueError("QSA requires device KV lengths")
        slots = meta.slot_mapping.long()
        prefill = not in_acl_graph() and slots.numel() != kv.numel()
        lengths = () if in_acl_graph() else meta.kv_seq_lens_host_values or ()
        maximum = max(lengths, default=0)
        sparse: _CannBatch | _PagedBatch | None = None
        aligned = False
        group_mapping = None
        positions = None
        token_positions = None
        if slots.numel() and (prefill or maximum > self.budget):
            offsets = meta.q_cu_seq_lens_host_values
            if not lengths or len(offsets) != len(lengths) + 1 or offsets[-1] != slots.numel():
                raise ValueError("QSA requires packed query offsets and KV lengths")
            if prefill:
                cu = meta.q_cu_seq_lens
                num_groups = 0
                aligned = True
                for length, (start, end) in zip(lengths, pairwise(offsets)):
                    prefix, remainder = divmod(length - end + start, ratio)
                    aligned &= remainder == 0
                    num_groups += (length + ratio - 1) // ratio - prefix
                token = torch.arange(slots.numel(), device=slots.device)
                req = torch.bucketize(token, cu[1:], right=True)
                token_positions = (kv - cu[1:])[req] + token
                # Chunks may begin inside the last group of a previous prefill.
                limit = (kv.long() + ratio - 1) // ratio
                ends = (limit - (kv - cu.diff()) // ratio).cumsum(0)
                token_to_group = (ends - limit)[req] + token_positions // ratio
                first = torch.searchsorted(token_to_group, torch.arange(num_groups, device=slots.device))
                slots, positions = slots[first], token_positions[first]
                group_mapping = token_to_group, ends - 1
            if maximum > self.budget:
                num_pages = (maximum + page_size - 1) // page_size
                if meta.block_table is not None:
                    table = meta.block_table[:, :num_pages]
                else:
                    ptr, indices = meta.paged_kv_indptr, meta.paged_kv_indices
                    if ptr.numel() != meta.q_cu_seq_lens.numel() or not indices.numel():
                        raise ValueError("QSA requires paged KV metadata")
                    source = ptr[:-1, None] + torch.arange(num_pages, device=ptr.device, dtype=ptr.dtype)
                    table = indices[source.masked_fill_(source >= ptr[1:, None], 0)]
                if self.use_cann:
                    sparse = _CannBatch(table, meta, token_positions)
                else:
                    visible = kv if token_positions is None else token_positions + 1
                    logical = torch.arange(maximum, device=table.device)
                    page_ids, offsets_in_page = logical // page_size, logical % page_size
                    requests: list[_RequestPages] = []
                    for request, (length, (start, end)) in enumerate(zip(lengths, pairwise(offsets))):
                        physical = table[request, page_ids[:length]].long() * page_size + offsets_in_page[:length]
                        groups = physical[: length // ratio * ratio : ratio] // ratio if length > self.budget else None
                        requests.append(_RequestPages(start, end, physical, groups))
                    sparse = _PagedBatch(meta.slot_mapping, requests, visible, visible // ratio, logical)
        slots = slots.masked_fill(slots < 0, self.keys.size(0) * page_size)
        pages = slots // page_size
        prefill_groups = (*group_mapping, pages[group_mapping[1]]) if group_mapping is not None else None
        if positions is None:
            positions = kv - 1
        reset = None
        if not aligned:
            offset = slots % ratio
            positions = (positions - offset).clamp_min_(0)
            reset = offset == 0
        query_positions = kv - 1 if token_positions is None else token_positions
        key_rope = embedding.coefficients(embedding.cos_sin_cache.index_select(0, positions))
        query_rope = (
            embedding.coefficients(embedding.cos_sin_cache.index_select(0, query_positions))
            if sparse is not None
            else key_rope
        )
        batch = _QsaBatch(slots // ratio, pages, reset, key_rope, query_rope, prefill_groups, sparse)
        ctx.layer_shared_cache[_QsaBatch] = batch
        return batch

    def update_index(
        self,
        batch: _QsaBatch,
        key: torch.Tensor,
        norm: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        pooled = (
            self.partial.new_zeros((batch.pages.numel(), key.size(-1)))
            if batch.reset is None
            else self.partial.index_select(0, batch.pages).masked_fill_(batch.reset[:, None], 0)
        )
        if batch.prefill is None:
            pooled.add_(key)
            self.partial.index_copy_(0, batch.pages, pooled)
        else:
            token_to_group, tails, write_pages = batch.prefill
            pooled.index_add_(0, token_to_group, key.float())
            self.partial.index_copy_(0, write_pages, pooled[tails])
        normalized = norm(pooled.div_(self.ratio).to(key.dtype))
        rotated = partial_rotary_embedding(normalized.unsqueeze(1), *batch.key_rope)
        self.compressed.flatten(0, 1).index_copy_(0, batch.groups, rotated)

    def _gather_kv(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.nz:
            pages, offsets_in_page = slots // self.page_size, slots % self.page_size
            shape = (*slots.shape, -1, self.head_dim)
            key = self.keys[pages, :, offsets_in_page, :].reshape(shape)
            value = self.values[pages, :, offsets_in_page, :].reshape(shape)
        else:
            key = self.keys.flatten(0, 1)[slots]
            value = self.values.flatten(0, 1)[slots]
        return key.transpose(-3, -2), value.transpose(-3, -2)

    def attend(
        self,
        batch: _CannBatch | _PagedBatch,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
    ) -> torch.Tensor:
        k = k.view(k.size(0), -1, self.head_dim).contiguous()
        v = v.view_as(k).contiguous()
        reshape_paged_cache(batch.slots, k, v, self.keys, self.values)
        if isinstance(batch, _CannBatch):
            return batch.attend(self, q.view(q.size(0), -1, self.head_dim), index_q)
        output = torch.empty_like(q)
        queries = q.view(q.size(0), k.size(1), -1, self.head_dim)
        ratio = self.ratio
        for request in batch.requests:
            start, end, slots = request.start, request.end, request.slots
            candidates = (
                self._gather_kv(slots)
                if request.groups is None
                else self.compressed.flatten(0, 2).index_select(0, request.groups)
            )
            for first in range(start, end, 32):
                stop = min(first + 32, end)
                query_slice = slice(first, stop)
                lengths = batch.visible[query_slice, None]
                if isinstance(candidates, tuple):
                    key, value = candidates
                    valid = batch.logical[: slots.numel()] < lengths
                else:
                    complete = batch.complete[query_slice, None]
                    scores = (index_q[query_slice] @ candidates.T).float().relu_().sum(1)
                    scores.masked_fill_(batch.logical[: scores.size(1)] >= complete, -torch.inf)
                    chosen = scores.topk(self.budget // ratio, sorted=False).indices
                    offsets = batch.logical[:ratio]
                    tokens = (chosen.unsqueeze(-1) * ratio + offsets).flatten(1)
                    # The unfinished group is always visible but never competes for top-k.
                    boundary = complete * ratio
                    tail = boundary + offsets[:-1]
                    valid = torch.cat((tokens < boundary, tail < lengths), dim=1)
                    physical = slots[torch.cat((tokens, tail), dim=1).masked_fill_(~valid, 0)]
                    key, value = self._gather_kv(physical)
                logits = (queries[query_slice] @ key.transpose(-1, -2)).float().mul_(self.scale)
                weights = logits.masked_fill_(~valid[:, None, None], -torch.inf).softmax(-1)
                output[query_slice] = (weights.to(value.dtype) @ value).reshape(stop - first, -1)
        return output
