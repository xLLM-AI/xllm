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

"""Speculative decode orchestration for Python model executors."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any
from weakref import proxy

import torch

from xllm.python.model_executor.runners.base import ForwardOutput
from xllm.python.model_executor.spec_decode.draft_vocab_mapping import DraftVocabMapping
from xllm.python.model_executor.spec_decode.rejection_sampler import greedy_prefix, rejection_sample
from xllm.python.sampling.sampler import PENALTIES, SamplingBatch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.model_executor.executor import ModelExecutor


_DISTRIBUTION = ("random", "do_sample", "temperatures", "min_p", "top_k", "top_p")


_GREEDY_PARAMS = frozenset(("min_token_ids", "min_tokens_remaining", "min_token_positions"))


class SpeculativeDecodeRunner:
    def __init__(
        self,
        draft: ModelExecutor,
        target: ModelExecutor,
        proposer: type | None,
    ) -> None:
        capture = getattr(target.execution_model, "aux_hidden_capture", None)
        if capture is None or not capture.enabled:
            raise ValueError("Block diffusion requires captured target hidden states")
        self.draft = draft
        self.target = proxy(target)
        self.mapping = DraftVocabMapping(draft.model, target.config["vocab_size"])
        self.proposer = proposer(draft, self.mapping) if proposer else None
        self.proposal_fields = self.proposer.sampling_fields if self.proposer else PENALTIES
        if draft.config.get("enable_probabilistic_draft"):
            self.proposal_fields += _DISTRIBUTION

    @torch.inference_mode()
    def draft_forward(
        self, query: torch.Tensor, hidden: torch.Tensor, params: dict[str, Any]
    ) -> tuple[torch.Tensor, ...]:
        scores = {key: params[key] for key in self.proposal_fields if key in params}
        self.mapping.map_penalties(scores)
        batch = SamplingBatch(self.draft.model, hidden, scores)
        if self.proposer is None:
            ids = batch.model.sync_sample(batch.greedy_sample(), scores)
            return (self.mapping.to_target(ids),)
        anchors = query.view(hidden.size(0), -1)[:, 0].long()
        proposal = self.proposer.propose(anchors, batch, retain="random" in scores and "seeds" not in params)
        if not scores:
            batch.model.sync_sample(proposal[0], scores)
        return proposal

    @torch.inference_mode()
    def target_forward(
        self,
        hidden: torch.Tensor,
        params: dict[str, Any],
        proposal: tuple[torch.Tensor, ...] = (),
    ) -> ForwardOutput:
        batch = SamplingBatch(self.target.model, hidden, params)
        if params.keys() <= _GREEDY_PARAMS:
            ids = batch.greedy_sample()
            tokens = greedy_prefix(proposal[0], ids) if proposal else ids.squeeze(1)
            return ForwardOutput(batch.model.sync_sample(tokens, params))
        logits = batch.logits().squeeze(1)
        raw = logits.log_softmax(-1, dtype=torch.float32) if "max_top_logprobs" in params else None
        if proposal:
            tokens = batch.model.sync_sample(rejection_sample(proposal, logits, params), params)
        else:
            tokens = batch.sample(logits)
        if "rerank_token_ids" in params:
            no, yes = params["rerank_token_ids"]
            pair = torch.stack((logits[..., no], logits[..., yes]), -1)
            return ForwardOutput(tokens, pair.log_softmax(-1, dtype=torch.float32)[..., 1].exp().view_as(tokens))
        if raw is not None:
            scores = raw.gather(-1, tokens.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            scores.masked_fill_(tokens < 0, 0)
            k = params["max_top_logprobs"]
            return (
                ForwardOutput(tokens, scores, *raw.topk(min(k, raw.size(-1)))) if k else ForwardOutput(tokens, scores)
            )
        return ForwardOutput(tokens)

    @torch.inference_mode()
    def draft_extend(
        self,
        context: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        accepted: torch.Tensor | None,
        layer_synchronizer: Any = None,
        *,
        swa: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        tail: Sequence[int] = (),
    ) -> None:
        if accepted is not None:
            slots = slots.flatten().masked_fill(accepted.flatten() < 0, -1)
        elif swa is not None:
            blocks, offsets, lengths = swa
            page_size = self.draft.attention_backend.page_size
            if tail:
                count = sum(tail)
                if not count:
                    return
                sizes = torch.as_tensor(tail, device=positions.device, dtype=offsets.dtype)
            else:
                count = positions.numel()
                sizes = offsets.diff()
            blocks = blocks.to(positions.device, non_blocking=True)
            requests = torch.repeat_interleave(sizes, output_size=count)
            indices = torch.arange(count, device=positions.device)
            if tail:
                indices += (offsets[1:] - sizes.cumsum(0))[requests]
                context = context.index_select(0, indices)
                positions = positions.index_select(0, indices)
            logical = indices + (lengths - offsets[1:])[requests]
            pages = (logical // page_size) % blocks.size(1)
            block_ids = blocks[requests, pages]
            torch._assert_async((block_ids >= 0).all(), "Invalid context KV block")
            slots = (block_ids * page_size + logical % page_size).int()
        if not self.draft.write_context_kv(
            context, positions, slots, layer_synchronizer, is_decode=accepted is not None
        ):
            raise RuntimeError("Failed to record draft context KV completion")

    @torch.inference_mode()
    def run(
        self,
        target: tuple[torch.Tensor, torch.Tensor, AttentionMetadata, bool, bool],
        params: dict[str, Any],
        is_graph_warmup: bool,
        draft: tuple[Any, ...],
        indices: torch.Tensor | None,
    ) -> tuple[ForwardOutput, float, float, float, float]:
        start = perf_counter()
        tokens, positions, metadata, use_cp, mixed_dp = target
        target_start = start
        if draft:
            query, draft_positions, draft_metadata = draft
            draft_hidden = self.draft.execute(
                query, draft_positions, draft_metadata, is_graph_warmup=is_graph_warmup, mixed_dp=mixed_dp
            )
            draft_time = perf_counter() - start
            steps = self.target.num_speculative_tokens
            batch = tokens.numel() // (steps + 1)
            candidates = self.draft_forward(query, draft_hidden.unflatten(0, (batch, -1))[:, -steps:], params)
            tokens.view(batch, -1)[:, 1:].copy_(candidates[0])
            target_start = perf_counter()
        hidden, context, *_ = self.target.execute(
            tokens, positions, metadata, is_graph_warmup=is_graph_warmup, use_cp=use_cp, mixed_dp=mixed_dp
        )
        target_end = perf_counter()
        if draft:
            result = self.target_forward(hidden.unflatten(0, (batch, -1)), params, candidates)
            validation = perf_counter() - target_end
            self.draft_extend(context, positions, metadata.slot_mapping, result.next_tokens)
            target_time = target_end - target_start
            return result, target_start - start, target_time, validation, draft_time + target_time
        self.draft_extend(context, positions, metadata.slot_mapping, None)
        extend_end = perf_counter()
        if indices is not None:
            indices = indices.long()
            if "min_token_positions" in params:
                params["min_tokens_remaining"] = params["min_token_positions"] - positions.index_select(0, indices)
            result = self.target_forward(hidden.index_select(0, indices).unsqueeze(1), params)
            result = result._replace(prefill_hidden=context.index_select(0, indices))
        else:
            result = ForwardOutput()
        extend = extend_end - target_end
        return result, extend, perf_counter() - start - extend, 0.0, target_end - start
