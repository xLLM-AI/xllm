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

import torch

from xllm.python.model_executor.runners.base import ForwardOutput
from xllm.python.model_executor.spec_decode.draft_vocab_mapping import DraftVocabMapping
from xllm.python.model_executor.spec_decode.proposal_sampler import ProposalSampler
from xllm.python.model_executor.spec_decode.rejection_sampler import sample

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.model_executor.executor import ExecutionMode, ModelExecutor


class SpeculativeDecodeRunner:
    def __init__(self, draft: ModelExecutor, target: ModelExecutor) -> None:
        vocab_size = target.config["vocab_size"]
        if draft.eager_runner.model.embed_tokens.weight.size(0) < vocab_size:
            raise ValueError("Draft embeddings must cover the target vocabulary")
        capture = getattr(target.eager_runner.model, "aux_hidden_capture", None)
        if capture is None or not capture.enabled:
            raise ValueError("Block diffusion requires captured target hidden states")
        projection = getattr(draft.eager_runner.model, "context_projection_weight", None)
        if projection is not None and projection.size(1) != capture.output_width(target.config["hidden_size"]):
            raise ValueError("Draft projection input width must match captured target hidden states")
        draft.sampler = ProposalSampler(draft, DraftVocabMapping(draft.model, vocab_size))
        target.sampler = sample
        self.steps = int(target.config["num_speculative_tokens"])
        self.draft = draft
        self.target = target

    @torch.inference_mode()
    def run(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        params: dict[str, Any],
        is_graph_warmup: bool,
        *,
        draft: tuple[torch.Tensor, torch.Tensor, AttentionMetadata] | None = None,
        indices: torch.Tensor | None = None,
        execution_mode: ExecutionMode = "auto",
    ) -> ForwardOutput:
        start = perf_counter()
        if draft is not None:
            query, draft_positions, draft_metadata = draft
            draft_hidden = self.draft.execute(
                query,
                draft_positions,
                draft_metadata,
                is_graph_warmup=is_graph_warmup,
                execution_mode="no_graph" if execution_mode == "no_graph" else "auto",
            )
            block = tokens.view(-1, self.steps + 1)
            candidates, draft_sampling = self.draft.sample(
                draft_hidden.unflatten(0, (block.size(0), -1))[:, -self.steps :], params, query
            )
            block[:, 1:].copy_(candidates[0])
            target_start = perf_counter()
        hidden, context, *_ = self.target.execute(
            tokens, positions, metadata, is_graph_warmup=is_graph_warmup, execution_mode=execution_mode
        )
        if draft is not None:
            result = self.target.sample(hidden.unflatten(0, (block.size(0), -1)), params, candidates)
            target_time = perf_counter() - target_start - result.sampling_seconds
            slots = metadata.slot_mapping.flatten().masked_fill(result.next_tokens.flatten() < 0, -1)
            self.draft.write_context_kv(context, positions, slots)
            return result._replace(
                draft_seconds=target_start - start, target_seconds=target_time, draft_sampling_seconds=draft_sampling
            )
        target_end = perf_counter()
        self.draft.write_context_kv(context, positions, metadata.slot_mapping)
        extend_end = perf_counter()
        if indices is not None:
            if "min_token_positions" in params:
                params["min_tokens_remaining"] = params["min_token_positions"] - positions.index_select(0, indices)
            result = self.target.sample(hidden.index_select(0, indices).unsqueeze(1), params)
            context = context.index_select(0, indices)
        else:
            result = ForwardOutput()
            context = None
        extend = extend_end - target_end
        target_time = perf_counter() - start - extend - result.sampling_seconds
        return result._replace(prefill_hidden=context, draft_seconds=extend, target_seconds=target_time)
