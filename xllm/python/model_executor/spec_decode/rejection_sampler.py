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

"""Verify linear proposals independently of the proposing model."""

from collections.abc import Sequence
from time import perf_counter
from typing import Any

import torch
from xllm_kernel.ops.speculative import GREEDY_PREFIX_VERIFY, greedy_prefix_verify

from xllm.python.model_executor.runners.base import ForwardOutput
from xllm.python.sampling.logits_processor import process_logits
from xllm.python.sampling.sampler import SamplingBatch, draw_tokens


def greedy_prefix(draft_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    prefix = target_ids[:, :-1]
    if target_ids.device.type == "npu" and GREEDY_PREFIX_VERIFY.prepared is not None:
        return greedy_prefix_verify(draft_ids, prefix, target_ids[:, -1:]).long()
    rejected = (draft_ids != prefix).cumsum(dim=1)
    target_ids[:, 1:].masked_fill_(rejected > 0, -1)
    return target_ids


def select_position(values: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    return values.gather(1, position[..., None].expand(-1, 1, values.size(-1))).squeeze(1)


def rejection_sample(proposal: Sequence[torch.Tensor], logits: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
    draft_ids = proposal[0]
    process_logits(logits, params, draft_ids)
    if "random" not in params or "seeds" in params:
        return greedy_prefix(draft_ids, draw_tokens(logits, params))

    draft_length = draft_ids.size(1)
    prefix = logits[:, :-1]
    normalizer = prefix.float().logsumexp(-1)
    ratio = prefix.gather(-1, draft_ids[..., None]).squeeze(-1).float().sub_(normalizer)
    if len(proposal) == 2:
        ratio -= proposal[1].gather(-1, draft_ids[..., None]).squeeze(-1)
    elif len(proposal) == 4:
        ratio -= proposal[3]
    accepted = torch.rand_like(ratio).log_() < ratio
    first = torch.nn.functional.pad(accepted.int(), (0, 1)).argmin(1, keepdim=True)
    final = select_position(logits, first).float()
    column = first.clamp_max(draft_length - 1)
    if len(proposal) == 1:
        index = draft_ids.gather(1, column)
        final.scatter_(1, index, final.gather(1, index).masked_fill_(first < draft_length, -torch.inf))
    else:
        bonus = first == draft_length
        final.sub_(normalizer.gather(1, column).masked_fill_(bonus, 0))
        log_q = select_position(proposal[1], column)
        if len(proposal) == 2:
            support = None
            values = final
        else:
            ids = proposal[2]
            support = ids.expand_as(log_q) if ids.ndim == 1 else select_position(ids, column)
            values = final.gather(1, support)
        # log(max(p - q, 0)); the bonus row has no proposal mass.
        log_q.masked_fill_(bonus, -torch.inf)
        values.add_(log_q.sub_(values).nan_to_num_(nan=0).clamp_max_(0).exp_().neg_().log1p_())
        if support is not None:
            final.scatter_(1, support, values)
    correction = draw_tokens(final, {"random": True})
    tokens = torch.nn.functional.pad(draft_ids, (0, 1), value=-1)
    tokens.masked_fill_(torch.arange(draft_length + 1, device=logits.device) >= first, -1)
    tokens.scatter_(1, first, correction[:, None])
    if "do_sample" in params:
        tokens = torch.where(params["do_sample"][:, None], tokens, greedy_prefix(draft_ids, logits.argmax(-1)))
    return tokens


_GREEDY_PARAMS = frozenset(("min_token_ids", "min_tokens_remaining", "min_token_positions"))


def sample(batch: SamplingBatch, proposal: Sequence[torch.Tensor] = ()) -> ForwardOutput:
    params = batch.params
    if params.keys() <= _GREEDY_PARAMS:
        ids = batch.greedy_sample()
        tokens = greedy_prefix(proposal[0], ids) if proposal else ids.squeeze(1)
        tokens = batch.model.sync_sample(tokens, params)
        return ForwardOutput(tokens, sampling_seconds=perf_counter() - batch.sampling_start)
    logits = batch.logits()
    rerank = None if proposal else params.get("rerank_token_ids")
    k = params.get("max_top_logprobs") if rerank is None else None
    raw = logits.squeeze(1).log_softmax(-1, dtype=torch.float32) if k is not None else None
    if proposal:
        tokens = batch.model.sync_sample(rejection_sample(proposal, logits, params), params)
    else:
        tokens = batch.sample(logits)
    scores = top_scores = top_tokens = None
    if raw is not None:
        indices = tokens.clamp_min(0) if proposal else tokens
        scores = raw.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        if proposal:
            scores.masked_fill_(tokens < 0, 0)
        if k:
            top_scores, top_tokens = raw.topk(min(k, raw.size(-1)))
    elif rerank is not None:
        no, yes = rerank
        pair = torch.stack((logits[:, 0, no], logits[:, 0, yes]), -1)
        scores = pair.log_softmax(-1, dtype=torch.float32)[..., 1].exp()
    return ForwardOutput(tokens, scores, top_scores, top_tokens, sampling_seconds=perf_counter() - batch.sampling_start)
