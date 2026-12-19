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

from typing import TYPE_CHECKING

import torch

from xllm.python import distributed

if TYPE_CHECKING:
    from xllm_runtime import SampleOutput, SamplingParameters

    from xllm.python.layers.linear import ColumnParallelLinear


@torch.inference_mode()
def greedy_sample(
    head: ColumnParallelLinear,
    tp_rank: int,
    hidden: torch.Tensor,
    draft: torch.Tensor | None,
    min_tokens: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    logits = head.project_shard(hidden)
    shard_width = logits.size(-1)
    shard_start = tp_rank * shard_width
    if min_tokens is not None:
        stop_ids, remaining = min_tokens
        width = logits.size(0) // remaining.numel()
        local_ids = stop_ids - shard_start if shard_start else stop_ids
        owned = (local_ids >= 0) & (local_ids < shard_width)
        columns = 0 if width == 1 else torch.arange(width, device=logits.device, dtype=remaining.dtype)
        blocked = (remaining.reshape(-1, 1) > columns).unsqueeze(-1) & owned.unsqueeze(1)
        ids = local_ids.clamp(0, shard_width - 1).unsqueeze(1).expand_as(blocked)
        penalties = torch.zeros_like(blocked, dtype=logits.dtype).masked_fill_(blocked, -torch.inf)
        logits.view(-1, width, shard_width).scatter_add_(-1, ids, penalties)

    tp_size = head.tp_size
    if tp_size == 1:
        tokens = logits.argmax(dim=-1)
    else:
        scores, tokens = logits.max(dim=-1)
        if shard_start:
            tokens.add_(shard_start)
        candidates = torch.stack((scores.float(), tokens.float()), dim=-1)
        candidates = distributed.tp_all_gather(candidates, dim=0, world_size=tp_size).view(tp_size, -1, 2)
        choices = candidates[..., 0].argmax(dim=0, keepdim=True)
        tokens = candidates[..., 1].gather(0, choices).squeeze(0).long()
    if draft is None:
        return tokens
    from xllm_runtime import greedy_rejection_sample

    return greedy_rejection_sample(draft, tokens.view(-1, draft.size(1) + 1))


def sample(
    logits: torch.Tensor,
    params: SamplingParameters,
    draft: torch.Tensor | None,
    proposal: torch.Tensor | None,
) -> SampleOutput:
    from xllm_runtime import SampleOutput, greedy_rejection_sample

    if draft is None:
        raw = logits.log_softmax(-1, dtype=torch.float32) if params.logprobs else None
        params.process_logits(logits)
        tokens = logits.argmax(dim=-1) if params.greedy else params.gumbel_sample(logits)
    elif params.greedy:
        logits, raw = params.prepare_target_logits(draft, logits)
        tokens = greedy_rejection_sample(draft, logits.argmax(dim=-1))
    else:
        return params.rejection_sample(draft, proposal, logits)

    output = SampleOutput(tokens)
    if raw is not None:
        indices = tokens if draft is None else tokens.long().clamp_min(0)
        scores = raw.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        if draft is not None:
            scores.masked_fill_(tokens < 0, 0)
        output.logprobs = scores
        if (top_k := params.max_top_logprobs) > 0:
            output.top_logprobs, output.top_tokens = raw.topk(min(top_k, raw.size(-1)))
    return output
