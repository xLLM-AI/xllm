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

from typing import Any

import torch
from xllm_kernel.ops.speculative import GREEDY_PREFIX_VERIFY, greedy_prefix_verify

from xllm.python.sampling.logits_processor import process_logits
from xllm.python.sampling.sampler import gumbel_sample


def greedy_prefix(draft_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    prefix = target_ids[:, :-1]
    if target_ids.device.type == "npu" and GREEDY_PREFIX_VERIFY.prepared is not None:
        return greedy_prefix_verify(draft_ids, prefix, target_ids[:, -1:]).long()
    rejected = (draft_ids != prefix).cumsum(dim=1)
    return torch.cat((target_ids[:, :1], target_ids[:, 1:].masked_fill(rejected > 0, -1)), dim=1)


def select_position(values: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    return values.gather(1, position[..., None].expand(-1, 1, values.size(-1))).squeeze(1)


def rejection_sample(proposal: tuple[torch.Tensor, ...], logits: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
    draft_ids = proposal[0]
    draft_length = draft_ids.size(1)
    process_logits(logits, params, draft_ids)
    if "random" not in params:
        tokens = greedy_prefix(draft_ids, logits.argmax(-1))
    elif "seeds" in params:
        tokens = greedy_prefix(draft_ids, gumbel_sample(logits, params))
    else:
        prefix = logits[:, :-1]
        normalizer = prefix.float().logsumexp(-1)
        ratio = prefix.gather(-1, draft_ids[..., None]).squeeze(-1).float() - normalizer
        draft_lse = proposal[1].logsumexp(-1) if len(proposal) == 2 else None
        if draft_lse is not None:
            ratio -= proposal[1].gather(-1, draft_ids[..., None]).squeeze(-1) - draft_lse
        elif len(proposal) == 4:
            ratio -= proposal[3]
        accepted = torch.rand_like(ratio).log_() < ratio
        first = torch.nn.functional.pad(accepted.int(), (0, 1)).argmin(1, keepdim=True)
        final = select_position(logits, first).float()
        rejected = first < draft_length
        column = first.clamp_max(draft_length - 1)
        if len(proposal) == 1:
            index = draft_ids.gather(1, column)
            final.scatter_(1, index, final.gather(1, index).masked_fill(rejected, -torch.inf))
        else:
            final.sub_(torch.where(rejected, normalizer.gather(1, column), 0))
            log_q = select_position(proposal[1], column)
            if draft_lse is not None:
                log_q.sub_(draft_lse.gather(1, column))
                support = None
                values = final
            else:
                support = select_position(proposal[2], column)
                values = final.gather(1, support)
            # log(max(p - q, 0)); the bonus row has no proposal mass.
            log_q.masked_fill_(~rejected, -torch.inf)
            values.add_((log_q - values).nan_to_num_(nan=0).clamp_max_(0).exp_().neg_().log1p_())
            if support is not None:
                final.scatter_(1, support, values)
        correction = gumbel_sample(final, {})
        tokens = torch.nn.functional.pad(draft_ids, (0, 1), value=-1)
        tokens.masked_fill_(torch.arange(draft_length + 1, device=logits.device) >= first, -1)
        tokens.scatter_(1, first, correction[:, None])
        if "do_sample" in params:
            tokens = torch.where(params["do_sample"][:, None], tokens, greedy_prefix(draft_ids, logits.argmax(-1)))
    return tokens
