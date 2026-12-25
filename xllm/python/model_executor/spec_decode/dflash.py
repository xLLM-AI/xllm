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

from typing import TYPE_CHECKING, Any

import torch

from xllm.python.model_executor.spec_decode.rejection_sampler import select_position
from xllm.python.sampling.sampler import SamplingBatch

if TYPE_CHECKING:
    from xllm.python.model_executor.spec_decode.draft_vocab_mapping import DraftVocabMapping


class DFlash2Proposer:
    sampling_fields: tuple[str, ...] = ()

    def __init__(self, executor: Any, mapping: "DraftVocabMapping") -> None:
        self.mapping = mapping
        self.selector = executor.model.model.candidate_selector
        if executor.model.cfg.vocab_size < mapping.vocab_size:
            raise ValueError("DFlash2 selector codebooks must cover the target vocabulary")
        self.top_k = executor.model.cfg.selector_top_k

    def propose(self, anchors: torch.Tensor, batch: SamplingBatch, *, retain: bool) -> tuple[torch.Tensor, ...]:
        values, ids = batch.logits().topk(self.top_k, dim=-1)
        ids = self.mapping.to_target(ids)
        scores = values.float().unsqueeze(2) + self.selector(batch.hidden, ids, anchors)
        scores, noise = batch.categorical(scores)
        path: list[torch.Tensor] = []
        distributions: list[torch.Tensor] = []
        for step, edges in enumerate(scores.unbind(1)):
            candidates = select_position(edges, path[-1]) if path else edges[:, 0]
            if retain:
                distributions.append(candidates)
            if noise is not None:
                candidates = candidates - noise[:, step]
            path.append(candidates.argmax(-1, keepdim=True))
        indices = torch.stack(path, dim=1)
        tokens = ids.gather(2, indices).squeeze(-1)
        if not retain:
            return (tokens,)
        log_probs = torch.stack(distributions, dim=1)
        return tokens, log_probs, ids, log_probs.gather(2, indices).squeeze(-1)
