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

from time import perf_counter
from typing import TYPE_CHECKING

import torch

from xllm.python.model_executor.spec_decode.dflash import DFlash2Proposer
from xllm.python.model_executor.spec_decode.dspark import DSparkProposer
from xllm.python.sampling.sampler import PENALTIES, SamplingBatch

if TYPE_CHECKING:
    from xllm.python.model_executor.executor import ModelExecutor
    from xllm.python.model_executor.spec_decode.draft_vocab_mapping import DraftVocabMapping


_PROPOSERS = {"dflash": None, "dflash2": DFlash2Proposer, "dspark": DSparkProposer}
_DISTRIBUTION = ("random", "do_sample", "temperatures", "min_p", "top_k", "top_p")


class ProposalSampler:
    def __init__(self, executor: ModelExecutor, mapping: DraftVocabMapping) -> None:
        proposer = _PROPOSERS[executor.config["speculative_algorithm"].lower()]
        self.mapping = mapping
        self.proposer = proposer(executor, mapping) if proposer else None
        self.proposal_fields = self.proposer.sampling_fields if self.proposer else PENALTIES
        if executor.config.get("enable_probabilistic_draft"):
            self.proposal_fields += _DISTRIBUTION

    def __call__(self, batch: SamplingBatch, query: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], float]:
        params = batch.params
        if params:
            batch.params = {key: params[key] for key in self.proposal_fields if key in params}
            self.mapping.map_penalties(batch.params)
        if self.proposer is None:
            ids = batch.model.sync_sample(batch.greedy_sample(), batch.params)
            return (self.mapping.to_target(ids),), perf_counter() - batch.sampling_start
        anchors = query.view(batch.hidden.size(0), -1)[:, 0].long()
        proposal = self.proposer.propose(anchors, batch, retain="random" in batch.params and "seeds" not in params)
        if not batch.params:
            batch.model.sync_sample(proposal[0], batch.params)
        return proposal, perf_counter() - batch.sampling_start
