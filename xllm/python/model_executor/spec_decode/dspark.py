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

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import torch
from xllm_kernel.ops.speculative import dspark_markov

from xllm.python.sampling.sampler import PENALTIES, SamplingBatch

if TYPE_CHECKING:
    from xllm.python.model_executor.spec_decode.draft_vocab_mapping import DraftVocabMapping


class DSparkProposer:
    sampling_fields = PENALTIES

    def __init__(self, executor: Any, mapping: "DraftVocabMapping") -> None:
        self.head = executor.model.markov_head
        if self.head.markov_w1.num_embeddings < mapping.vocab_size:
            raise ValueError("Markov embeddings must cover the target vocabulary")
        self.mapping = mapping
        self.graph = None
        if executor.decode_graph_runner is None:
            return
        weight = self.head.markov_w1.weight
        if (
            weight.device.type == "npu"
            and weight.dtype == torch.bfloat16
            and self.head.markov_w2.out_features <= dspark_markov.MAX_PARTS * dspark_markov.VOCAB_TILE
            and torch.npu.get_device_name(weight.device).startswith("Ascend910_93")
            and find_spec("tilelang") is not None
        ):
            self.graph = executor.decode_graph_runner

    def _greedy(self, logits: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        rows, steps, vocab = logits.shape
        parts = (vocab + dspark_markov.VOCAB_TILE - 1) // dspark_markov.VOCAB_TILE
        workspace = logits.new_empty((rows, parts, dspark_markov.PARTIAL_RECORD_SIZE), dtype=torch.float32)
        tokens = previous.new_empty((rows, steps))
        for step, scores in enumerate(logits.unbind(1)):
            token = dspark_markov.greedy_markov_argmax(scores, self.head(previous), workspace, tokens[:, step])
            if step + 1 < steps:
                previous = self.mapping.to_target(token)

        return self.mapping.to_target(tokens)

    def propose(self, anchors: torch.Tensor, sampling: SamplingBatch, *, retain: bool) -> tuple[torch.Tensor, ...]:
        logits = sampling.logits()
        batch = logits.size(0)
        if self.graph is not None and not sampling.params and 0 < batch <= 64 and logits.dtype == torch.bfloat16:
            return (self.graph.run_proposal(logits, anchors, self._greedy),)
        path: list[torch.Tensor] = []
        scores = torch.empty_like(logits, dtype=torch.float32) if retain else None
        scratch = None
        if scores is None and "random" in sampling.params and logits.dtype != torch.float32:
            scratch = logits.new_empty((batch, logits.size(-1)), dtype=torch.float32)
        previous = anchors
        for step, unary in enumerate(logits.unbind(1)):
            values = torch.add(unary, self.head(previous), out=scratch if scores is None else scores[:, step])
            path.append(sampling.sample(values.unsqueeze(1)) if sampling.params else values.argmax(-1))
            if step + 1 < logits.size(1):
                previous = self.mapping.to_target(path[-1])
        return self.mapping.proposal(torch.stack(path, dim=1), scores)
