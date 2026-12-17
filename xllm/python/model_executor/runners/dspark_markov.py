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

"""Greedy DSpark sampling with a replicated Markov head on Ascend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from xllm.python.model_executor.runners.acl_graph import device_capture_lock

if TYPE_CHECKING:
    from xllm.python.models.dspark import DSparkMarkovHead


@dataclass
class _MarkovGraph:
    graph: torch.npu.NPUGraph
    logits: torch.Tensor
    anchors: torch.Tensor
    proposal: torch.Tensor


class DSparkMarkovSampler:
    """Own the greedy Markov graph and buffers for one replicated draft head."""

    def __init__(self, head: DSparkMarkovHead) -> None:
        from xllm_kernel.ops.speculative.dspark_markov import prepare_greedy_markov_argmax

        self._head = head
        self._graphs: dict[tuple[int, int], _MarkovGraph] = {}
        prepare_greedy_markov_argmax()

    @classmethod
    def for_device(cls, head: DSparkMarkovHead, device: torch.device) -> DSparkMarkovSampler | None:
        if device.type != "npu" or not torch.npu.get_device_name(device).startswith("Ascend910_93"):
            return None
        return cls(head)

    def _sample(self, logits: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        from xllm_kernel.ops.speculative.dspark_markov import PARTIAL_RECORD_SIZE, VOCAB_TILE, greedy_markov_argmax

        rows, steps, vocab = logits.shape
        parts = (vocab + VOCAB_TILE - 1) // VOCAB_TILE
        workspace = logits.new_empty((rows, parts, PARTIAL_RECORD_SIZE), dtype=torch.float32)
        tokens = previous.new_empty((rows, steps))
        for step, scores in enumerate(logits.unbind(1)):
            bias = self._head.bias(previous)
            previous = greedy_markov_argmax(scores, bias, workspace, tokens[:, step])
        return tokens

    @torch.inference_mode()
    def __call__(self, logits: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor | None:
        from xllm_kernel.ops.speculative.dspark_markov import MAX_PARTS, VOCAB_TILE

        rows, steps, vocab = logits.shape
        if not 0 < rows <= 64 or not 0 < vocab <= MAX_PARTS * VOCAB_TILE or logits.dtype != torch.bfloat16:
            return None
        bucket = 1 << (rows - 1).bit_length()
        key = (bucket, steps)
        entry = self._graphs.get(key)
        if entry is None:
            # This graph only uses the embedded draft's replicated Markov weights.
            # Keep its buffers in a separate pool from the model's forward graphs.
            with device_capture_lock(logits.device):
                caller = torch.npu.current_stream(logits.device)
                stream = torch.npu.Stream(device=logits.device)
                stream.wait_stream(caller)
                graph = torch.npu.NPUGraph()
                with torch.npu.stream(stream):
                    static_logits = logits.new_zeros((bucket, steps, vocab))
                    static_anchors = anchors.new_zeros(bucket)
                    self._sample(static_logits, static_anchors)
                    stream.synchronize()
                    with torch.npu.graph(graph, stream=stream):
                        proposal = self._sample(static_logits, static_anchors)
                caller.wait_stream(stream)
            entry = _MarkovGraph(graph, static_logits, static_anchors, proposal)
            self._graphs[key] = entry
        entry.logits[:rows].copy_(logits)
        entry.anchors[:rows].copy_(anchors)
        entry.graph.replay()
        return entry.proposal[:rows]
