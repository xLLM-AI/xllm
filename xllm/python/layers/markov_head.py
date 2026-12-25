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

from typing import Any

import torch
from torch import nn

from xllm.python.model_loader import ScopedWeightLoader


class MarkovHead(nn.Module):
    def __init__(self, cfg: Any, device: torch.device) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(cfg.vocab_size, cfg.markov_rank, dtype=cfg.dtype, device=device)
        self.markov_w2 = nn.Linear(
            cfg.markov_rank,
            cfg.draft_vocab_size,
            bias=False,
            dtype=cfg.dtype,
            device=device,
        )

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        weights.load_tensor(self.markov_w1.weight, "markov_w1.weight")
        weights.load_tensor(self.markov_w2.weight, "markov_w2.weight")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(self.markov_w1(token_ids))
