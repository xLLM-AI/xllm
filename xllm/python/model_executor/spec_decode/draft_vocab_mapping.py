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


class DraftVocabMapping:
    def __init__(self, model: Any, vocab_size: int) -> None:
        cfg = model.cfg
        self.vocab_size = vocab_size
        draft_vocab_size = getattr(cfg, "draft_vocab_size", None) or cfg.vocab_size
        self.ids: torch.Tensor | None = None
        if draft_vocab_size == vocab_size:
            return
        offsets = model.d2t
        if offsets is None or offsets.shape != (draft_vocab_size,):
            raise ValueError("Reduced vocabulary requires one d2t offset per draft token")
        ids = offsets.to(device="cpu", dtype=torch.long) + torch.arange(draft_vocab_size)
        if ids.min() < 0 or ids.max() >= vocab_size or ids.unique().numel() != draft_vocab_size:
            raise ValueError("d2t must map to distinct tokens in the target vocabulary")
        self.ids = ids.to(next(model.parameters()).device)
        self.inverse = self.ids.new_full((vocab_size,), -1)
        self.inverse[self.ids] = torch.arange(draft_vocab_size, device=self.ids.device)

    def to_target(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens if self.ids is None else self.ids[tokens]

    def scores(self, logits: torch.Tensor) -> torch.Tensor:
        output = logits.new_empty((*logits.shape[:2], self.vocab_size), dtype=torch.float32)
        return output if self.ids is None else output.fill_(-torch.inf)

    def logits_buffer(self, output: torch.Tensor) -> torch.Tensor | None:
        return output if self.ids is None else None

    def write_scores(self, output: torch.Tensor, values: torch.Tensor) -> None:
        if self.ids is not None:
            output.scatter_(1, self.ids.expand_as(values), values)

    def map_penalties(self, params: dict[str, Any]) -> None:
        if self.ids is None:
            return
        if "logits_bias" in params:
            bias = params["logits_bias"].index_select(-1, self.ids)
            params["logits_bias"] = bias.masked_fill_(bias.amax(-1, keepdim=True).isneginf(), 0)
        if "unique_token_ids" in params:
            mapped = self.inverse[params["unique_token_ids"]]
            counts = params.get("unique_token_counts")
            if counts is not None:
                params["unique_token_counts"] = counts.masked_fill(mapped < 0, 0)
            params["unique_token_ids"] = mapped
