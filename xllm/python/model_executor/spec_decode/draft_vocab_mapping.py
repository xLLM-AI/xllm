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
    def __init__(self, model: Any, target_vocab_size: int) -> None:
        self.vocab_size = target_vocab_size
        draft_vocab_size = model.cfg.draft_vocab_size
        self.ids: torch.Tensor | None = None
        if draft_vocab_size == self.vocab_size:
            return
        offsets = model.d2t
        if offsets is None or offsets.shape != (draft_vocab_size,):
            raise ValueError("Reduced vocabulary requires one d2t offset per draft token")
        ids = offsets.to(device="cpu", dtype=torch.long) + torch.arange(draft_vocab_size, device="cpu")
        if ids.min() < 0 or ids.max() >= self.vocab_size or ids.unique().numel() != draft_vocab_size:
            raise ValueError("d2t must map to distinct tokens in the target vocabulary")
        self.ids = ids.to(next(model.parameters()).device)
        self.inverse = self.ids.new_full((self.vocab_size + 1,), -1)
        self.inverse[self.ids] = torch.arange(draft_vocab_size, device=self.ids.device)

    def to_target(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens if self.ids is None else self.ids[tokens]

    def proposal(
        self, indices: torch.Tensor, scores: torch.Tensor | None, support: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        if support is None:
            tokens = self.to_target(indices)
            support = self.ids
        else:
            tokens = support.gather(-1, indices[..., None]).squeeze(-1)
        if scores is None:
            return (tokens,)
        torch.log_softmax(scores, -1, out=scores)
        if support is None:
            return tokens, scores
        return tokens, scores, support, scores.gather(-1, indices[..., None]).squeeze(-1)

    def map_penalties(self, params: dict[str, Any]) -> None:
        if self.ids is None:
            return
        if "logits_bias" in params:
            bias = params["logits_bias"].index_select(-1, self.ids)
            params["logits_bias"] = bias.masked_fill_(bias.amax(-1, keepdim=True).isneginf(), 0)
        if "prefix_tokens" in params:
            params["prefix_tokens"] = self.inverse[params["prefix_tokens"]]
        if "unique_token_ids" in params:
            mapped = self.inverse[params["unique_token_ids"]]
            counts = params.get("unique_token_counts")
            if counts is not None:
                params["unique_token_counts"] = counts.masked_fill(mapped < 0, 0)
            params["unique_token_ids"] = mapped
