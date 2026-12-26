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

from dataclasses import dataclass
from typing import Any

import torch

from xllm.python import distributed
from xllm.python.sampling.logits_processor import apply_penalties, mask_stop_tokens, process_logits

PENALTIES = (
    "logits_bias",
    "frequency_penalties",
    "presence_penalties",
    "repetition_penalties",
    "unique_token_ids",
    "unique_token_counts",
    "unique_token_ids_lens",
)


@dataclass(slots=True)
class SamplingBatch:
    model: Any
    hidden: torch.Tensor
    params: dict[str, Any]

    def logits(self) -> torch.Tensor:
        return self.model.compute_logits(self.hidden.flatten(0, 1), None).view(*self.hidden.shape[:2], -1)

    def greedy_sample(self) -> torch.Tensor:
        hidden, params = self.hidden, self.params
        if "logits_bias" in params or "unique_token_ids" in params:
            logits = self.logits()
            apply_penalties(logits, params)
            size = 1
        else:
            logits, size = self.model.greedy_logits(hidden.flatten(0, 1))
            logits = logits.view(*hidden.shape[:2], -1)
        offset = distributed.tp_rank(logits.device) * logits.size(-1) if size > 1 else 0
        if "min_token_ids" in params:
            mask_stop_tokens(logits, params, offset)
        if size == 1:
            return logits.argmax(dim=-1)
        scores, tokens = logits.max(dim=-1)
        global_ids = tokens + offset
        candidates = torch.stack((scores.float(), global_ids.float()), dim=-1)
        candidates = distributed.tp_all_gather(candidates, dim=-1, world_size=size).unflatten(-1, (-1, 2))
        choices = candidates[..., 0].argmax(dim=-1, keepdim=True)
        return candidates[..., 1].gather(-1, choices).squeeze(-1).long()

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        batch_size, vocab = logits.shape
        if not self.params:
            return logits.argmax(1)
        grouped = logits.view(batch_size, 1, vocab)
        process_logits(grouped, self.params)
        tokens = gumbel_sample(grouped, self.params).squeeze(1) if "random" in self.params else logits.argmax(1)
        return self.model.sync_sample(tokens, self.params)

    def categorical(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if "random" not in self.params:
            return scores, None
        if "temperatures" in self.params:
            temperature = self.params["temperatures"].float()
            scores.div_(temperature.masked_fill(temperature == 0, 1).view(-1, *([1] * (scores.ndim - 1))))
        noise = gumbel_noise(scores.select(-2, 0), self.params)
        return scores.log_softmax(-1), self.model.sync_sample(noise, self.params)


def sampling_seed(seed: int, offset: int) -> int:
    mask = (1 << 64) - 1
    value = (seed + offset * 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def gumbel_noise(reference: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
    noise = torch.empty(reference.shape, device=reference.device, dtype=torch.float32)
    mixed = params.get("do_sample")
    if "seeds" in params:
        generator = torch.Generator(device=reference.device)
        offsets = params["seed_offsets"].tolist()
        random = mixed.tolist() if mixed is not None else None
        for i, seed in enumerate(params["seeds"].tolist()):
            if random is not None and not random[i]:
                noise[i].fill_(1)
                continue
            for j, token_noise in enumerate(noise[i]):
                if seed != -1:
                    generator.manual_seed(sampling_seed(seed, offsets[i] + j))
                token_noise.exponential_(generator=generator if seed != -1 else None)
    else:
        noise.exponential_()
        if mixed is not None:
            noise.masked_fill_(~mixed[:, None, None], 1)
    return noise.clamp_min_(torch.finfo(torch.float32).tiny).log_()


def gumbel_sample(logits: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
    noise = gumbel_noise(logits, params)
    return torch.sub(logits, noise, out=noise).argmax(-1)
