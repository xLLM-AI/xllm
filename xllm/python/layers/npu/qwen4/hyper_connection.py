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
from torch import nn
from torch.nn import functional as F

from xllm.python.model_loader import ScopedWeightLoader

if TYPE_CHECKING:
    from xllm.python.models.qwen4 import Qwen4Config


class StreamNorm(nn.Module):
    """Normalize each residual stream independently with its own Gemma scale."""

    def __init__(self, cfg: Qwen4Config, device: torch.device) -> None:
        super().__init__()
        self.eps = cfg.rms_norm_eps
        self.weight = nn.Parameter(
            torch.empty(cfg.hc_count, cfg.hidden_size, dtype=cfg.dtype, device=device), requires_grad=False
        )

    def load_weights(self, state: ScopedWeightLoader, name: str) -> None:
        state.load_tensor(self.weight.flatten(), name)
        self.weight.add_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps) * self.weight


class HyperConnection(nn.Module):
    def __init__(self, cfg: Qwen4Config, device: torch.device, *, final: bool = False) -> None:
        super().__init__()
        self.norm = StreamNorm(cfg, device)
        self.rank = cfg.hc_lowrank
        self.count = cfg.hc_count
        stream_dim = cfg.hidden_size * self.count
        self.down = nn.Linear(
            stream_dim, self.rank if final else self.rank + self.count, bias=False, dtype=cfg.dtype, device=device
        )
        self.up = nn.Linear(self.rank, stream_dim, bias=False, dtype=cfg.dtype, device=device)

    def load_weights(self, state: ScopedWeightLoader) -> None:
        self.norm.load_weights(state, "hc_norm.weight")
        state.load_tensor(self.down.weight[: self.rank], "input_mix_weight_down.weight")
        if self.down.out_features > self.rank:
            state.load_tensor(self.down.weight[self.rank :], "block_inject_weight.weight")
        state.load_tensor(self.up.weight, "input_mix_weight_up.weight")

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self.norm(streams)
        projection = self.down(normalized.flatten(1)).float() / self.count
        low = F.silu(projection[:, : self.rank]).to(streams.dtype)
        gates = self.up(low).view_as(streams).float().sigmoid()
        mixed = (normalized.float() * gates).mean(1)
        return mixed.to(streams.dtype), projection[:, self.rank :]

    @staticmethod
    def inject(streams: torch.Tensor, output: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        weights = (2 * logits.sigmoid()).unsqueeze(-1)
        return torch.addcmul(streams.float(), output.float().unsqueeze(1), weights).to(streams.dtype)
