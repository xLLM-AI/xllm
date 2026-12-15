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

"""DFlash2 token-block convolution used around attention and MLP blocks."""

from __future__ import annotations

import torch
import torch.nn as nn


class DFlash2GroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        num_decode_tokens_per_req: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_decode_tokens_per_req = num_decode_tokens_per_req
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.empty(2, taps, hidden_size, dtype=dtype, device=device))
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            dtype=dtype,
            device=device,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.size(0) % self.num_decode_tokens_per_req:
            message = "DFlash2 convolution rows must contain complete sequence blocks"
            raise ValueError(message)
        coefficients = self.kernel_projection(hidden_states).view(
            hidden_states.size(0),
            2,
            self.taps,
            self.num_groups,
        )
        return self._convolve(hidden_states, coefficients[:, 0], side=0), coefficients[:, 1]

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, side=1)

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        blocks = hidden_states.view(num_tokens, self.num_groups, self.group_size)
        coefficients = self.base_kernel[side].view(1, self.taps, self.num_groups, self.group_size) + delta.unsqueeze(-1)
        output = coefficients[:, 0] * blocks
        positions = (
            torch.arange(num_tokens, dtype=torch.long, device=hidden_states.device) % self.num_decode_tokens_per_req
        )

        for tap in range(1, min(self.taps, self.num_decode_tokens_per_req, num_tokens)):
            valid = positions[tap:].ge(tap).view(num_tokens - tap, 1, 1).to(hidden_states.dtype)
            output[tap:].add_(coefficients[tap:, tap] * blocks[:-tap] * valid)
        return output.flatten(start_dim=1)
