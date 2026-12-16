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

    def forward(self, hidden_states: torch.Tensor, layer: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        blocks = hidden_states.view(-1, self.num_decode_tokens_per_req, self.num_groups, self.group_size)
        delta = self.kernel_projection(hidden_states).view(hidden_states.size(0), 2, self.taps, self.num_groups)
        hidden_states = self._convolve(blocks, delta, 0)
        return self._convolve(layer(hidden_states, *args).view_as(blocks), delta, 1)

    def _convolve(self, blocks: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        coefficients = self.base_kernel[side].view(self.taps, self.num_groups, self.group_size) + delta[
            :, side
        ].unsqueeze(-1)
        output = coefficients[:, 0].view_as(blocks) * blocks
        for tap in range(1, min(self.taps, self.num_decode_tokens_per_req)):
            output[:, tap:].addcmul_(coefficients[:, tap].view_as(blocks)[:, tap:], blocks[:, :-tap])
        return output.view(-1, self.num_groups * self.group_size)
