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

import torch
from torch import nn

from xllm_omni.python.dit.models.transformers.flux import FluxTransformer, _StepCondition, joint_block, single_block


class _FluxCacheBlock(nn.Module):
    def __init__(self, block: nn.Module, index: int, *, single: bool) -> None:
        super().__init__()
        self.block = block
        self.index = index
        self.single = single

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        rotary: tuple[torch.Tensor, torch.Tensor],
        step: _StepCondition,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Pattern_1 tracks image and text residuals separately across both streams.
        if self.single:
            prefix = encoder_hidden_states.size(1)
            states = torch.cat((encoder_hidden_states, hidden_states), dim=1)
            states = single_block(self.block, states, step.single[self.index], rotary)
            return states[:, :prefix], states[:, prefix:]
        image, text = joint_block(self.block, hidden_states, encoder_hidden_states, *step.joint[self.index], rotary)
        return text, image


class FluxCacheStack(nn.Module):
    """Expose the two FLUX.1 streams as one ordered list of cacheable blocks."""

    def __init__(self, transformer: FluxTransformer) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _FluxCacheBlock(block, index, single=single)
            for single, blocks in (
                (False, transformer.transformer_blocks),
                (True, transformer.single_transformer_blocks),
            )
            for index, block in enumerate(blocks)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        rotary: tuple[torch.Tensor, torch.Tensor],
        step: _StepCondition,
    ) -> torch.Tensor:
        for block in self.blocks:
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states, rotary=rotary, step=step)
        return hidden_states
