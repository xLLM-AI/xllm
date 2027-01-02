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

"""Qwen3 DSpark draft model for the Python NPU executor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from xllm.python.layers.markov_head import MarkovHead
from xllm.python.model_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    load_draft_lm_head,
)

if TYPE_CHECKING:
    from typing_extensions import Self


@dataclass
class Qwen3DSparkConfig(DFlashQwen3Config):
    markov_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        cfg = super().from_dict(d, parallel_config)
        cfg.markov_rank = int(d.get("markov_rank", 0))
        if cfg.markov_rank <= 0:
            raise ValueError("Qwen3 DSpark requires markov_rank > 0")
        return cfg


class Qwen3DSparkForCausalLM(DFlashQwen3ForCausalLM):
    config_cls: type[DFlashQwen3Config] = Qwen3DSparkConfig

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__(config, parallel_config, device)
        self.markov_head = MarkovHead(self.cfg, device)

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = ScopedWeightLoader(state_dicts, src_prefixes=("", "model."))
        self.model.load_weights(weights)
        self.lm_head = load_draft_lm_head(weights, self.cfg, self.model.norm.weight.device)
        self.markov_head.load_weights(weights.with_prefix("markov_head."))
