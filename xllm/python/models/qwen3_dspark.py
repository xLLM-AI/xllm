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
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from xllm.python.model_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.dspark import DSparkForCausalLMBase
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3Model,
    load_draft_lm_head,
)

if TYPE_CHECKING:
    from typing_extensions import Self

    from xllm.python.models.minimax_m3_dspark import MiniMaxM3DSparkModel


@dataclass
class Qwen3DSparkConfig(DFlashQwen3Config):
    supports_reduced_draft_vocab: ClassVar[bool] = True

    markov_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Self:
        cfg = super().from_dict(d, parallel_config)
        cfg.markov_rank = int(d.get("markov_rank", 0))
        return cfg

    def validate(self) -> None:
        super().validate()
        if self.markov_rank <= 0:
            raise ValueError("Qwen3 DSpark requires markov_rank > 0")


class Qwen3DSparkForCausalLM(DSparkForCausalLMBase):
    config_cls: type[Qwen3DSparkConfig] = Qwen3DSparkConfig
    model_cls: type[torch.nn.Module] = DFlashQwen3Model
    weight_loader = partial(ScopedWeightLoader, src_prefixes=("", "model."))

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        cfg = self.config_cls.from_dict(config, parallel_config)
        cfg.validate()
        super().__init__(
            vocab_size=cfg.vocab_size,
            draft_vocab_size=cfg.draft_vocab_size,
            markov_rank=cfg.markov_rank,
            dtype=cfg.dtype,
            device=device,
        )
        self.cfg = cfg
        self.model = self.model_cls(cfg, device)
        self.lm_head = None

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = self.weight_loader(state_dicts)
        model = cast("DFlashQwen3Model | MiniMaxM3DSparkModel", self.model)
        model.load_weights(weights)
        head = load_draft_lm_head(model, weights)
        if head is not None:
            self.lm_head = head
        for name in ("markov_w1", "markov_w2"):
            weights.load_tensor(getattr(self.markov_head, name).weight, f"markov_head.{name}.weight")
