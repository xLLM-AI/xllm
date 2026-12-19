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
from typing import Any, cast

import torch
from transformers import PretrainedConfig, Qwen3Config

from xllm.python.model_config import ModelRuntime, model_args
from xllm.python.model_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.dspark import DSparkForCausalLMBase, validate_dspark_config
from xllm.python.models.qwen3_dflash import (
    DFlashQwen3Model,
    draft_kwargs,
    load_draft_lm_head,
)


def qwen3_dspark_config(config: dict[str, Any]) -> PretrainedConfig:
    return Qwen3Config(**draft_kwargs(Qwen3Config, config, markov_rank=config.get("dspark_markov_rank", 0)))


class Qwen3DSparkForCausalLM(DSparkForCausalLMBase):
    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        config = model_args(config)
        self.runtime = ModelRuntime.from_args(config, parallel_config)
        cfg = qwen3_dspark_config(config)
        validate_dspark_config(cfg, self.runtime)
        super().__init__(
            vocab_size=cfg.vocab_size,
            draft_vocab_size=cfg.draft_vocab_size,
            markov_rank=cfg.markov_rank,
            dtype=cfg.dtype,
            device=device,
        )
        self.cfg = cfg
        self.model = DFlashQwen3Model(cfg, self.runtime, device)
        self.lm_head = None

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = ScopedWeightLoader(state_dicts, src_prefixes=("", "model."))
        model = cast("DFlashQwen3Model", self.model)
        model.load_weights(weights)
        head = load_draft_lm_head(weights, self.cfg, self.runtime, model.norm.weight)
        if head is not None:
            self.lm_head = head
        weights.load_tensor(self.markov_head.markov_w1.weight, "markov_head.markov_w1.weight")
        weights.load_tensor(self.markov_head.markov_w2.weight, "markov_head.markov_w2.weight")
