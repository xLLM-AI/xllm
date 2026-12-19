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

from typing import Any, cast

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from xllm.python.model_config import ModelRuntime
from xllm.python.models.base import PyModelBase
from xllm.python.models.qwen3_dflash import validate_draft_config


def validate_dspark_config(cfg: PretrainedConfig, runtime: ModelRuntime) -> None:
    validate_draft_config(cfg, runtime, allow_reduced_vocab=True)
    if cfg.markov_rank <= 0:
        raise ValueError("DSpark requires markov_rank > 0")


class DSparkMarkovHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        draft_vocab_size: int,
        markov_rank: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, markov_rank, dtype=dtype, device=device)
        self.markov_w2 = nn.Linear(markov_rank, draft_vocab_size, bias=False, dtype=dtype, device=device)

    def bias(self, token_ids: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.markov_w2(self.markov_w1(token_ids)))


class DSparkForCausalLMBase(PyModelBase):
    def __init__(
        self,
        *,
        vocab_size: int,
        draft_vocab_size: int,
        markov_rank: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.markov_head = DSparkMarkovHead(
            vocab_size,
            draft_vocab_size,
            markov_rank,
            dtype,
            device,
        )

    def configure_runtime(self, config: dict[str, Any]) -> None:
        """Keep draft SWA writes separate from the target window."""
        config["private_swa_window"] = True

    def dspark_markov_bias(self, previous_token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_head.bias(previous_token_ids)
