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

from typing import cast

import pytest
import torch
import xllm_kernel

from tests.python.model_config_test_utils import (
    StateDict,
    qwen3_draft_config,
    qwen3_draft_weights,
)
from xllm.python.models.qwen3_dflash import DFlashQwen3Model
from xllm.python.models.qwen3_dspark import Qwen3DSparkForCausalLM


@pytest.mark.parametrize("causal", [False, True])
def test_windowed_dspark_keeps_checkpoint_block_visibility(causal: bool) -> None:
    config = qwen3_draft_config(markov_rank=2, sliding_window=2048, causal=causal)
    model = Qwen3DSparkForCausalLM(config, {}, torch.device("cpu"))
    attention = cast("DFlashQwen3Model", model.model).layers[0].self_attn
    assert (attention.sliding_window, attention.causal) == (2048, causal)


def test_checkpoint_loads_dspark_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xllm_kernel, "prepare_row_parallel_weight", lambda weight: (weight, False))
    model = Qwen3DSparkForCausalLM(qwen3_draft_config(markov_rank=2), {}, torch.device("cpu"))
    tensors = {
        **qwen3_draft_weights(),
        "markov_head.markov_w1.weight": torch.full((8, 2), 8.0),
        "markov_head.markov_w2.weight": torch.full((8, 2), 9.0),
    }
    model.load_weights([StateDict(tensors)])
    for name in ("markov_w1", "markov_w2"):
        key = f"markov_head.{name}.weight"
        torch.testing.assert_close(model.get_parameter(key), tensors[key])
