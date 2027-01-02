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

import pytest
import torch
import xllm_kernel

from tests.python.model_config_test_utils import StateDict, qwen3_draft_config, split_parallel_config
from xllm.python.models.qwen3_dspark import Qwen3DSparkForCausalLM


@pytest.mark.parametrize("causal", [False, True])
def test_windowed_dspark_keeps_checkpoint_block_visibility(causal: bool) -> None:
    config = qwen3_draft_config(markov_rank=2, sliding_window=2048, causal=causal)
    model = Qwen3DSparkForCausalLM(*split_parallel_config(config), torch.device("cpu"))
    attention = model.model.layers[0].self_attn.attn
    assert (attention.sliding_window, attention.causal) == (2048, causal)


def test_checkpoint_loads_dspark_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        xllm_kernel,
        "prepare_row_parallel_weight",
        lambda weight: (weight, False),
        raising=False,
    )
    model = Qwen3DSparkForCausalLM(*split_parallel_config(qwen3_draft_config(markov_rank=2)), torch.device("cpu"))
    tensors = {
        "fc.weight": torch.eye(4),
        "hidden_norm.weight": torch.ones(4),
        "layers.0.input_layernorm.weight": torch.ones(4),
        "layers.0.post_attention_layernorm.weight": torch.ones(4),
        "layers.0.self_attn.q_norm.weight": torch.ones(4),
        "layers.0.self_attn.k_norm.weight": torch.ones(4),
        "layers.0.self_attn.q_proj.weight": torch.full((4, 4), 1.0),
        "layers.0.self_attn.k_proj.weight": torch.full((4, 4), 2.0),
        "layers.0.self_attn.v_proj.weight": torch.full((4, 4), 3.0),
        "layers.0.self_attn.o_proj.weight": torch.full((4, 4), 4.0),
        "layers.0.mlp.gate_proj.weight": torch.full((8, 4), 5.0),
        "layers.0.mlp.up_proj.weight": torch.full((8, 4), 6.0),
        "layers.0.mlp.down_proj.weight": torch.full((4, 8), 7.0),
        "norm.weight": torch.ones(4),
        "markov_head.markov_w1.weight": torch.full((8, 2), 8.0),
        "markov_head.markov_w2.weight": torch.full((8, 2), 9.0),
    }

    model.load_weights([StateDict(tensors)])

    torch.testing.assert_close(model.markov_head.markov_w1.weight, tensors["markov_head.markov_w1.weight"])
    torch.testing.assert_close(model.markov_head.markov_w2.weight, tensors["markov_head.markov_w2.weight"])
