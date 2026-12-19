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
from transformers import PretrainedConfig

from tests.python.model_config_test_utils import make_model_config, split_parallel_config
from xllm.python import kernels
from xllm.python.model_config import ModelRuntime
from xllm.python.models.dspark import validate_dspark_config
from xllm.python.models.qwen3_dflash import DFlashQwen3Model
from xllm.python.models.qwen3_dspark import Qwen3DSparkForCausalLM, qwen3_dspark_config


def _config(**overrides) -> tuple[PretrainedConfig, ModelRuntime]:
    values = _config_dict(**overrides)
    config, runtime = make_model_config(qwen3_dspark_config, values)
    validate_dspark_config(config, runtime)
    return config, runtime


def _config_dict(**overrides) -> dict:
    values = {
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 16,
        "vocab_size": 8,
        "draft_vocab_size": 8,
        "markov_rank": 2,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "dtype": "float32",
    }
    values.update(overrides)
    return values


class _StateDict:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def has(self, name: str) -> bool:
        return name in self._tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


def test_config_requires_positive_markov_rank() -> None:
    with pytest.raises(ValueError, match="markov_rank > 0"):
        _config(markov_rank=0)


@pytest.mark.parametrize("causal", [False, True])
def test_windowed_dspark_keeps_checkpoint_block_visibility(causal: bool) -> None:
    config = _config_dict(sliding_window=2048, causal=causal)
    model = Qwen3DSparkForCausalLM(*split_parallel_config(config), torch.device("cpu"))
    attention = cast("DFlashQwen3Model", model.model).layers[0].self_attn.attn
    assert (attention.sliding_window, attention.causal) == (2048, causal)


def _checkpoint_tensors() -> dict[str, torch.Tensor]:
    return {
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


def test_checkpoint_loads_dspark_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        kernels,
        "prepare_row_parallel_weight",
        lambda weight: (weight, False),
        raising=False,
    )
    model = Qwen3DSparkForCausalLM(*split_parallel_config(_config_dict()), torch.device("cpu"))
    tensors = _checkpoint_tensors()

    model.load_weights([_StateDict(tensors)])

    torch.testing.assert_close(
        model.markov_head.markov_w1.weight,
        tensors["markov_head.markov_w1.weight"],
    )
    torch.testing.assert_close(
        model.markov_head.markov_w2.weight,
        tensors["markov_head.markov_w2.weight"],
    )
