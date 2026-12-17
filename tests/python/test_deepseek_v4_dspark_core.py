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

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python.attention.backend import LayerCache
from xllm.python.model_config import ModelRuntime
from xllm.python.models import deepseek_v4
from xllm.python.models.deepseek_v4_dspark import DeepseekV4DSparkModel, deepseek_v4_dspark_config


@pytest.mark.parametrize("stop_after", [None, 1])
def test_dspark_context_kv_writes_real_decoder_layer_cache(
    monkeypatch: pytest.MonkeyPatch,
    stop_after: int | None,
) -> None:
    runtime = ModelRuntime()
    config = deepseek_v4_dspark_config(
        {
            "hidden_size": 4,
            "num_attention_heads": 1,
            "head_dim": 4,
            "vocab_size": 8,
            "q_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "o_lora_rank": 2,
            "o_groups": 1,
            "max_position_embeddings": 8,
            "moe_intermediate_size": 4,
            "first_k_dense_replace": 3,
            "model_type": "deepseek_v4_dspark",
            "n_layers": 3,
            "dspark_markov_rank": 4,
            "dtype": torch.float32,
        },
        runtime.parallel,
    )
    model = DeepseekV4DSparkModel(config, runtime, torch.device("cpu"))
    main_proj = torch.nn.Linear(12, 4, bias=False)
    main_proj.weight.data.zero_()
    main_proj.weight.data[:, :4].copy_(torch.eye(4))
    model.add_module("main_proj", main_proj)
    model.main_norm = torch.nn.Identity()
    for layer_id, layer in enumerate(model.layers):
        attention = cast("deepseek_v4.DeepseekV4DecoderLayer", layer).self_attn
        kv_proj = torch.nn.Linear(4, 4, bias=False)
        kv_proj.weight.data.copy_((layer_id + 1) * torch.eye(4))
        monkeypatch.setattr(attention, "kv_proj", kv_proj)
        monkeypatch.setattr(attention, "kv_a_layernorm", torch.nn.Identity())
    monkeypatch.setattr(
        deepseek_v4.kernels,
        "npu_inplace_partial_rotary_mul",
        lambda *_args, **_kwargs: None,
        raising=False,
    )
    target_hidden = torch.arange(36, dtype=torch.float32).reshape(3, 12)
    caches = [LayerCache(key=None, value=None, swa=torch.zeros((1, 8, 1, 4))) for _ in model.layers]
    synchronizer = SimpleNamespace(record_event=MagicMock(side_effect=lambda layer_id: layer_id != stop_after))

    projected = model.write_context_kv(
        target_hidden,
        torch.arange(3),
        torch.tensor([1, 3, 5]),
        caches,
        synchronizer,
    )

    if stop_after is None:
        torch.testing.assert_close(projected, target_hidden[:, :4])
    else:
        assert projected is None
    writes = len(caches) if stop_after is None else stop_after + 1
    assert [call.args[0] for call in synchronizer.record_event.call_args_list] == list(range(writes))
    for layer_id, cache in enumerate(caches):
        expected = target_hidden[:, :4] * (layer_id + 1) if layer_id < writes else torch.zeros((3, 4))
        assert cache.swa is not None
        torch.testing.assert_close(cache.swa.view(-1, 4)[[1, 3, 5]], expected)
