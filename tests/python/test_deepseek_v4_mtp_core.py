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

import pytest
import torch
import torch.nn as nn

from tests.python.model_config_test_utils import make_model_config, split_parallel_config
from xllm.python.model_config import ModelRuntime, ParallelConfig
from xllm.python.models.deepseek_v4 import deepseek_v4_config

pytest.importorskip("torch_npu")

from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.runners.acl_graph import StaticGraphAttentionMetadata
from xllm.python.models import deepseek_v4_mtp
from xllm.python.models.deepseek_v4 import DeepseekV4DecoderLayer, _hc_head_merge
from xllm.python.models.deepseek_v4_mtp import DeepseekV4MtpForCausalLM, DeepseekV4MtpLayer, DeepseekV4MtpModel


def test_mtp_causal_lm_constructs_configured_compressed_attention() -> None:
    model = DeepseekV4MtpForCausalLM(
        *split_parallel_config(
            {
                "dtype": "float32",
                "hidden_size": 8,
                "vocab_size": 16,
                "n_layers": 2,
                "num_nextn_predict_layers": 2,
                "n_heads": 2,
                "head_dim": 8,
                "q_lora_rank": 4,
                "qk_rope_head_dim": 4,
                "o_lora_rank": 4,
                "o_groups": 1,
                "index_n_heads": 2,
                "index_head_dim": 4,
                "index_topk": 2,
                "moe_intermediate_size": 8,
                "first_k_dense_replace": 2,
                "max_position_embeddings": 16,
                "compress_ratios": [4, 128],
            }
        ),
        torch.device("cpu"),
    )

    attention = [layer.self_attn for layer in model.model.layers]
    assert [layer.indexer is not None for layer in attention] == [True, False]
    assert all(hasattr(layer, "cmp_wkv") for layer in attention)


@pytest.mark.parametrize(
    ("previous_hidden", "expected"),
    [
        (
            torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            torch.tensor([[[11.0, 22.0], [31.0, 42.0]]]),
        ),
        (
            torch.tensor([[10.0, 20.0]]),
            torch.tensor([[[11.0, 22.0], [11.0, 22.0]]]),
        ),
    ],
)
def test_mtp_fuses_target_hidden_layouts(
    monkeypatch: pytest.MonkeyPatch,
    previous_hidden: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    monkeypatch.setattr(DeepseekV4DecoderLayer, "__init__", lambda self, *_: nn.Module.__init__(self))
    monkeypatch.setattr(DeepseekV4DecoderLayer, "forward", lambda self, hidden, input_ids: hidden)
    monkeypatch.setattr(deepseek_v4_mtp, "_hc_head_merge", lambda hidden, *_: hidden[:, 0])
    layer = DeepseekV4MtpLayer(
        *make_model_config(deepseek_v4_config, dict(hidden_size=2, hc_mult=2)),
        0,
        torch.device("cpu"),
    )
    for name in ("enorm", "hnorm", "e_proj", "h_proj"):
        monkeypatch.setattr(layer, name, nn.Identity())

    _, fused = layer(torch.tensor([[1.0, 2.0]]), previous_hidden)

    torch.testing.assert_close(fused, expected)


def test_hc_head_merge_matches_independent_reference() -> None:
    cfg = deepseek_v4_config(dict(rms_norm_eps=1e-6, hc_eps=1e-6))
    hidden = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    head_fn = torch.arange(36, dtype=torch.float32).reshape(3, 12) / 32
    head_base = torch.tensor([-0.25, 0.0, 0.25], dtype=torch.float32)
    head_scale = torch.tensor([0.5], dtype=torch.float32)

    hidden_float = hidden.to(torch.float32)
    flattened = hidden_float.flatten(-2, -1)
    reciprocal_rms = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
    mixes = flattened @ head_fn.transpose(0, 1)
    weights = torch.sigmoid(mixes * reciprocal_rms * head_scale + head_base) + cfg.hc_eps
    expected = (weights.unsqueeze(-1) * hidden_float).sum(-2).to(hidden.dtype)

    torch.testing.assert_close(_hc_head_merge(hidden, head_fn, head_base, head_scale, cfg), expected)


def test_mtp_forward_uses_dummy_flag_from_graph_metadata() -> None:
    class Embedding(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.ones((input_ids.shape[0], 2))

    class Layer(nn.Module):
        def forward(
            self,
            inputs_embeds: torch.Tensor,
            previous_hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del input_ids
            assert torch.count_nonzero(previous_hidden_states) == 0
            return inputs_embeds, previous_hidden_states.reshape(-1, 2, 2)

    class Norm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2), requires_grad=False)

        def forward(
            self,
            hidden: torch.Tensor,
            residual: torch.Tensor | None,
        ) -> torch.Tensor:
            del residual
            return hidden

    model = DeepseekV4MtpModel.__new__(DeepseekV4MtpModel)
    nn.Module.__init__(model)
    model.runtime = ModelRuntime(parallel=ParallelConfig(cp_size=1))
    model.cfg = SimpleNamespace(compress_ratios=(1,), hc_mult=2, hidden_size=2)
    model.embed_tokens = Embedding()
    model.layers = nn.ModuleList([Layer()])
    model.norm = Norm()
    model.rotary = SimpleNamespace(cos_sin_cache=torch.empty(0))
    model.compress_rotary = model.rotary
    metadata = StaticGraphAttentionMetadata(
        slot_mapping=torch.zeros(1, dtype=torch.int32),
        q_cu_seq_lens=torch.arange(2, dtype=torch.int32),
        q_cu_seq_lens_host_values=[0],
        dsa_graph_mode=True,
        dsa_metadata=SimpleNamespace(input_rope_by_ratio={}),
    )
    backend = SimpleNamespace()

    input_ids = torch.tensor([1], dtype=torch.int32)
    positions = torch.tensor([0], dtype=torch.int32)
    with forward_context(ForwardContext(backend, torch.device("cpu"), metadata, [])):
        with pytest.raises(ValueError, match="input hidden size"):
            model(input_ids, positions, torch.empty(1, 3))
        hidden, aux_hidden = model(input_ids, positions)

    assert hidden.shape == (1, 2)
    assert aux_hidden.shape == (1, 4)
    assert torch.count_nonzero(aux_hidden) == 0
