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

from unittest.mock import Mock

import pytest
import torch
import xllm_kernel

from tests.python.model_config_test_utils import StateDict, qwen3_draft_config, split_parallel_config
from xllm.python import distributed
from xllm.python.attention.backend import LayerCache
from xllm.python.layers import HiddenParallelEmbedding
from xllm.python.models import qwen3_dflash
from xllm.python.models.qwen3_dflash import (
    DFlashContextProjection,
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)


def _config(**overrides) -> DFlashQwen3Config:
    return DFlashQwen3Config.from_dict(*split_parallel_config(qwen3_draft_config(**overrides)))


def test_top_level_and_nested_rope_config_formats_are_supported() -> None:
    top_level_rope = _config(model_type="qwen3", rope_theta=10000.0)
    nested_rope = _config(
        model_type="qwen3",
        rope_theta=None,
        rope_parameters={"rope_theta": 1e7},
    )

    assert top_level_rope.rope_theta == 10000.0
    assert nested_rope.rope_theta == 1e7


def test_windowed_dflash_preserves_non_causal_block_visibility() -> None:
    config = _config(sliding_window=2048)
    model = DFlashQwen3Model(config, torch.device("cpu"))
    attention = model.layers[0].self_attn.attn
    assert (attention.sliding_window, attention.causal) == (2048, False)


def test_context_projection_uses_tensor_parallel_output_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _config(tp_size=2, tp_rank=1, num_attention_heads=2)
    projection = DFlashContextProjection(cfg, torch.device("cpu"))
    weight = torch.arange(12, dtype=torch.float32).view(4, 3)
    hidden = torch.tensor([[1.0, 2.0, 3.0]])
    first = torch.nn.functional.linear(hidden, weight[:2])
    monkeypatch.setattr(distributed, "tp_all_gather", lambda local, **_: torch.cat((first, local), -1))
    projection.load_weight(weight)
    torch.testing.assert_close(projection(hidden), torch.nn.functional.linear(hidden, weight))


def test_context_projection_writes_each_layer_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(hidden_size=2, head_dim=2, num_hidden_layers=2)
    model = DFlashQwen3Model(config, torch.device("cpu"))
    key_weights = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[0.0, 1.0], [3.0, 0.0]]])
    with torch.no_grad():
        model.fc.load_weight(torch.eye(2))
        for layer_id, layer in enumerate(model.layers):
            value_weight = (layer_id + 2) * torch.eye(2)
            layer.self_attn.qkv_proj.weight.copy_(torch.cat((torch.zeros(2, 2), key_weights[layer_id], value_weight)))
        model._build_context_kv_buffers()

    def _rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + eps) * weight

    trace: list[tuple[str, int]] = []
    caches = [(torch.full((1, 4, 1, 2), -10.0), torch.full((1, 4, 1, 2), -20.0)) for _ in range(2)]

    def _write_cache(
        slots: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> None:
        key_cache.view(4, 1, 2).index_copy_(0, slots.long(), keys)
        value_cache.view(4, 1, 2).index_copy_(0, slots.long(), values)
        trace.append(("cache", next(i for i, cache in enumerate(caches) if cache[0] is key_cache)))

    def _record_event(layer_id: int) -> None:
        trace.append(("event", layer_id))

    monkeypatch.setattr(xllm_kernel, "rms_norm", _rms_norm, raising=False)
    monkeypatch.setattr(qwen3_dflash, "reshape_paged_cache", _write_cache)
    synchronizer = Mock(record_event=Mock(side_effect=_record_event))
    hidden = torch.tensor([[2.0, 2.0], [2.0, -2.0]])
    positions, slots = torch.tensor([1, 2]), torch.tensor([3, 1], dtype=torch.int32)
    layer_caches = [LayerCache(*cache) for cache in caches]
    projected = model.write_context_kv(hidden, positions, slots, layer_caches, synchronizer)

    expected_hidden = hidden / (4.0 + config.rms_norm_eps) ** 0.5
    torch.testing.assert_close(projected, expected_hidden)
    for layer_id, (key_cache, value_cache) in enumerate(caches):
        keys = expected_hidden @ key_weights[layer_id].T
        keys /= torch.sqrt(keys.square().mean(-1, keepdim=True) + config.rms_norm_eps)
        cos, sin = positions.float().cos(), positions.float().sin()
        rotated = torch.stack((keys[:, 0] * cos - keys[:, 1] * sin, keys[:, 1] * cos + keys[:, 0] * sin), dim=-1)
        expected_keys, expected_values = torch.full((1, 4, 1, 2), -10.0), torch.full((1, 4, 1, 2), -20.0)
        expected_keys[0, [3, 1]] = rotated.unsqueeze(1)
        expected_values[0, [3, 1]] = ((layer_id + 2) * expected_hidden).unsqueeze(1)
        torch.testing.assert_close(key_cache, expected_keys)
        torch.testing.assert_close(value_cache, expected_values)
    assert trace == [("cache", 0), ("event", 0), ("cache", 1), ("event", 1)]

    trace.clear()
    synchronizer = Mock()
    synchronizer.record_event.return_value = False
    assert model.write_context_kv(hidden, positions, slots, layer_caches, synchronizer) is None
    assert trace == [("cache", 0)]


def test_checkpoint_weight_names_load_into_fused_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        xllm_kernel,
        "prepare_row_parallel_weight",
        lambda weight: (weight, False),
        raising=False,
    )
    model = DFlashQwen3ForCausalLM(*split_parallel_config(qwen3_draft_config()), torch.device("cpu"))
    tensors = {
        "fc.weight": torch.ones(4, 8),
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
    }

    model.load_weights([StateDict(tensors)])

    qkv_weight = model.model.layers[0].self_attn.qkv_proj.weight
    torch.testing.assert_close(
        qkv_weight[:4],
        tensors["layers.0.self_attn.q_proj.weight"],
    )
    torch.testing.assert_close(
        qkv_weight[4:8],
        tensors["layers.0.self_attn.k_proj.weight"],
    )
    torch.testing.assert_close(
        qkv_weight[8:12],
        tensors["layers.0.self_attn.v_proj.weight"],
    )
    assert model.model._fused_kv_weight.shape == (8, 4)
    assert model.model.fc.weight.shape == (4, 8)
    assert model.model.embed_tokens is None
    assert model.lm_head is None


def test_quarot_draft_shares_target_vocab_in_the_draft_basis() -> None:
    target = DFlashQwen3ForCausalLM(*split_parallel_config(qwen3_draft_config(dtype="float64")), torch.device("cpu"))
    draft = DFlashQwen3ForCausalLM(*split_parallel_config(qwen3_draft_config()), torch.device("cpu"))
    target_weight = target.model.fc.weight
    embedding = HiddenParallelEmbedding(8, 4, 1, dtype=target_weight.dtype, device=target_weight.device)
    torch.nn.init.uniform_(embedding.weight)
    head = torch.nn.Linear(4, 8, bias=False, dtype=target_weight.dtype)
    target.model.embed_tokens = embedding
    target.lm_head = head
    rotation = torch.eye(4).roll(1, dims=1)
    target.hidden_rotation = rotation
    draft.model.fc.load_weight(torch.rand(4, 8))
    projection = draft.model.context_projection_weight
    rotated_projection = (projection.reshape(-1, 4) @ rotation).reshape_as(projection)

    draft.rotate_context_projection(target)
    draft.share_lm_head(target)
    draft.share_embed_tokens(target)

    torch.testing.assert_close(projection, rotated_projection)

    assert draft.model.embed_tokens is embedding
    assert draft.lm_head is head
    hidden = torch.rand(2, 4, dtype=draft.model.fc.weight.dtype)
    expected_logits = head((hidden @ rotation).to(target_weight.dtype))
    torch.testing.assert_close(draft.compute_logits(hidden, None), expected_logits.to(hidden.dtype))
