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

"""Multimodal composition and position contracts for the Qwen3.5 family."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import xllm_kernel
from torch import nn

from tests.python.model_config_test_utils import split_parallel_config
from tests.python.qwen3_5_test_utils import ConstantModule, StateDict, gemma_rms_norm, make_config
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.qwen3_5.attention import Qwen3_5Attention
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.qwen3 import Qwen3Config
from xllm.python.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5Model
from xllm.python.models.qwen3_vision import Qwen3VLVisionConfig, Qwen3VLVisionTransformer
from xllm.python.models.qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLModel
from xllm.python.platform import current_platform
from xllm.python.registry import get_model_class


class _IdentityNorm(nn.Module):
    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None) -> tuple[torch.Tensor, None]:
        return hidden, None


class _CaptureAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        self.inputs = (query, key, value)
        return query


class _IdentityVLDecoder(nn.Module):
    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mrope_section: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return hidden, residual


def test_qwen3_vl_text_only_skips_vision_graph_and_deepstack() -> None:
    config = {
        "enable_vision": False,
        "hidden_size": 4,
        "n_heads": 1,
        "n_layers": 0,
        "vocab_size": 16,
        "max_position_embeddings": 16,
        "mm_deepstack_visual_indexes": [0],
    }
    model = Qwen3VLForConditionalGeneration(config, {}, torch.device("cpu"))
    model.configure_runtime({"enable_graph": True})
    assert model.vision_model is None
    assert model.get_input_embeddings(torch.tensor([1, 2])).deepstack_input_embeds == ()


def test_deepstack_inputs_survive_interleaved_embedding_preparation() -> None:
    model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
    nn.Module.__init__(model)
    cfg = Qwen3Config(
        hidden_size=4, n_layers=0, n_heads=1, n_kv_heads=1, head_dim=4, vocab_size=16, dtype=torch.float32
    )
    model.model = Qwen3VLModel(cfg, torch.device("cpu"))
    model.model.embed_tokens = nn.Embedding.from_pretrained(torch.arange(64).view(16, 4).float())
    model.model.layers = nn.ModuleList([_IdentityVLDecoder()])
    model.model.norm = _IdentityNorm()
    model.image_token_id = 10
    model.video_token_id = 11
    model.visual_dim = 4
    model.deepstack_num_level = 1
    tokens = torch.tensor([1, 10, 11, 2])
    image = torch.tensor([[100.0] * 4 + [10.0] * 4])
    video = torch.tensor([[200.0] * 4 + [20.0] * 4])
    inputs = model.get_input_embeddings(tokens, image, video)
    model.get_input_embeddings(tokens, image + 1000, video + 1000)
    expected = model.model.embed_tokens(tokens).clone()
    expected[1] = 110
    expected[2] = 220
    torch.testing.assert_close(
        model.model(
            tokens, torch.arange(4), inputs.input_embedding, deepstack_input_embeds=inputs.deepstack_input_embeds
        ),
        expected,
    )
    torch.testing.assert_close(model.model(tokens, torch.arange(4)), model.model.embed_tokens(tokens))
    text_inputs = model.get_input_embeddings(torch.tensor([3, 4]))
    assert text_inputs.deepstack_input_embeds == ()
    torch.testing.assert_close(text_inputs.input_embedding, model.model.embed_tokens(torch.tensor([3, 4])))


def _unfused_attention(attention_cls: type[Qwen3_5Attention], interleaved: bool, output_gate: bool) -> Qwen3_5Attention:
    cfg = make_config(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        tp_size=1,
        world_size=1,
        moe_tp_size=1,
        attn_output_gate=output_gate,
        rope_scaling_mrope_section=[2, 1, 1],
        rope_scaling_mrope_interleaved=interleaved,
    )
    rotary = PartialRotaryEmbedding(
        32,
        8,
        32,
        10000.0,
        torch.float32,
        torch.device("cpu"),
        mrope_section=cfg.rope_scaling_mrope_section,
        mrope_interleaved=interleaved,
    )
    return attention_cls(cfg, 0, torch.float32, torch.device("cpu"), rotary)


@pytest.mark.parametrize("attention_cls", [Qwen3_5Attention, NpuQwen3_5Attention])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("output_gate", [False, True])
def test_unfused_attention_accepts_multimodal_positions(
    monkeypatch: pytest.MonkeyPatch,
    attention_cls: type[Qwen3_5Attention],
    interleaved: bool,
    output_gate: bool,
) -> None:
    monkeypatch.setattr(xllm_kernel, "gemma_rms_norm", gemma_rms_norm)
    layer = _unfused_attention(attention_cls, interleaved, output_gate)
    assert not layer.use_fused_qkv
    query = torch.arange(128, dtype=torch.float32).reshape(2, 2, 32) / 64 - 0.5
    key = query[:, :1, :] + 0.25
    value = key + 1
    gate = query + 0.5
    packed_query = torch.cat((query, gate), dim=-1) if output_gate else query
    layer.qkv_proj = ConstantModule(
        torch.cat((packed_query.reshape(2, -1), key.reshape(2, -1), value.reshape(2, -1)), dim=-1)
    )
    attention = _CaptureAttention()
    layer.attn = attention
    layer.o_proj = nn.Identity()
    positions = torch.tensor([[1, 2], [3, 4], [5, 6]])
    hidden = torch.zeros(2, 64)

    actual = layer(positions, hidden)

    axes = [0, 1, 2, 0] if interleaved else [0, 0, 1, 2]
    angles = positions[axes].T * 10000.0 ** (-torch.arange(4, dtype=torch.float32) / 4)
    cos = angles.cos().repeat(1, 2).unsqueeze(1)
    sin = angles.sin().repeat(1, 2).unsqueeze(1)

    def _expected_rows(tensor: torch.Tensor) -> torch.Tensor:
        normalized = tensor * torch.rsqrt(tensor.square().mean(dim=-1, keepdim=True) + layer.cfg.rms_norm_eps)
        rotated = torch.cat((-normalized[..., 4:8], normalized[..., :4]), dim=-1)
        return torch.cat((normalized[..., :8] * cos + rotated * sin, normalized[..., 8:]), dim=-1).reshape(2, -1)

    expected_query = _expected_rows(query)
    assert attention.inputs is not None
    torch.testing.assert_close(attention.inputs[0], expected_query)
    torch.testing.assert_close(attention.inputs[1], _expected_rows(key))
    torch.testing.assert_close(attention.inputs[2], value.reshape(2, -1))
    expected_output = expected_query * gate.reshape(2, -1).sigmoid() if output_gate else expected_query
    torch.testing.assert_close(actual, expected_output)
    text_positions = torch.tensor([7, 8])
    torch.testing.assert_close(layer(text_positions, hidden), layer(text_positions.expand(3, -1), hidden))


@pytest.mark.parametrize("shape", [(), (2, 2), (3, 2, 1)])
def test_unfused_attention_rejects_invalid_position_layouts(shape: tuple[int, ...]) -> None:
    layer = _unfused_attention(Qwen3_5Attention, interleaved=True, output_gate=True)
    with pytest.raises(ValueError, match="positions"):
        layer(torch.zeros(shape, dtype=torch.long), torch.zeros(2, 64))


def _model() -> Qwen3_5ForCausalLM:
    model = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
    nn.Module.__init__(model)
    model.cfg = SimpleNamespace(hidden_size=4)
    model.image_token_id = 10
    model.video_token_id = 11
    decoder = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(decoder)
    decoder._use_fused_mrope = False
    decoder.embed_tokens = nn.Embedding.from_pretrained(torch.arange(64).view(16, 4).float())
    decoder.layers = nn.ModuleList()
    decoder.norm = _IdentityNorm()
    decoder.aux_hidden_capture = AuxHiddenCapture(())
    model.model = decoder
    return model


@pytest.mark.parametrize(
    "name", ["qwen3_5", "qwen3_5_moe", "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"]
)
def test_qwen35_registry_shares_the_decoder(name: str) -> None:
    if current_platform.device_type() != "npu":
        pytest.skip("Qwen3.5 vision tower currently supports NPU only")
    assert get_model_class(name) is Qwen3_5ForCausalLM
    assert get_model_class("qwen3_5_text") is Qwen3_5ForCausalLM
    assert get_model_class("qwen3_5_moe_text") is Qwen3_5ForCausalLM


def test_explicit_image_video_rows_do_not_leak_into_decode() -> None:
    model = _model()
    tokens = torch.tensor([1, 10, 10, 2, 11, 3])
    image = torch.full((2, 4), 100.0)
    video = torch.full((1, 4), 200.0)
    expected = model.model.embed_tokens(tokens).clone()
    expected[1:3] = image
    expected[4] = video[0]
    merged = model.get_input_embeddings(tokens, image, video).input_embedding
    torch.testing.assert_close(merged, expected)
    torch.testing.assert_close(model.model(tokens, torch.zeros(3, 6, dtype=torch.long), merged), expected)
    torch.testing.assert_close(
        model.model(tokens, torch.zeros(3, 6, dtype=torch.long)), model.model.embed_tokens(tokens)
    )
    decode_tokens = torch.tensor([4, 5])
    torch.testing.assert_close(
        model.model(decode_tokens, torch.tensor([6, 7])), model.model.embed_tokens(decode_tokens)
    )


def test_chunk_uses_only_current_visual_rows() -> None:
    model = _model()
    for values in (torch.full((2, 4), 100.0), torch.full((2, 4), 200.0), torch.full((1, 4), 300.0)):
        tokens = torch.tensor([1] + [10] * values.shape[0])
        merged = model.get_input_embeddings(tokens, values).input_embedding
        torch.testing.assert_close(merged[1:], values)
        hidden = model.model(tokens, torch.zeros(3, len(tokens), dtype=torch.long), merged)
        torch.testing.assert_close(hidden[1:], values)
    text = torch.tensor([1, 2])
    torch.testing.assert_close(model.get_input_embeddings(text).input_embedding, model.model.embed_tokens(text))
    torch.testing.assert_close(model.model(text, torch.tensor([6, 7])), model.model.embed_tokens(text))


def test_empty_visual_rows_keep_text_only_execution_state() -> None:
    model = _model()
    tokens = torch.tensor([1, 2])
    inputs = model.get_input_embeddings(tokens, torch.empty(0, 4), torch.empty(0, 4))
    assert inputs.deepstack_input_embeds is None
    merged = inputs.input_embedding
    torch.testing.assert_close(merged, model.model.embed_tokens(tokens))
    torch.testing.assert_close(model.model(tokens, torch.tensor([0, 1]), merged), model.model.embed_tokens(tokens))


@pytest.mark.parametrize("shape", [(1, 4), (3, 4), (2, 8)])
def test_visual_shape_mismatch_does_not_change_decoder_input(shape: tuple[int, int]) -> None:
    model = _model()
    with pytest.raises(ValueError, match="visual embedding shape"):
        model.get_input_embeddings(torch.tensor([10, 10]), torch.zeros(shape))
    tokens = torch.tensor([1, 2])
    torch.testing.assert_close(model.model(tokens, torch.tensor([0, 1])), model.model.embed_tokens(tokens))


@pytest.mark.skipif(not current_platform.is_npu() or not torch.npu.is_available(), reason="requires NPU")
def test_qwen35_text_mode_omits_visual_weights_from_full_checkpoint() -> None:
    config = {
        "hidden_size": 128,
        "n_layers": 1,
        "n_heads": 2,
        "n_kv_heads": 1,
        "layer_types": ["full_attention"],
        "intermediate_size": 256,
        "vocab_size": 256,
        "max_position_embeddings": 64,
        "mm_num_hidden_layers": 1,
        "mm_hidden_size": 64,
        "mm_num_attention_heads": 2,
        "mm_intermediate_size": 128,
        "mm_projection_dim": 128,
        "mm_num_position_embeddings": 16,
        "mm_patch_size": 2,
    }
    device = torch.device("npu:0")
    text = Qwen3_5ForCausalLM({**config, "enable_vision": False}, {}, device)
    multimodal = Qwen3_5ForCausalLM({**config, "enable_vision": True}, {}, device)
    assert text.vision_model is None
    assert multimodal.vision_model is not None
    visual_keys = {key for key in multimodal.state_dict() if key.startswith("vision_model.")}
    assert visual_keys
    assert text.state_dict().keys() == multimodal.state_dict().keys() - visual_keys


def test_qwen35_rejects_deepstack_before_constructing_decoder() -> None:
    with pytest.raises(ValueError, match="DeepStack"):
        Qwen3_5ForCausalLM(
            *split_parallel_config({"enable_vision": True, "mm_deepstack_visual_indexes": [1]}), torch.device("cpu")
        )


@pytest.mark.parametrize("deepstack_indexes,tp_size", [([0], 1), ([], 2)])
def test_shared_vision_weight_loading(deepstack_indexes: list[int], tp_size: int) -> None:
    cfg = Qwen3VLVisionConfig(
        deepstack_visual_indexes=deepstack_indexes,
        depth=1,
        hidden_size=16,
        num_heads=2,
        patch_size=2,
        intermediate_size=32,
        out_hidden_size=4,
        num_position_embeddings=16,
        dtype=torch.float32,
    )
    vision = Qwen3VLVisionTransformer(cfg, torch.device("cpu"), ParallelLoadContext(tp_size - 1, tp_size))
    checkpoint = {}
    for index, (name, parameter) in enumerate(vision.named_parameters()):
        key = name.replace("patch_embed.", "patch_embed.proj.")
        tensor = torch.full_like(parameter, index + 1)
        if tp_size > 1 and ".attn.qkv." in name:
            tensor = torch.cat([value for part in tensor.chunk(3) for value in (torch.zeros_like(part), part)])
        elif tp_size > 1 and (".attn.proj.weight" in name or ".mlp.linear_fc2.weight" in name):
            tensor = torch.cat((torch.zeros_like(tensor), tensor), dim=1)
        elif tp_size > 1 and ".mlp.linear_fc1." in name:
            tensor = torch.cat((torch.zeros_like(tensor), tensor))
        checkpoint[f"model.visual.{key}"] = tensor
    vision.load_weights(ScopedWeightLoader([StateDict(checkpoint)], src_prefixes=("model.visual.",)))
    for index, parameter in enumerate(vision.parameters()):
        torch.testing.assert_close(parameter, torch.full_like(parameter, index + 1))


@pytest.mark.parametrize("interleaved,axes", [(True, [0, 1, 2, 0, 1, 2]), (False, [0, 0, 1, 1, 2, 2])])
def test_partial_mrope_matches_axis_frequency_reference(interleaved: bool, axes: list[int]) -> None:
    rotary = PartialRotaryEmbedding(
        16,
        12,
        32,
        10000.0,
        torch.float32,
        torch.device("cpu"),
        mrope_section=[2, 2, 2],
        mrope_interleaved=interleaved,
    )
    positions = torch.tensor([[1, 2], [3, 4], [5, 6]])
    values = torch.arange(64, dtype=torch.float32).view(2, 2, 16) / 32
    frequencies = 10000.0 ** (-torch.arange(6, dtype=torch.float32) / 6)
    angles = positions[axes].T * frequencies
    cos = angles.cos().repeat(1, 2).unsqueeze(1)
    sin = angles.sin().repeat(1, 2).unsqueeze(1)
    rotated_half = torch.cat((-values[..., 6:12], values[..., :6]), dim=-1)
    expected = torch.cat((values[..., :12] * cos + rotated_half * sin, values[..., 12:]), dim=-1)
    torch.testing.assert_close(rotary(positions, values), expected)
    decode_positions = torch.tensor([7, 8])
    torch.testing.assert_close(rotary(decode_positions, values), rotary(decode_positions.expand(3, -1), values))


@pytest.mark.parametrize("device_type", ["cpu", "npu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_interleaved_visual_rows_preserve_text_and_source(device_type: str, dtype: torch.dtype) -> None:
    if device_type == "npu" and current_platform.device_type() != "npu":
        pytest.skip("NPU is unavailable")
    model = _model().to(device=device_type, dtype=dtype)
    tokens = torch.tensor([10, 1, 11, 10, 2, 11], device=device_type)
    image = torch.arange(16, device=device_type, dtype=dtype).reshape(4, 4)[::2]
    video = torch.arange(8, device=device_type, dtype=torch.float32).reshape(2, 4) + 100
    image_before = image.clone()
    video_before = video.clone()
    expected = model.model.embed_tokens(tokens).clone()
    expected[0] = image[0]
    expected[3] = image[1]
    expected[2] = video[0].to(dtype)
    expected[5] = video[1].to(dtype)

    actual = model.get_input_embeddings(tokens, image, video).input_embedding

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(image, image_before, rtol=0, atol=0)
    torch.testing.assert_close(video, video_before, rtol=0, atol=0)
