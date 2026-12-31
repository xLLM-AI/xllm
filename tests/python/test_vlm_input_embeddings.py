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

"""Per-step visual embeddings must survive interleaved request preparation."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import xllm_kernel

from xllm.python.attention.backend import AttentionBackend
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.runners.eager import EagerRunner
from xllm.python.models.deepseek_ocr import DeepseekOCRConfig, DeepseekOCRForCausalLM, DeepseekOCRModel
from xllm.python.models.glm5_next import Glm5NextConfig, Glm5NextForCausalLM, Glm5NextModel


@pytest.fixture(autouse=True)
def _cpu_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    native_rms_norm = xllm_kernel.rms_norm
    native_add_rms_norm = xllm_kernel.fused_add_rms_norm

    def rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if value.device.type == "cpu":
            return F.rms_norm(value, (value.shape[-1],), weight, eps)
        return native_rms_norm(value, weight, eps)

    def add_rms_norm(
        value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value.device.type == "cpu":
            combined = value + residual
            return F.rms_norm(combined, (combined.shape[-1],), weight, eps), combined
        return native_add_rms_norm(value, residual, weight, eps)

    monkeypatch.setattr(xllm_kernel, "rms_norm", rms_norm)
    monkeypatch.setattr(xllm_kernel, "fused_add_rms_norm", add_rms_norm)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("npu:0", marks=pytest.mark.skipif(not hasattr(torch, "npu"), reason="NPU runtime unavailable")),
    ]
)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


class _ZeroResidualUpdate(nn.Module):
    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del residual, rope_cos, rope_sin
        return torch.zeros_like(hidden), hidden


def _make_vlm(kind: str, device: torch.device) -> DeepseekOCRForCausalLM | Glm5NextForCausalLM:
    # Keep the real embedding, decoder forward, mHC and norm. Vision encoding
    # and attention weights are independent of the per-step input contract.
    if kind == "ocr":
        model = DeepseekOCRForCausalLM.__new__(DeepseekOCRForCausalLM)
        nn.Module.__init__(model)
        model.model = DeepseekOCRModel(
            DeepseekOCRConfig(
                hidden_size=4,
                n_layers=0,
                n_heads=1,
                head_dim=4,
                vocab_size=16,
                max_position_embeddings=16,
                dtype=torch.float32,
            ),
            device=device,
        )
        # OCR's final fused norm requires the first layer's residual stream.
        model.model.layers = nn.ModuleList([_ZeroResidualUpdate()])
    else:
        model = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
        nn.Module.__init__(model)
        model.model = Glm5NextModel(
            Glm5NextConfig(hidden_size=4, n_layers=0, n_heads=1, vocab_size=16, dtype=torch.float32),
            device=device,
        )
    model.image_token_id = 3
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.arange(64, dtype=torch.float32, device=device).view(16, 4) + 1)
    return model


def _make_runner(model: nn.Module, device: torch.device) -> EagerRunner:
    backend = create_autospec(AttentionBackend, instance=True)
    backend.is_mla = False
    return EagerRunner(model, backend, device)


@pytest.mark.parametrize("kind", ["ocr", "glm"])
def test_prepared_visual_inputs_are_independent_and_do_not_leak_into_text(kind: str, device: torch.device) -> None:
    model = _make_vlm(kind, device)
    runner = _make_runner(model.model, device)
    tokens = torch.tensor([1, 3, 2], device=device)
    positions = torch.arange(3, device=device)
    metadata = SimpleNamespace(is_prefill=True, is_chunked_prefill=False)
    text_output = runner.execute(tokens, positions, metadata)
    image_a = torch.tensor([[1.0, 3.0, 2.0, 7.0]], device=device)
    image_b = torch.tensor([[7.0, 2.0, 4.0, 1.0]], device=device)
    inputs_a = model.get_input_embeddings(tokens, image_a)
    assert inputs_a.deepstack_input_embeds is None
    embedding_a = inputs_a.input_embedding
    assert embedding_a.shape == (tokens.numel(), 4)
    embedding_a_saved = embedding_a.clone()
    embedding_b = model.get_input_embeddings(tokens, image_b).input_embedding
    torch.testing.assert_close(embedding_a, embedding_a_saved)
    torch.testing.assert_close(embedding_a.reshape(-1, 4)[1:2], image_a)
    torch.testing.assert_close(embedding_b.reshape(-1, 4)[1:2], image_b)

    # Preparing a later request must not replace a pending request's inputs,
    # and an unconsumed visual input must not affect an ordinary text step.
    torch.testing.assert_close(runner.execute(tokens, positions, metadata), text_output)
    for embedding in (embedding_a, embedding_b, embedding_a):
        output = runner.execute(tokens, positions, metadata, embedding)
        expected = F.rms_norm(embedding.reshape(-1, 4), (4,), model.model.norm.weight, model.model.norm.eps)
        torch.testing.assert_close(output, expected)
    torch.testing.assert_close(runner.execute(tokens, positions, metadata), text_output)


@pytest.mark.parametrize("kind", ["ocr", "glm"])
def test_explicit_embeddings_accept_chunk_local_rows_without_image_placeholders(
    kind: str, device: torch.device
) -> None:
    model = _make_vlm(kind, device)
    runner = _make_runner(model.model, device)
    tokens = torch.tensor([1, 2], device=device)
    positions = torch.arange(2, device=device)
    metadata = SimpleNamespace(is_prefill=False, is_chunked_prefill=True)
    # A later prefill chunk has only text rows. It must keep token embeddings
    # even while another prepared image input is still owned by its caller.
    model.get_input_embeddings(torch.tensor([3], device=device), torch.tensor([[3.0, 1.0, 4.0, 2.0]], device=device))
    embedding = model.get_input_embeddings(tokens).input_embedding
    torch.testing.assert_close(
        runner.execute(tokens, positions, metadata, embedding),
        runner.execute(tokens, positions, metadata),
    )


def test_glm_vision_rotation_is_only_loaded_for_multimodal_instances(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    (tmp_path / "optional").mkdir()
    rotation = torch.eye(4).flip(1)
    save_file({"global_rotation": rotation}, str(tmp_path / "optional" / "quarot.safetensors"))
    config = {
        "model_path": str(tmp_path),
        "dtype": torch.float32,
        "hidden_size": 4,
        "n_layers": 0,
        "n_heads": 1,
        "vocab_size": 16,
        "image_token_id": 3,
        "vision_config": {"depth": 0, "hidden_size": 8, "num_heads": 1, "out_hidden_size": 4},
    }
    device = torch.device("cpu")
    text = Glm5NextForCausalLM({**config, "enable_vision": False}, {}, device)
    assert text.vision_model is None
    assert text.hidden_rotation is None

    multimodal = Glm5NextForCausalLM({**config, "enable_vision": True}, {}, device)
    image = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    video = torch.tensor([[5.0, 6.0, 7.0, 8.0]])
    merged = multimodal.get_input_embeddings(torch.tensor([3, 3]), image, video)
    torch.testing.assert_close(merged.input_embedding, torch.tensor([[4.0, 3.0, 2.0, 1.0], [8.0, 7.0, 6.0, 5.0]]))


def test_glm_accepts_flat_runner_embeddings_and_preserves_text_wrapper_mask(device: torch.device) -> None:
    model = _make_vlm("glm", device)
    tokens = torch.tensor([1, 3, 2], device=device)
    positions = torch.arange(3, device=device)
    metadata = SimpleNamespace(is_prefill=True, is_chunked_prefill=False)
    runner = _make_runner(model.model, device)
    embedding = model.get_input_embeddings(tokens, torch.tensor([[1.0, 4.0, 2.0, 3.0]], device=device)).input_embedding
    torch.testing.assert_close(
        runner.execute(tokens, positions, metadata, embedding),
        runner.execute(tokens, positions, metadata, embedding.unsqueeze(0)),
    )
    text_wrapper = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
    nn.Module.__init__(text_wrapper)
    text_wrapper.model = model.model
    text_wrapper.lm_head = nn.Identity()
    with forward_context(ForwardContext(runner.attention_backend, runner.device, metadata, [])):
        masked_output = text_wrapper(tokens, positions, torch.tensor([[True, True, False]], device=device))
    torch.testing.assert_close(masked_output, runner.execute(tokens, positions, metadata))
