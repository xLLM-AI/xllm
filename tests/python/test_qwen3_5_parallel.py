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

"""Backend-independent parallel-contract tests for Python Qwen3.5."""

from __future__ import annotations

from unittest.mock import MagicMock, call

import pytest
import torch
from xllm_kernel.ops.positional_encoding import build_split_qkv_rmsnorm_mrope_gather_pattern

from tests.python.qwen3_5_test_utils import (
    make_config as _config,
)
from xllm.python import kernels
from xllm.python.layers.layernorm import GemmaRMSNorm
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.qwen3_5 import Qwen3_5Model


@pytest.mark.parametrize("positions", [[4, 1], [[0, 3], [1, 4], [2, 5]]])
def test_fused_mrope_packs_axes_per_token(positions: list[int] | list[list[int]]) -> None:
    cfg = _config(head_dim=256, max_position_embeddings=8, dtype=torch.float32, rope_scaling_mrope_section=[16, 8, 8])
    rotary = PartialRotaryEmbedding(cfg, torch.device("cpu"))
    rotary.mrope_gather_pattern = build_split_qkv_rmsnorm_mrope_gather_pattern(
        rotary.mrope_section, False, torch.device("cpu")
    )
    indices = torch.tensor(positions)
    expected = rotary.cos_sin_cache[indices.expand(3, -1).T].flatten(1)
    torch.testing.assert_close(rotary(indices), expected)


def test_model_records_pd_layer_events_in_order() -> None:
    class PassThrough(torch.nn.Module):
        def forward(
            self, hidden: torch.Tensor, residual: torch.Tensor | None, *_: object
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return hidden, residual

    model = Qwen3_5Model.__new__(Qwen3_5Model)
    torch.nn.Module.__init__(model)
    model.rotary = torch.nn.Identity()
    model.embed_tokens = torch.nn.Identity()
    model.add_module("layers", torch.nn.ModuleList(PassThrough() for _ in range(3)))
    model.add_module("norm", PassThrough())
    model.aux_hidden_capture = AuxHiddenCapture(())

    hidden = torch.zeros(2, 4)
    positions = torch.arange(2)
    synchronizer = MagicMock()
    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        layer_synchronizer=synchronizer,
    )

    with forward_context(context):
        model(hidden, positions)

    assert synchronizer.record_event.call_args_list == [call(0), call(1), call(2)]


def test_full_attention_kv_replication() -> None:
    parallel = dict(tp_size=4, world_size=4, moe_tp_size=4)
    _config(**parallel).validate()
    with pytest.raises(ValueError, match="tp_size 4 not divisible by n_kv_heads 3"):
        _config(**parallel, num_key_value_heads=3).validate()


def test_gemma_rms_norm_preserves_fp32_residual_sum(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = GemmaRMSNorm(4, dtype=torch.bfloat16, device="cpu")
    hidden = torch.tensor([[0.4258, -0.2656, 1.4922, -0.7344]], dtype=torch.bfloat16)
    residual = torch.tensor([[-0.1064, 0.9844, -0.3789, 0.5469]], dtype=torch.bfloat16)
    summed = hidden.float() + residual.float()

    def backend(value: torch.Tensor, weight: torch.Tensor, _eps: float) -> torch.Tensor:
        torch.testing.assert_close(value, summed, rtol=0, atol=0)
        assert weight.dtype == torch.float32
        return -value

    monkeypatch.setattr(kernels, "gemma_rms_norm", backend, raising=False)
    output, updated = layer(hidden, residual)
    torch.testing.assert_close(updated, summed.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(output, -summed.bfloat16(), rtol=0, atol=0)
