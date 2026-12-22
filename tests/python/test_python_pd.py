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

"""Python PD per-layer completion events."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

pytest.importorskip("torch_npu")

from xllm.python.attention.backend import AttentionMetadata
from xllm.python.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.glm5_next import Glm5NextModel
from xllm.python.models.glm5_next_mtp import Glm5NextMtpModel


class _RecordingSynchronizer:
    def __init__(self, trace: list[tuple[str, int]]) -> None:
        self.trace = trace

    def record_event(self, layer_id: int) -> bool:
        self.trace.append(("event", layer_id))
        return True


class _Decoder(nn.Module):
    def __init__(self, trace: list[tuple[str, int]], layer_id: int, model_type: str) -> None:
        super().__init__()
        self.trace = trace
        self.layer_id = layer_id
        self.model_type = model_type

    def forward(self, hidden: torch.Tensor, *args: object) -> object:
        self.trace.append(("compute", self.layer_id))
        if self.model_type == "mtp":
            return hidden + 1
        return hidden + 1, None


class _HyperHead(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.mean(2)


@pytest.mark.parametrize("model_type", ["glm", "mtp"])
def test_model_records_each_event_after_its_layer(model_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def _concat_hidden(embed: torch.Tensor, carried: torch.Tensor, *norm_args: object) -> torch.Tensor:
        return torch.cat((embed, carried), dim=-1)

    # This test tracks layer completion; normalization stays outside its scope.
    monkeypatch.setattr("xllm.python.models.glm5_next_mtp.kernels.fused_eh_norm", _concat_hidden)
    model_class = Glm5NextMtpModel if model_type == "mtp" else Glm5NextModel
    model = model_class.__new__(model_class)
    nn.Module.__init__(model)
    trace: list[tuple[str, int]] = []
    layer_count = 1 if model_type == "mtp" else 3
    model.layers = nn.ModuleList(_Decoder(trace, i, model_type) for i in range(layer_count))
    model.cfg = SimpleNamespace(hidden_size=4, hc_mult=2)
    model.embed_tokens = nn.Embedding(8, 4)
    model.norm = nn.Identity()
    model.hc_head = _HyperHead()
    model.aux_hidden_capture = AuxHiddenCapture(())
    model.enorm = SimpleNamespace(weight=torch.ones(4), eps=1e-6)
    model.hnorm = SimpleNamespace(weight=torch.ones(4), eps=1e-6)
    model.eh_proj = nn.Linear(8, 4)
    context = ForwardContext(
        attention_backend=MagicMock(),
        device=torch.device("cpu"),
        metadata=MagicMock(spec=AttentionMetadata),
        layer_caches=[],
        layer_synchronizer=_RecordingSynchronizer(trace),
    )
    with forward_context(context):
        model(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert trace == [(action, i) for i in range(layer_count) for action in ("compute", "event")]
