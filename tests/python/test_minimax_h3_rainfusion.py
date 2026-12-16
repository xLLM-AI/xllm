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
from torch import nn
from xllm_kernel.ops.attention.rainfusion import backend, plan

from xllm.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser
from xllm.python.dit.pipelines.minimax_h3 import MiniMaxH3Pipeline, _build_layout, _VideoGeometry


class _CpuDenoiser(MiniMaxH3Denoiser):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.model = nn.Module()
        self.model.proj_in = nn.Linear(1, 1)


@pytest.mark.parametrize(
    ("task", "keyframes", "steps", "sparse", "wide"),
    [
        ("fl2va", 0, 50, True, False),
        ("fl2va", 0, 50, True, True),
        ("fl2va", 1, 50, False, False),
        ("fl2va", 2, 50, False, True),
        ("fl2va", 0, 4, False, True),
        ("ref2va", 1, 50, True, False),
    ],
)
def test_rainfusion_admission(
    monkeypatch: pytest.MonkeyPatch, task: str, keyframes: int, steps: int, sparse: bool, wide: bool
) -> None:
    identity = nn.Identity()
    pipeline = MiniMaxH3Pipeline(
        device="cpu",
        is_driver=True,
        tp_rank=0,
        tp_size=4 if task == "fl2va" else 2,
        sp_rank=0,
        sp_size=1 if task == "fl2va" else 2,
        vae_rank=0,
        vae_size=4,
        tp_reduce=identity,
        tp_gather=identity,
        tp_broadcast=identity,
        sp_gather=identity,
        sp_exchange=identity,
        vae_gather=identity,
        task_type=task,
        rainfusion_enabled=True,
        rainfusion_wide=wide,
        prepare_keyframe_image=identity,
        prepare_reference_media=identity,
        prepare_reference_audio=identity,
    )
    pipeline._denoiser = _CpuDenoiser()
    geometry = _VideoGeometry(37, 48, 84, 124, 16, 4, 5, 2, 2)
    layout = _build_layout((1,) * 26, geometry, 207, torch.device("cpu"), keyframes)

    def prepare(
        self: backend.MinimaxH3RainfusionBackend,
        valid_rows: int,
        video_start: int,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        policy: backend.MinimaxH3RainfusionPolicy,
        device: torch.device,
    ) -> tuple[SimpleNamespace, str]:
        assert sparse
        native = backend._geometry(valid_rows, video_start, grid_t, grid_h, grid_w)
        assert not plan.unavailability_reason(native)
        assert native.video_start == 440 + keyframes * 1008
        assert native.valid_rows == native.video_start + 37296
        return SimpleNamespace(geometry=native, policy=policy), ""

    monkeypatch.setattr(backend.MinimaxH3RainfusionBackend, "prepare", prepare)
    request, reason = pipeline._prepare_rainfusion(layout, 37, 24, 42, steps)
    if task == "fl2va" and keyframes:
        assert reason == "unsupported_keyframes"
    assert (request is not None) == sparse
    if request is not None:
        expected = range(4, 46) if wide else range(8, 36)
        assert [i for i in range(steps) if request.policy.includes_step(i)] == list(expected)
