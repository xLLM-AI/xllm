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

import os
from dataclasses import dataclass

import pytest
import torch

from xllm.python.dit.acl_graph import DiTAclGraphRunner

pytestmark = pytest.mark.skipif(
    os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an explicitly selected idle NPU"
)


@dataclass
class _Conditioning:
    tensor: torch.Tensor
    scale: float


def _denoise(video: torch.Tensor, conditioning: _Conditioning) -> dict[str, torch.Tensor]:
    return {"prediction": video + conditioning.tensor * conditioning.scale}


@torch.no_grad()
def test_nested_inputs_refresh_and_outputs_survive_replay() -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    runner = DiTAclGraphRunner(_denoise, device)
    video = torch.randn(8, device=device)
    conditioning = _Conditioning(torch.randn(8, device=device), 2.0)
    runner.capture(video=video, conditioning=conditioning)
    first = runner(video=video, conditioning=conditioning)
    expected_first = first["prediction"].clone()
    video.add_(1)
    conditioning.tensor.mul_(3)
    # Keyword order must not change tensor-to-buffer mapping.
    runner.capture(conditioning=conditioning, video=video)
    second = runner(conditioning=conditioning, video=video)
    torch.testing.assert_close(second["prediction"], _denoise(video, conditioning)["prediction"])
    torch.testing.assert_close(first["prediction"], expected_first)
    assert runner.captured_steps == 1
    assert runner.replayed_steps == 2


@torch.no_grad()
def test_uncaptured_metadata_runs_eager_then_can_be_captured() -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    runner = DiTAclGraphRunner(_denoise, device)
    video = torch.randn(8, device=device)
    for scale in (2.0, 3.0, 4.0):
        conditioning = _Conditioning(torch.randn(8, device=device), scale)
        expected = _denoise(video, conditioning)
        eager = runner(video=video, conditioning=conditioning)
        torch.testing.assert_close(eager["prediction"], expected["prediction"])
        replays = runner.replayed_steps
        runner.capture(video=video, conditioning=conditioning)
        actual = runner(video=video, conditioning=conditioning)
        torch.testing.assert_close(actual["prediction"], expected["prediction"])
        assert runner.replayed_steps == replays + 1
    assert runner.captured_steps == 3
