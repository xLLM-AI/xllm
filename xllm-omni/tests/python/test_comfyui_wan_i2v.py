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

"""Exercise the standalone Wan request adapter using the shipped workflows."""

import base64
import json
import math
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

if find_spec("xllm_nodes") is None:
    pytestmark = pytest.mark.skip(reason="Add xllm-omni/apps/comfyui to PYTHONPATH to run Wan request tests")
else:
    from xllm_nodes.wan.request import build_input, build_parameters


def _settings(workflow: str) -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "apps/comfyui/workflows" / workflow
    graph = json.loads(path.read_text())
    inputs = next(node["inputs"] for node in graph.values() if node["class_type"].startswith("XLLMWan"))
    return {key: value for key, value in inputs.items() if key not in ("image", "server", "prompt", "negative_prompt")}


def test_first_frame_preserves_rgb_and_input_tensor() -> None:
    image = torch.tensor([[[[-0.5, 0.5, 1.1], [1.0, 0.0, 1 / 255]]]])
    original = image.clone()
    inputs = build_input(image, "pan left", "flicker")
    assert torch.equal(image, original)
    assert inputs["prompt"] == "pan left" and inputs["negative_prompt"] == "flicker"
    (source,) = inputs["media_sources"]
    assert source["name"] == source["modality"] == "image"
    assert source["type"] == "base64"
    with Image.open(BytesIO(base64.b64decode(source["base64"], validate=True))) as decoded:
        assert decoded.format == "PNG" and decoded.mode == "RGB" and decoded.size == (2, 1)
        assert decoded.tobytes() == bytes([0, 128, 255, 255, 0, 1])


@pytest.mark.parametrize("shape", [(2, 4, 4, 3), (1, 4, 4, 1), (1, 0, 4, 3)])
def test_rejects_invalid_first_frame(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="one RGB image"):
        build_input(torch.zeros(shape), "pan left", "")


def test_wan21_workflow_uses_one_guidance_scale() -> None:
    parameters = build_parameters(**_settings("wan21_i2v_api.json"))
    assert parameters["size"] == "1280*720"
    assert parameters["num_inference_steps"] == 50 and parameters["num_frames"] == 81
    assert parameters["guidance_scale"] == 5.0 and parameters["flow_shift"] == 5.0
    assert "guidance_scale_2" not in parameters and "boundary_ratio" not in parameters


def test_wan22_preserves_expert_settings() -> None:
    settings = _settings("wan22_i2v_api.json")
    parameters = build_parameters(**settings)
    assert parameters["size"] == "832*480" and parameters["flow_shift"] == 3.0
    assert parameters["guidance_scale"] == parameters["guidance_scale_2"] == 3.5
    assert parameters["boundary_ratio"] == 0.9
    settings.update(guidance_scale_2=-1.0, boundary_ratio=0.0, seed=0)
    parameters = build_parameters(**settings)
    assert parameters["guidance_scale_2"] == -1.0 and parameters["boundary_ratio"] == 0.0
    assert parameters["seed"] == 0


def test_wan22_keeps_distinct_expert_scales() -> None:
    settings = _settings("wan22_i2v_api.json")
    settings.update(guidance_scale=5.0, guidance_scale_2=3.0, boundary_ratio=0.8)
    parameters = build_parameters(**settings)
    assert parameters["guidance_scale"] == 5.0
    assert parameters["guidance_scale_2"] == 3.0
    assert parameters["boundary_ratio"] == 0.8


@pytest.mark.parametrize(
    ("name", "value"),
    [("width", 833), ("num_frames", 0), ("flow_shift", 0), ("guidance_scale_2", math.nan), ("boundary_ratio", 1.1)],
)
def test_rejects_invalid_parameters(name: str, value: float) -> None:
    settings = _settings("wan22_i2v_api.json")
    settings[name] = value
    with pytest.raises(ValueError):
        build_parameters(**settings)
