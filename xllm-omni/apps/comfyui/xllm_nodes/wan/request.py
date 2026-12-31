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

"""Wan image-to-video requests for the xLLM video API."""

import base64
import math
from io import BytesIO
from typing import Any

import torch
from PIL import Image


def build_input(image: torch.Tensor, prompt: str, negative_prompt: str) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("Wan I2V requires a prompt")
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3 or image.numel() == 0:
        raise ValueError("Wan I2V requires one RGB image with shape [1, H, W, 3]")

    # Preserve the original resolution for the server's image encoder and VAE.
    pixels = image[0].detach().cpu()
    if not pixels.is_floating_point() or not torch.isfinite(pixels).all():
        raise ValueError("Wan I2V requires finite floating-point image pixels")
    pixels = pixels.clamp(0, 1).mul_(255).round_().to(torch.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels.numpy()).save(buffer, format="PNG")
    source = {
        "type": "base64",
        "name": "image",
        "modality": "image",
        "base64": base64.b64encode(buffer.getbuffer()).decode("ascii"),
    }
    return {"prompt": prompt, "negative_prompt": negative_prompt, "media_sources": [source]}


def build_parameters(
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: float,
    steps: int,
    seed: int,
    guidance_scale: float,
    flow_shift: float,
    guidance_scale_2: float | None = None,
    boundary_ratio: float | None = None,
) -> dict[str, int | float | str]:
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("Wan I2V width and height must be positive multiples of 16")
    if num_frames <= 0 or steps <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Frames, steps and FPS must be positive and finite")
    if not 0 <= seed < 2**63:
        raise ValueError("Seed must be a nonnegative signed 64-bit integer")
    if not math.isfinite(guidance_scale) or not math.isfinite(flow_shift) or flow_shift <= 0:
        raise ValueError("Guidance scale must be finite and flow shift must be positive and finite")

    parameters: dict[str, int | float | str] = {
        "size": f"{width}*{height}",
        "num_frames": num_frames,
        "fps": fps,
        "num_inference_steps": steps,
        "seed": seed,
        "guidance_scale": guidance_scale,
        "flow_shift": flow_shift,
        "max_sequence_length": 512,
    }
    if guidance_scale_2 is not None:
        if not math.isfinite(guidance_scale_2):
            raise ValueError("Low-noise guidance scale must be finite")
        parameters["guidance_scale_2"] = guidance_scale_2
    if boundary_ratio is not None:
        if not 0 <= boundary_ratio <= 1:
            raise ValueError("Boundary ratio must be in [0, 1]")
        parameters["boundary_ratio"] = boundary_ratio
    return parameters
