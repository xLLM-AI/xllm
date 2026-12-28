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

"""MiniMax-H3 generation parameters for the xLLM video API."""

import math


def build_parameters(
    *, width: int, height: int, num_frames: int, fps: float, steps: int, seed: int
) -> dict[str, int | float | str]:
    if width <= 0 or height <= 0 or steps <= 0 or num_frames <= 0:
        raise ValueError("Width, height, frames and steps must be positive")
    # H3 starts with five frames and extends the video in 17-frame clips.
    aligned_frames = num_frames + (5 - num_frames) % 17
    if not math.isfinite(fps) or fps <= 0 or num_frames / fps < 5 or aligned_frames / fps > 15:
        raise ValueError("MiniMax-H3 requires at least 5 seconds and at most 15 seconds after frame alignment")
    if not 0 <= seed < 2**63:
        raise ValueError("Seed must be a nonnegative signed 64-bit integer")
    return {
        "size": f"{width}*{height}",
        "num_frames": num_frames,
        "fps": fps,
        "num_inference_steps": steps,
        "seed": seed,
        "sampling_rate": 32000,
    }
