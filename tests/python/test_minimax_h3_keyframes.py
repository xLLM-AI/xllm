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

import pytest
import torch

from xllm.python.dit.models.transformers.minimax_h3 import build_step_layouts
from xllm.python.dit.pipelines.minimax_h3 import (
    _build_denoise_schedule,
    _build_layout,
    _step_generated_rows,
    _VideoGeometry,
)


@pytest.fixture
def geometry() -> _VideoGeometry:
    return _VideoGeometry(
        latent_frames=9,
        latent_height=4,
        latent_width=6,
        output_frames=36,
        spatial_ratio=16,
        temporal_ratio=4,
        latents_per_clip=4,
        patch_height=2,
        patch_width=2,
    )


@pytest.mark.parametrize("keyframe_count", [0, 1, 2])
def test_fl2va_places_keyframes_before_audio(geometry: _VideoGeometry, keyframe_count: int) -> None:
    prompt_tags = (1, 0) if keyframe_count else (1, 1)
    layout = _build_layout(prompt_tags, geometry, 3, torch.device("cpu"), keyframe_count)

    condition_rows = 6 * keyframe_count
    audio_start = 2 + condition_rows
    assert layout.num_condition_video_rows == condition_rows
    assert layout.video_start == audio_start + 6
    assert layout.tags.tolist() == list(prompt_tags) + [0] * condition_rows + [2] * 6 + [0] * 54
    assert layout.video_indices.tolist() == list(range(2, audio_start)) + list(
        range(layout.video_start, len(layout.tags))
    )
    assert layout.audio_indices.tolist() == list(range(audio_start, layout.video_start))
    assert layout.text_audio_video_order == (keyframe_count == 0)

    if keyframe_count:
        first_frame = layout.positions[layout.video_start : layout.video_start + 6]
        torch.testing.assert_close(layout.positions[2:8], first_frame)
    if keyframe_count == 2:
        tail = layout.positions[8:14]
        torch.testing.assert_close(tail[:, 0], torch.full((6,), 2 + 26 * 5 / 3))
        torch.testing.assert_close(tail[:, 1:], first_frame[:, 1:])


def test_fl2va_denoising_keeps_keyframes_fixed(geometry: _VideoGeometry) -> None:
    device = torch.device("cpu")
    layout = _build_layout((1, 0), geometry, 3, device, keyframe_count=2)
    video_scheduler, _, steps = _build_denoise_schedule(4, 12.0, 3.0, device)
    step_layouts = build_step_layouts(layout, video_scheduler.timesteps, steps, min_video_timestep=0.999)
    condition_rows = layout.num_condition_video_rows
    video = torch.ones((1, layout.video_indices.numel(), 2))
    initial_condition = video[:, :condition_rows].clone()
    initial_generated = video[:, condition_rows:].clone()

    for timestep, (times, indices) in zip(video_scheduler.timesteps, step_layouts, strict=True):
        row_times = times[indices]
        torch.testing.assert_close(row_times[layout.text_indices], timestep.expand(len(layout.text_indices)))
        torch.testing.assert_close(row_times[layout.audio_indices], timestep.expand(len(layout.audio_indices)))
        torch.testing.assert_close(
            row_times[layout.video_indices[:condition_rows]], timestep.clamp_min(0.999).expand(condition_rows)
        )
        torch.testing.assert_close(
            row_times[layout.video_indices[condition_rows:]], timestep.expand(initial_generated.size(1))
        )
        video = _step_generated_rows(
            video_scheduler, timestep, video, torch.ones_like(video), condition_rows, ref2va=False
        )

    assert torch.equal(video[:, :condition_rows], initial_condition)
    assert not torch.equal(video[:, condition_rows:], initial_generated)
