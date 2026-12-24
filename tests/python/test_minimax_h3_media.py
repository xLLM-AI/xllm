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
# ==============================================================================

import pytest
import torch

from xllm.python.dit.models.vaes.minimax_h3_media import (
    AudioGeometry,
    prepare_keyframe_image,
    prepare_reference_audio,
    prepare_reference_image,
    prepare_reference_video,
)


def test_keyframe_stretch_and_center_crop() -> None:
    # The follower covers the canvas at width 4.5, which must round up to 5.
    image = torch.tensor([0, 100, 200], dtype=torch.uint8).expand(1, 3, 2, 3)
    first = prepare_keyframe_image(image, 3, 3, is_follower=False)
    last = prepare_keyframe_image(image, 3, 3, is_follower=True)
    assert first[0, 1].tolist() == [0, 100, 200]
    assert last[0, 1].tolist() == [40, 100, 160]


def test_reference_image_preserves_detail_beyond_video_area_cap() -> None:
    image = torch.tensor([0, 255], dtype=torch.uint8).expand(1, 3, 2, 2)
    pixels = prepare_reference_image(image, canvas_multiple=32)
    assert pixels.shape == (3, 2048, 2048)
    assert pixels.dtype == torch.uint8 and pixels.is_contiguous()
    assert pixels[0, 0, 0] == 0 and pixels[0, 0, -1] == 255


@pytest.mark.parametrize(
    ("frame_count", "source_fps", "limit", "expected"),
    [
        (10, 48.0, 10, [0, 2, 4, 6]),  # Five slots, truncated to one clip plus one latent.
        (2, 12.0, 3, [0, 0, 1]),
        (1, 120.0, 12, [0]),
        (5, 24.0, 3, [0, 1, 2]),
    ],
)
def test_reference_video_frame_selection(frame_count: int, source_fps: float, limit: int, expected: list[int]) -> None:
    video = torch.arange(frame_count, dtype=torch.uint8).view(1, -1, 1, 1, 1).expand(1, -1, 3, 2, 2)
    pixels = prepare_reference_video(
        video, source_fps, 24.0, limit, canvas_multiple=32, clip_length=3, latents_per_clip=1
    )
    assert pixels.shape == (len(expected), 3, 768, 768)
    assert pixels[:, 0, 0, 0].tolist() == expected


@pytest.mark.parametrize(("samples", "trimmed", "latents"), [(800, 800, 1), (801, 801, 2), (2000, 1333, 2)])
def test_audio_duration_and_partial_hops(samples: int, trimmed: int, latents: int) -> None:
    geometry = AudioGeometry(sampling_rate=32000, hop_length=800, latent_channels=32)
    audio = torch.arange(2 * samples, dtype=torch.float32).reshape(1, 2, samples)
    waveform, steps = prepare_reference_audio(audio, num_frames=1, fps=24, geometry=geometry)
    assert steps == latents
    assert waveform.is_contiguous()
    torch.testing.assert_close(waveform, audio[0, :, :trimmed])


def test_reference_audio_rejects_non_stereo_input() -> None:
    geometry = AudioGeometry(sampling_rate=32000, hop_length=800, latent_channels=32)
    with pytest.raises(ValueError, match="reference audio"):
        prepare_reference_audio(torch.zeros(1, 2000), num_frames=1, fps=24, geometry=geometry)
