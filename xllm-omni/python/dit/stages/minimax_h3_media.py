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

"""Prepare MiniMax-H3 keyframes and encode reference images, video and audio."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import floor
from typing import Any

import torch
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import resolve_canvas_size
from PIL import Image
from torch.nn import functional as F

from xllm_omni.python.dit.models.transformers.minimax_h3 import AUDIO_CHANNELS, ReferenceBlock
from xllm_omni.python.dit.models.vaes.minimax_h3_vae import AudioGeometry, MiniMaxH3AudioCodec, MiniMaxH3VideoDecoder
from xllm_omni.python.dit.parallel import TensorParallel


def _unbatch(tensor: torch.Tensor, ndim: int, description: str) -> torch.Tensor:
    if tensor.ndim == ndim:
        return tensor
    if tensor.ndim == ndim + 1 and tensor.size(0) == 1:
        return tensor[0]
    raise ValueError(f"MiniMax-H3 {description} must have {ndim} dimensions with an optional singleton batch")


def _rgb_image(tensor: torch.Tensor) -> torch.Tensor:
    image = _unbatch(tensor, 3, "image")
    if image.size(0) != 3:
        raise ValueError("MiniMax-H3 image must be [3, H, W]")
    return image


def prepare_keyframe_image(tensor: torch.Tensor, height: int, width: int, *, is_follower: bool) -> torch.Tensor:
    image = _rgb_image(tensor)
    source_height, source_width = image.shape[-2:]
    if (source_height, source_width) == (height, width):
        return image.to(torch.uint8).contiguous()

    image = image.to("cpu", torch.float32).unsqueeze(0)
    if not is_follower:
        pixels = F.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
    else:
        # Sample only the center crop using the full resize's half-pixel coordinates.
        scale = max(width / source_width, height / source_height)
        resized_width = floor(source_width * scale + 0.5)
        resized_height = floor(source_height * scale + 0.5)
        left = (resized_width - width) // 2
        top = (resized_height - height) // 2
        x = (torch.arange(width, device=image.device, dtype=image.dtype) + left + 0.5) * (2.0 / resized_width) - 1.0
        y = (torch.arange(height, device=image.device, dtype=image.dtype) + top + 0.5) * (2.0 / resized_height) - 1.0
        grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1)
        pixels = F.grid_sample(image, grid.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)
    return pixels[0].round().clamp_(0, 255).to(torch.uint8).contiguous()


def _resize_lanczos(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if frames.shape[-2:] == (height, width):
        return frames.contiguous()

    # Write each PIL frame into the final TCHW buffer without stacking a second video.
    output = frames.new_empty((len(frames), 3, height, width))
    targets = output.permute(0, 2, 3, 1).numpy()
    for frame, target in zip(frames.permute(0, 2, 3, 1), targets, strict=True):
        image = Image.fromarray(frame.contiguous().numpy())
        target[:] = image.resize((width, height), Image.Resampling.LANCZOS)
    return output


def _prepare_reference_image(tensor: torch.Tensor, canvas_multiple: int) -> torch.Tensor:
    image = _rgb_image(tensor).to("cpu", torch.uint8)
    height, width = image.shape[-2:]
    # Image references use a 2048-pixel short edge without the video area cap.
    scale = 2048 / min(height, width)
    target_height = max(1, round(height * scale / canvas_multiple)) * canvas_multiple
    target_width = max(1, round(width * scale / canvas_multiple)) * canvas_multiple
    return _resize_lanczos(image.unsqueeze(0), target_height, target_width)[0]


def _resample_frames(video: torch.Tensor, source_fps: float, fps: float, num_frames: int) -> torch.Tensor:
    if source_fps == fps:
        return video[:num_frames]

    # Each frame lasts until the next rounded slot. Cap the slot count before
    # expanding very low frame rates and keep one frame for sub-frame clips.
    ends = torch.arange(1, len(video) + 1, device=video.device, dtype=torch.float64) * (fps / source_fps)
    ends = ends.clamp_max_(num_frames).add_(0.5).floor_().long()
    ends[-1].clamp_(min=1)
    indices = torch.searchsorted(ends, torch.arange(ends[-1].item(), device=video.device), right=True)
    return video.index_select(0, indices)


def _prepare_reference_video(
    tensor: torch.Tensor,
    source_fps: float,
    fps: float,
    num_frames: int,
    *,
    canvas_multiple: int,
    clip_length: int,
    latents_per_clip: int,
) -> torch.Tensor:
    video = _unbatch(tensor, 4, "reference video")
    if video.size(1) != 3 or len(video) == 0:
        raise ValueError("MiniMax-H3 reference video must be [T, 3, H, W] with T > 0")
    height, width = resolve_canvas_size(
        video.size(3), video.size(2), canvas_multiple, short_edge=768, max_pixels=768 * 1344
    )
    video = _resample_frames(video.to("cpu", torch.uint8), source_fps, fps, num_frames)
    # Keep short clips intact and round longer references down to a VAE chunk boundary.
    clips = max(1, (len(video) - latents_per_clip) // clip_length)
    return _resize_lanczos(video[: clips * clip_length + latents_per_clip], height, width)


def _prepare_reference_audio(
    tensor: torch.Tensor, num_frames: int, fps: float, geometry: AudioGeometry
) -> tuple[torch.Tensor, int]:
    audio = _unbatch(tensor, 2, "reference audio")
    if audio.size(0) != AUDIO_CHANNELS:
        raise ValueError(f"MiniMax-H3 reference audio must be [{AUDIO_CHANNELS}, S]")
    max_samples = int(num_frames / fps * geometry.sampling_rate)
    audio = audio[:, :max_samples].contiguous()
    latents = (audio.size(1) + geometry.hop_length - 1) // geometry.hop_length
    return audio, latents


@dataclass(frozen=True)
class _ReferenceData:
    blocks: tuple[ReferenceBlock, ...]
    video_latents: tuple[torch.Tensor, ...]
    audio_rows: tuple[torch.Tensor, ...]


def encode_reference_media(
    media_sources: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]],
    num_frames: int,
    fps: float,
    *,
    canvas_multiple: int,
    video_encoder: MiniMaxH3VideoDecoder,
    audio_codec: MiniMaxH3AudioCodec | None,
    audio_geometry: AudioGeometry,
    tp: TensorParallel,
    device: torch.device,
) -> _ReferenceData:
    blocks: list[ReferenceBlock] = []
    video_latents: list[torch.Tensor] = []
    audio_inputs: list[tuple[torch.Tensor, int]] = []
    for index, (name, _modality, tensor, parameters) in enumerate(media_sources):
        if name == "prompt_audio_in_video":
            continue
        if name == "image":
            pixels = _prepare_reference_image(tensor, canvas_multiple)
            latent = video_encoder.encode_reference_condition(pixels.to(device, torch.uint8).unsqueeze(0).unsqueeze(2))
            blocks.append(ReferenceBlock("image", *latent.shape[2:]))
            video_latents.append(latent)
            continue
        if name == "prompt_video":
            source_fps = float(parameters["prompt_video_fps"])
            has_audio = index + 1 < len(media_sources) and media_sources[index + 1][0] == "prompt_audio_in_video"
            audio_latents = 0
            soundtrack = None
            if has_audio:
                soundtrack, audio_latents = _prepare_reference_audio(
                    media_sources[index + 1][2], num_frames, fps, audio_geometry
                )
            video_pixels = _prepare_reference_video(
                tensor,
                source_fps,
                fps,
                num_frames,
                canvas_multiple=canvas_multiple,
                clip_length=video_encoder.config.clip_length,
                latents_per_clip=video_encoder.tokens_chunk_size,
            )
            latent = video_encoder.encode_reference_condition(
                video_pixels.permute(1, 0, 2, 3).to(device, torch.uint8).unsqueeze(0)
            )
            blocks.append(ReferenceBlock("video", *latent.shape[2:], audio_latents=audio_latents))
            video_latents.append(latent)
            if soundtrack is not None:
                audio_inputs.append((soundtrack, AUDIO_CHANNELS * audio_latents))
            continue
        audio, audio_latents = _prepare_reference_audio(tensor, num_frames, fps, audio_geometry)
        blocks.append(ReferenceBlock("audio", audio_latents=audio_latents))
        audio_inputs.append((audio, AUDIO_CHANNELS * audio_latents))

    audio_rows = []
    for waveform, row_count in audio_inputs:
        if audio_codec is not None:
            rows = audio_codec.encode_reference_rows(waveform.to(device, torch.float32).contiguous())
        else:
            rows = torch.empty((1, row_count, audio_geometry.latent_channels), dtype=torch.float32, device=device)
        if tp.broadcast is not None:
            rows = tp.broadcast(rows, 0)
        elif tp.size > 1:
            raise RuntimeError("MiniMax-H3 Ref2VA requires a TP broadcast callback")
        audio_rows.append(rows)
    return _ReferenceData(tuple(blocks), tuple(video_latents), tuple(audio_rows))
