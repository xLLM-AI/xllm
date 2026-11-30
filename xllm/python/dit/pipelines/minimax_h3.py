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

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from math import floor
from typing import Any

import torch
from diffusers import MiniMaxH3Scheduler

from scripts.logger import logger
from xllm.python.device_stream import get_device_stream
from xllm.python.dit import ComponentLoad
from xllm.python.dit.models.transformers.minimax_h3 import (
    AUDIO_CHANNELS,
    MiniMaxH3Denoiser,
    MiniMaxH3SequenceParallel,
    PackedConditioning,
    ReferenceBlock,
    VideoGeometry,
    build_reference_layout,
    build_reference_step_layouts,
    build_target_layout,
)
from xllm.python.dit.models.vaes.minimax_h3_vae import (
    TileParallel,
    load_audio_decoder,
    load_audio_geometry,
    load_video_decoder,
    unbatch_reference_audio,
    unbatch_reference_image,
    unbatch_reference_video,
)
from xllm.python.dit.parallel import StateDictShard, TensorParallel

_KEYFRAME_NOISE_AUG = 0.999


@dataclass(frozen=True)
class _ReferenceData:
    blocks: tuple[ReferenceBlock, ...]
    video_latents: tuple[torch.Tensor, ...]
    audio_rows: tuple[torch.Tensor, ...]


def _prepare_noise(
    geometry: VideoGeometry, video_channels: int, audio_shape: tuple[int, int, int], seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Native H3 restarts the CPU generator for each modality with the same seed.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pin_memory = device.type == "npu"
    video_noise = torch.randn(
        (1, video_channels, geometry.latent_frames, geometry.latent_height, geometry.latent_width),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
        pin_memory=pin_memory,
    )
    video = geometry.patchify(video_noise.to(device, non_blocking=pin_memory))
    audio_noise = torch.randn(
        audio_shape,
        generator=generator.manual_seed(seed),
        dtype=torch.float32,
        device="cpu",
        pin_memory=pin_memory,
    )
    return video, audio_noise.to(device, non_blocking=pin_memory)


def _build_denoise_schedule(
    steps: int, video_shift: float, audio_shift: float, device: torch.device
) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler, tuple[tuple[torch.Tensor, int], ...]]:
    video_scheduler = MiniMaxH3Scheduler(shift=video_shift)
    audio_scheduler = MiniMaxH3Scheduler(shift=audio_shift)
    # Diffusers counts grid points, including the terminal sigma. Keep the
    # ordering decisions on CPU until the complete schedule is ready.
    for scheduler in (video_scheduler, audio_scheduler):
        scheduler.set_timesteps(steps + 1, device="cpu")
        scheduler.set_begin_index(0)
    video_times = video_scheduler.timesteps
    audio_times = audio_scheduler.timesteps
    modes = tuple(
        0 if video_time == audio_time else 1 if video_time < audio_time else 2
        for video_time, audio_time in zip(video_times.tolist(), audio_times.tolist(), strict=True)
    )
    joint_times = torch.stack((video_times, audio_times), dim=-1).sort(dim=-1).values
    schedule_tensors = (joint_times.flatten(), video_times, audio_times, video_scheduler.sigmas, audio_scheduler.sigmas)
    # The values share a dtype. Send the full schedule in one host-to-device copy.
    packed_schedule = torch.cat(schedule_tensors).to(device)
    (
        joint_times,
        video_scheduler.timesteps,
        audio_scheduler.timesteps,
        video_scheduler.sigmas,
        audio_scheduler.sigmas,
    ) = packed_schedule.split([tensor.numel() for tensor in schedule_tensors])
    step_layouts = tuple(
        (times if mode else times[:1], mode)
        for times, mode in zip(joint_times.view(-1, 2).unbind(), modes, strict=True)
    )
    return video_scheduler, audio_scheduler, step_layouts


class MiniMaxH3Pipeline:
    def __init__(
        self,
        device: str,
        is_driver: bool,
        tp_rank: int,
        tp_size: int,
        sp_rank: int,
        sp_size: int,
        vae_rank: int,
        vae_size: int,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        tp_gather: Callable[[torch.Tensor], torch.Tensor],
        sp_gather: Callable[[torch.Tensor], torch.Tensor],
        sp_exchange: Callable[[torch.Tensor, bool], torch.Tensor],
        vae_gather: Callable[[torch.Tensor], torch.Tensor],
        task_type: str = "fl2va",
        tp_broadcast: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        *,
        laser_attention_enabled: bool = False,
        sp_exchange_async: Callable[[torch.Tensor, bool], Callable[[], torch.Tensor]] | None = None,
        prepare_reference_media: Callable[[torch.Tensor, float | None, float, int], torch.Tensor] | None = None,
        prepare_reference_audio: Callable[[torch.Tensor, int, float], tuple[torch.Tensor, int]] | None = None,
    ) -> None:
        if task_type not in ("fl2va", "ref2va"):
            raise ValueError(f"Unsupported MiniMax-H3 task_type: {task_type}")
        if task_type == "ref2va" and (prepare_reference_media is None or prepare_reference_audio is None):
            raise ValueError("MiniMax-H3 Ref2VA requires the xLLM reference media processors")
        self._cache_runtime = None
        self._cache_stack = None
        self._cache_reduce_mean = None
        self._device = torch.device(device)
        self._laser_attention_enabled = laser_attention_enabled
        self._is_driver = is_driver
        self._task_type = task_type
        self._prepare_reference_media = prepare_reference_media
        self._prepare_reference_audio = prepare_reference_audio
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather)
        self._sp = MiniMaxH3SequenceParallel(sp_rank, sp_size, sp_gather, sp_exchange, sp_exchange_async)
        self._tp_broadcast = tp_broadcast
        self._tiles = TileParallel(vae_rank, vae_size, vae_gather)
        self._scheduler_shifts = {"scheduler": 12.0, "audio_scheduler": 3.0}
        self._packed_layout = lru_cache(maxsize=1)(build_target_layout)
        self._initial_noise = lru_cache(maxsize=1)(_prepare_noise)
        self._denoise_schedule = lru_cache(maxsize=1)(_build_denoise_schedule)

    def set_cache_reduce_mean(self, callback: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self._cache_reduce_mean = callback

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        transformer = "transformer_ref" if self._task_type == "ref2va" else "transformer"
        audio_weights = self._tp.rank == 0 if self._task_type == "ref2va" else self._is_driver
        return (
            ComponentLoad(transformer),
            ComponentLoad("vae"),
            ComponentLoad("audio_vae", load_weights=audio_weights),
            ComponentLoad("scheduler", required=False, load_weights=False),
            ComponentLoad("audio_scheduler", required=False, load_weights=False),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name in ("transformer", "transformer_ref"):
            self._denoiser = MiniMaxH3Denoiser(
                path, shards, self._device, self._tp, self._sp, laser_attention_enabled=self._laser_attention_enabled
            )
        elif name == "vae":
            self._video_decoder = load_video_decoder(
                path, shards, self._device, self._tiles, with_encoder=self._task_type == "ref2va"
            )
        elif name == "audio_vae":
            self._audio_geometry = load_audio_geometry(path)
            if self._task_type == "ref2va" and self._tp.rank == 0:
                self._audio_codec = load_audio_decoder(
                    path, shards, self._device, with_encoder=True, with_decoder=self._is_driver
                )
                if self._is_driver:
                    self._audio_decoder = self._audio_codec
            elif self._task_type != "ref2va" and self._is_driver:
                self._audio_decoder = load_audio_decoder(path, shards, self._device)
            if self._is_driver:
                self._audio_stream = get_device_stream(self._device, "minimax_h3_audio_decode")
                config = self._audio_decoder.config
                self._audio_mean = torch.tensor(config.latents_mean, dtype=torch.float32, device=self._device).view(
                    1, -1, 1
                )
                self._audio_std = torch.tensor(config.latents_std, dtype=torch.float32, device=self._device).view(
                    1, -1, 1
                )
        elif name in self._scheduler_shifts:
            config = MiniMaxH3Scheduler.load_config(path)
            self._scheduler_shifts[name] = float(config.get("shift", self._scheduler_shifts[name]))
        else:
            raise ValueError(f"Unknown MiniMax-H3 component: {name}")

    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[str]]:
        if self._task_type == "fl2va" and (batch["batch_size"] != 1 or batch["media_sources"]):
            raise ValueError("MiniMax-H3 T2VA requires one prompt and no reference media")
        if self._task_type == "ref2va" and batch["batch_size"] != 1:
            raise ValueError("MiniMax-H3 Ref2VA requires one prompt")
        _, embedding, parameters = next(source for source in batch["tensor_sources"] if source[0] == "prompt_embed")
        generation = batch["generation_params"]
        cache_parameters = generation["cache_dit_params"] if generation["enable_cache_dit"] else None
        if self._task_type == "ref2va":
            output = self._generate_reference(
                prompt_embed=embedding,
                prompt_tags=parameters["prompt_token_tags"],
                media_sources=batch["media_sources"],
                height=generation["height"],
                width=generation["width"],
                frames=generation["num_frames"],
                fps=generation["video_fps"],
                sampling_rate=generation["audio_sampling_rate"],
                steps=generation["num_inference_steps"],
                seed=generation["seed"] if generation["seed_is_set"] else 42,
                cache_parameters=cache_parameters,
            )
        else:
            output = self._generate(
                prompt_embed=embedding,
                prompt_tags=parameters["prompt_token_tags"],
                height=generation["height"],
                width=generation["width"],
                frames=generation["num_frames"],
                fps=generation["video_fps"],
                sampling_rate=generation["audio_sampling_rate"],
                steps=generation["num_inference_steps"],
                seed=generation["seed"] if generation["seed_is_set"] else 42,
                cache_parameters=cache_parameters,
            )
        if output is None:
            return [], [], []
        video, audio = output
        return [video], [audio], []

    def _video_geometry(self, height: int, width: int, frames: int) -> VideoGeometry:
        config = self._video_decoder.config
        spatial = self._video_decoder.spatial_compression_ratio
        temporal = self._video_decoder.temporal_compression_ratio
        latents_per_clip = self._video_decoder.tokens_chunk_size
        _, ph, pw = self._denoiser.model.config.patch_size
        height_multiple, width_multiple = spatial * ph, spatial * pw
        height += (-height) % height_multiple
        width += (-width) % width_multiple
        frames += (latents_per_clip - frames) % config.clip_length
        latent_frames = (frames - latents_per_clip) // config.clip_length * latents_per_clip
        latent_frames += latents_per_clip - config.token_drop
        return VideoGeometry(
            latent_frames,
            height // spatial,
            width // spatial,
            frames,
            spatial,
            temporal,
            latents_per_clip,
            ph,
            pw,
        )

    def _decode_output(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        geometry: VideoGeometry,
        audio_latents: int,
        audio_samples: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        video_latents = geometry.unpatchify(video)
        audio_stream = self._audio_stream if self._is_driver else None
        if audio_stream is not None:
            audio_stream.wait_for_current()
            with audio_stream.activate():
                audio_stream.record_on_current(audio)
                audio = audio.reshape(AUDIO_CHANNELS, audio_latents, -1).transpose(1, 2)
                waveform = self._audio_decoder.decode(audio * self._audio_std + self._audio_mean, return_dict=False)[0]
                waveform = waveform.transpose(0, 1)[..., :audio_samples].contiguous()
        frames_out = self._video_decoder.decode_pixels(video_latents)
        del video_latents
        if audio_stream is None:
            return None
        # The VAE clamps pixels to [0, 1]. Match the MP4 encoder's RGB8 truncation.
        video_bytes = frames_out.mul_(255.0).to(torch.uint8)
        audio_stream.join()
        audio_stream.record_on_current(waveform)
        return video_bytes, waveform

    @torch.no_grad()
    def _generate(
        self,
        prompt_embed: torch.Tensor,
        prompt_tags: list[int],
        height: int,
        width: int,
        frames: int,
        fps: float,
        sampling_rate: int,
        steps: int,
        seed: int,
        cache_parameters: Mapping[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        geometry = self._video_geometry(height, width, frames)
        duration = geometry.output_frames / fps
        if not 5 <= duration <= 15 or sampling_rate != self._audio_geometry.sampling_rate:
            raise ValueError("MiniMax-H3 requires 5–15 seconds after alignment and the checkpoint sampling rate")
        audio_latents = floor(duration * (sampling_rate // self._audio_geometry.hop_length) + 0.5)
        video_config = self._denoiser.model.config

        audio_shape = (1, AUDIO_CHANNELS * audio_latents, video_config.audio_in_channels)
        # The denoiser reads the initial noise and the scheduler returns new tensors.
        video, audio = self._initial_noise(geometry, video_config.in_channels, audio_shape, seed, self._device)
        layout = self._packed_layout(tuple(prompt_tags), geometry, audio_latents, self._device)
        conditioning = self._denoiser.prepare_conditioning(prompt_embed, layout)
        video, audio = self._denoise(video, audio, conditioning, steps, cache_parameters)

        return self._decode_output(video, audio, geometry, audio_latents, floor(duration * sampling_rate + 0.5))

    @contextmanager
    def _cache_request(self, cache_parameters: Mapping[str, Any] | None, steps: int) -> Iterator[None]:
        try:
            if cache_parameters is None:
                if self._cache_runtime is not None:
                    self._cache_runtime.disable()
            else:
                from xllm.python.dit.cache_dit.adapters.minimax_h3 import MiniMaxH3CacheStack
                from xllm.python.dit.cache_dit.runtime import CacheDiTRuntime

                if self._cache_runtime is None:
                    if self._cache_reduce_mean is None:
                        raise RuntimeError("Cache-DiT requires the xLLM TPxSP statistics callback")
                    self._cache_stack = MiniMaxH3CacheStack(
                        self._denoiser.model.transformer_blocks, self._sp, self._denoiser._laser
                    )
                    self._cache_runtime = CacheDiTRuntime(
                        self._cache_reduce_mean,
                        self._sp.rank * self._tp.size + self._tp.rank,
                        self._tp.size * self._sp.size,
                        branch="ref2va" if self._task_type == "ref2va" else "transformer",
                    )
                self._cache_runtime.begin_request(self._cache_stack, cache_parameters, steps)
                self._denoiser.cache_stack = self._cache_stack
            yield
            if cache_parameters is not None:
                self._cache_runtime.end_request()
        except BaseException:
            if self._cache_runtime is not None:
                try:
                    self._cache_runtime.disable()
                except Exception:
                    self._cache_runtime = None
                    self._cache_stack = None
                    logger.exception("Cache-DiT cleanup also failed")
            raise
        finally:
            self._denoiser.cache_stack = None

    def _denoise(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        conditioning: PackedConditioning,
        steps: int,
        cache_parameters: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_template, audio_template, step_layouts = self._denoise_schedule(
            steps, self._scheduler_shifts["scheduler"], self._scheduler_shifts["audio_scheduler"], self._device
        )
        # Schedule tensors are read-only. Each request advances its own cursor.
        video_scheduler, audio_scheduler = copy(video_template), copy(audio_template)
        timestep_indices = conditioning.layout.timestep_indices
        with self._cache_request(cache_parameters, len(step_layouts)):
            for step, (times, mode) in enumerate(step_layouts):
                video_t = video_scheduler.timesteps[step]
                audio_t = audio_scheduler.timesteps[step]
                video_pred, audio_pred = self._denoiser(video, audio, times, timestep_indices[mode], conditioning)
                video = video_scheduler.step(video_pred, video_t, video, return_dict=False)[0]
                audio = audio_scheduler.step(audio_pred, audio_t, audio, return_dict=False)[0]
        return video, audio

    @torch.no_grad()
    def _prepare_reference_data(
        self,
        media_sources: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]],
        num_frames: int,
        fps: float,
    ) -> _ReferenceData:
        """Encode the validated reference media as conditioning for Ref2VA denoising."""
        blocks: list[ReferenceBlock] = []
        video_latents: list[torch.Tensor] = []
        audio_inputs: list[tuple[torch.Tensor, int]] = []
        for index, (name, _modality, tensor, parameters) in enumerate(media_sources):
            if name == "prompt_audio_in_video":
                continue
            if name == "image":
                image = unbatch_reference_image(tensor)
                pixels = self._prepare_reference_media(image, None, fps, num_frames)
                latent = self._video_decoder.encode_reference_condition(
                    pixels.to(self._device, torch.uint8).unsqueeze(0).unsqueeze(2)
                )
                blocks.append(ReferenceBlock("image", *latent.shape[2:]))
                video_latents.append(latent)
                continue
            if name == "prompt_video":
                video = unbatch_reference_video(tensor)
                source_fps = float(parameters["prompt_video_fps"])
                has_audio = index + 1 < len(media_sources) and media_sources[index + 1][0] == "prompt_audio_in_video"
                audio_latents = 0
                soundtrack = None
                if has_audio:
                    soundtrack = unbatch_reference_audio(media_sources[index + 1][2], AUDIO_CHANNELS)
                    soundtrack, audio_latents = self._prepare_reference_audio(soundtrack, num_frames, fps)
                video_pixels = self._prepare_reference_media(video, source_fps, fps, num_frames)
                latent = self._video_decoder.encode_reference_condition(
                    video_pixels.permute(1, 0, 2, 3).to(self._device, torch.uint8).unsqueeze(0)
                )
                blocks.append(ReferenceBlock("video", *latent.shape[2:], audio_latents=audio_latents))
                video_latents.append(latent)
                if soundtrack is not None:
                    audio_inputs.append((soundtrack, AUDIO_CHANNELS * audio_latents))
                continue
            audio = unbatch_reference_audio(tensor, AUDIO_CHANNELS)
            audio, audio_latents = self._prepare_reference_audio(audio, num_frames, fps)
            blocks.append(ReferenceBlock("audio", audio_latents=audio_latents))
            audio_inputs.append((audio, AUDIO_CHANNELS * audio_latents))
        audio_rows = tuple(self._reference_audio_rows(waveform, row_count) for waveform, row_count in audio_inputs)
        return _ReferenceData(tuple(blocks), tuple(video_latents), audio_rows)

    def _reference_audio_rows(self, waveform: torch.Tensor, row_count: int) -> torch.Tensor:
        if self._tp.rank == 0:
            row = self._audio_codec.encode_reference_rows(waveform.to(self._device, torch.float32).contiguous())
        else:
            row = torch.empty(
                (1, row_count, self._audio_geometry.latent_channels),
                dtype=torch.float32,
                device=self._device,
            )
        if self._tp_broadcast is not None:
            return self._tp_broadcast(row, 0)
        if self._tp.size > 1:
            raise RuntimeError("MiniMax-H3 Ref2VA requires a TP broadcast callback")
        return row

    @torch.no_grad()
    def _generate_reference(
        self,
        prompt_embed: torch.Tensor,
        prompt_tags: list[int],
        media_sources: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]],
        height: int,
        width: int,
        frames: int,
        fps: float,
        sampling_rate: int,
        steps: int,
        seed: int,
        cache_parameters: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        geometry = self._video_geometry(height, width, frames)
        duration = geometry.output_frames / fps
        if not 5 <= duration <= 15 or sampling_rate != self._audio_geometry.sampling_rate:
            raise ValueError("MiniMax-H3 requires 5–15 seconds after alignment and the checkpoint sampling rate")
        audio_latents = floor(duration * (sampling_rate // self._audio_geometry.hop_length) + 0.5)
        video_config = self._denoiser.model.config

        references = self._prepare_reference_data(media_sources, geometry.output_frames, fps)
        if references.blocks:
            layout = build_reference_layout(prompt_tags, references.blocks, geometry, audio_latents, self._device)
        else:
            layout = self._packed_layout(tuple(prompt_tags), geometry, audio_latents, self._device)
        video_template, audio_template, step_layouts = self._denoise_schedule(
            steps, self._scheduler_shifts["scheduler"], self._scheduler_shifts["audio_scheduler"], self._device
        )
        video_scheduler, audio_scheduler = copy(video_template), copy(audio_template)
        if references.video_latents:
            reference_generator = torch.Generator(device="cpu").manual_seed(seed)
            packed_references = []
            for latent in references.video_latents:
                noise = torch.randn(latent.shape, generator=reference_generator, dtype=torch.float32).to(self._device)
                noised = video_scheduler.scale_noise(latent.to(self._device), _KEYFRAME_NOISE_AUG, noise)
                packed_references.append(geometry.patchify(noised).contiguous())
            condition_rows = torch.cat(packed_references, dim=1).contiguous()
        else:
            condition_rows = torch.empty(
                (1, 0, video_config.in_channels * geometry.patch_height * geometry.patch_width),
                dtype=torch.float32,
                device=self._device,
            )
        if references.audio_rows:
            audio_condition_rows = torch.cat(references.audio_rows, dim=1).contiguous()
        else:
            audio_condition_rows = torch.empty(
                (1, 0, video_config.audio_in_channels), dtype=torch.float32, device=self._device
            )

        audio_shape = (1, AUDIO_CHANNELS * audio_latents, video_config.audio_in_channels)
        video, audio = self._initial_noise(geometry, video_config.in_channels, audio_shape, seed, self._device)
        video = torch.cat([condition_rows, video], dim=1)
        audio = torch.cat([audio_condition_rows, audio], dim=1)
        conditioning = self._denoiser.prepare_conditioning(prompt_embed, layout)
        video, audio = self._denoise_reference(
            video, audio, conditioning, video_scheduler, audio_scheduler, step_layouts, cache_parameters
        )
        video = video[:, layout.num_condition_video_rows :]
        audio = audio[:, layout.num_condition_audio_rows :]

        return self._decode_output(video, audio, geometry, audio_latents, floor(duration * sampling_rate + 0.5))

    def _denoise_reference(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        conditioning: PackedConditioning,
        video_scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        step_layouts: tuple[tuple[torch.Tensor, int], ...],
        cache_parameters: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layout = conditioning.layout
        video = video.clone()
        audio = audio.clone()
        reference_layouts = build_reference_step_layouts(
            layout, video_scheduler.timesteps, step_layouts, _KEYFRAME_NOISE_AUG
        )
        with self._cache_request(cache_parameters, len(reference_layouts)):
            for step, (timesteps, timestep_indices) in enumerate(reference_layouts):
                video_t = video_scheduler.timesteps[step]
                audio_t = audio_scheduler.timesteps[step]
                video_pred, audio_pred = self._denoiser(video, audio, timesteps, timestep_indices, conditioning)
                if layout.num_condition_video_rows:
                    video[:, layout.num_condition_video_rows :] = video_scheduler.step(
                        video_pred[:, layout.num_condition_video_rows :].float(),
                        video_t,
                        video[:, layout.num_condition_video_rows :],
                        return_dict=False,
                    )[0]
                else:
                    video = video_scheduler.step(video_pred.float(), video_t, video, return_dict=False)[0]
                if layout.num_condition_audio_rows:
                    audio[:, layout.num_condition_audio_rows :] = audio_scheduler.step(
                        audio_pred[:, layout.num_condition_audio_rows :].float(),
                        audio_t,
                        audio[:, layout.num_condition_audio_rows :],
                        return_dict=False,
                    )[0]
                else:
                    audio = audio_scheduler.step(audio_pred.float(), audio_t, audio, return_dict=False)[0]
        return video, audio
