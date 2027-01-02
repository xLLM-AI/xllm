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

import os
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from math import floor, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from diffusers import MiniMaxH3Scheduler

from scripts.logger import logger
from xllm.python.device_stream import get_device_stream
from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.fasth3 import DMD_RUNGS, PDD_MAX_T, PDD_NODES, FastH3, load_fasth3
from xllm_omni.python.dit.models.transformers.minimax_h3 import AUDIO_CHANNELS as _AUDIO_CHANNELS
from xllm_omni.python.dit.models.transformers.minimax_h3 import (
    ROPE_FRAME_SCALE,
    MiniMaxH3Denoiser,
    PackedConditioning,
    PackedLayout,
    build_reference_layout,
    build_step_layouts,
    fill_audio_rope_positions,
    supports_h3_tp_collectives,
    video_rope_time_positions,
)
from xllm_omni.python.dit.models.vaes.minimax_h3_vae import (
    TileParallel,
    load_audio_decoder,
    load_audio_geometry,
    load_video_decoder,
)
from xllm_omni.python.dit.parallel import (
    AsyncExchange,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    w8a8_tensor_names,
)
from xllm_omni.python.dit.stages.minimax_h3_media import encode_reference_media, prepare_keyframe_image

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.rainfusion.backend import MinimaxH3RainfusionRequest

_KEYFRAME_NOISE_AUG = 0.999
_PDDBlock = tuple[int, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _VideoGeometry:
    latent_frames: int
    latent_height: int
    latent_width: int
    output_frames: int
    spatial_ratio: int
    temporal_ratio: int
    latents_per_clip: int
    patch_height: int
    patch_width: int

    def patchify(self, latent: torch.Tensor) -> torch.Tensor:
        channels = latent.shape[1]
        ph, pw = self.patch_height, self.patch_width
        shape = (1, channels, self.latent_frames, self.latent_height // ph, ph, self.latent_width // pw, pw)
        return latent.reshape(shape).permute(0, 2, 3, 5, 1, 4, 6).reshape(1, -1, channels * ph * pw)

    def unpatchify(self, rows: torch.Tensor) -> torch.Tensor:
        ph, pw = self.patch_height, self.patch_width
        shape = (1, self.latent_frames, self.latent_height // ph, self.latent_width // pw, -1, ph, pw)
        return (
            rows.reshape(shape)
            .permute(0, 4, 1, 2, 5, 3, 6)
            .reshape(1, -1, self.latent_frames, self.latent_height, self.latent_width)
        )


def _spatial_grid(size: int, patch: int, area_root: float, spatial_ratio: int) -> torch.Tensor:
    count = size // patch
    side = size / area_root
    return ((1 - side) / 2 + torch.arange(count, dtype=torch.float64) * (side / count)) * spatial_ratio * patch


def _build_layout(
    tags: tuple[int, ...],
    geometry: _VideoGeometry,
    audio_latents: int,
    device: torch.device,
    keyframe_count: int = 0,
    last_only: bool = False,
    trim_frames: int = 0,
) -> PackedLayout:
    text_rows = len(tags)
    audio_rows = _AUDIO_CHANNELS * audio_latents
    area_root = sqrt(geometry.latent_height * geometry.latent_width)
    height = _spatial_grid(geometry.latent_height, geometry.patch_height, area_root, geometry.spatial_ratio)
    width = _spatial_grid(geometry.latent_width, geometry.patch_width, area_root, geometry.spatial_ratio)

    time_positions, duration = video_rope_time_positions(geometry.latent_frames, float(text_rows), geometry)
    video_pos = torch.cartesian_prod(time_positions, height, width)
    keyframe_times = [float(text_rows)] if keyframe_count and not last_only else []
    if last_only or keyframe_count == 2:
        # The last anchor belongs on the delivered tail, before any padded frames.
        keyframe_times.append(text_rows + (duration - (1 + trim_frames) * ROPE_FRAME_SCALE))
    keyframe_pos = torch.cartesian_prod(torch.tensor(keyframe_times, dtype=torch.float64), height, width)
    condition_rows = keyframe_pos.shape[0]

    text_pos = torch.zeros((text_rows, 3), dtype=torch.float64)
    text_pos[:, 0] = torch.arange(text_rows, dtype=torch.float64)
    audio_pos = torch.zeros((audio_rows, 3), dtype=torch.float64)
    fill_audio_rope_positions(audio_pos, audio_latents, float(text_rows), width)

    audio_start = text_rows + condition_rows
    video_start = audio_start + audio_rows
    video_end = video_start + video_pos.shape[0]
    video_indices = torch.arange(video_start, video_end, dtype=torch.long)
    timestep_indices = None
    if condition_rows:
        video_indices = torch.cat((torch.arange(text_rows, audio_start, dtype=torch.long), video_indices))
    else:
        audio_mask = torch.zeros(video_end, dtype=torch.long)
        audio_mask[audio_start:video_start] = 1
        timestep_indices = (
            torch.zeros_like(audio_mask).to(device),
            audio_mask.to(device),
            (1 - audio_mask).to(device),
        )
    return PackedLayout(
        positions=torch.cat((text_pos, keyframe_pos, audio_pos, video_pos)).to(device=device, dtype=torch.float32),
        tags=torch.tensor(
            list(tags) + [0] * condition_rows + [2] * audio_rows + [0] * video_pos.shape[0],
            dtype=torch.long,
        ).to(device),
        video_indices=video_indices.to(device),
        audio_indices=torch.arange(audio_start, video_start, dtype=torch.long).to(device),
        text_indices=torch.arange(text_rows, dtype=torch.long).to(device),
        timestep_indices=timestep_indices,
        num_condition_video_rows=condition_rows,
        text_audio_video_order=not condition_rows,
    )


def _prepare_noise(
    geometry: _VideoGeometry, video_channels: int, audio_shape: tuple[int, int, int], seed: int, device: torch.device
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
    steps: int, video_shift: float, audio_shift: float, device: torch.device, release: FastH3 | None = None
) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler, tuple[tuple[torch.Tensor, int], ...], tuple[_PDDBlock, ...]]:
    schedulers = []
    weights = []
    # Diffusers counts grid points, including the terminal sigma. Keep the
    # ordering decisions on CPU until the complete schedule is ready.
    for shift in (video_shift, audio_shift):
        if release is None:
            scheduler = MiniMaxH3Scheduler(shift=shift)
            scheduler.set_timesteps(steps + 1, device="cpu")
        else:
            scheduler = MiniMaxH3Scheduler(shift=shift, shift_provided_sigmas=False)
            if release is FastH3.V2:
                base = torch.tensor((*DMD_RUNGS, 0), dtype=torch.float32) / 1000
                sigmas = shift * base / (1 + (shift - 1) * base)
            else:
                # PDD shifts the fine grid around a fixed 0.999 endpoint. Fuse
                # each block's velocities before taking one coarse Euler step.
                base = torch.linspace(PDD_MAX_T, 0, PDD_NODES[-1] + 1, dtype=torch.float64)
                fine = shift * base * PDD_MAX_T / (PDD_MAX_T + (shift - 1) * base)
                delta = fine.diff().view(steps, -1)
                weights.append((delta / delta.sum(dim=1, keepdim=True)).to(device=device, dtype=torch.float32))
                sigmas = fine[list(PDD_NODES)].float()
            scheduler.set_timesteps(sigmas=sigmas, device="cpu")
        scheduler.set_begin_index(0)
        schedulers.append(scheduler)
    video_scheduler, audio_scheduler = schedulers
    pdd_blocks = tuple(zip(PDD_NODES[:-1], *weights, strict=True)) if weights else ()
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
    return video_scheduler, audio_scheduler, step_layouts, pdd_blocks


def _step_generated_rows(
    scheduler: MiniMaxH3Scheduler,
    timestep: torch.Tensor,
    rows: torch.Tensor,
    prediction: torch.Tensor,
    condition_rows: int,
    ref2va: bool,
) -> torch.Tensor:
    if condition_rows:
        target = rows[:, condition_rows:]
        prediction = prediction[:, condition_rows:].float()
        target.copy_(scheduler.step(prediction, timestep, target, return_dict=False)[0])
        return rows
    if ref2va:
        prediction = prediction.float()
    return scheduler.step(prediction, timestep, rows, return_dict=False)[0]


def _pack_video_conditions(
    latents: Sequence[torch.Tensor], geometry: _VideoGeometry, scheduler: MiniMaxH3Scheduler, seed: int
) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    packed = []
    for latent in latents:
        noise = torch.randn(latent.shape, generator=generator, dtype=torch.float32, device="cpu").to(latent.device)
        noised = scheduler.scale_noise(latent, _KEYFRAME_NOISE_AUG, noise)
        frames, height, width = latent.shape[-3:]
        condition_geometry = replace(geometry, latent_frames=frames, latent_height=height, latent_width=width)
        packed.append(condition_geometry.patchify(noised).contiguous())
    return packed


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
        encoder_tp: tuple[int, int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        encoder_rank: int = 0,
        encoder_offload: str = "auto",
        encoder_broadcast: Callable[[torch.Tensor, int], None] | None = None,
        conditioning_cache_mib: int = 0,
        rainfusion_enabled: bool = False,
        rainfusion_wide: bool = False,
        w8a8_enabled: bool = False,
        component_quantization: Mapping[str, tuple[str, Mapping[str, str]]] | None = None,
        vae_decoder_partition: bool = False,
        video_vae_fp16: bool = False,
        vae_barrier: Callable[[], None] | None = None,
        sp_exchange_async: AsyncExchange | None = None,
    ) -> None:
        if video_vae_fp16 and vae_decoder_partition:
            raise ValueError("MiniMax-H3 FP16 video VAE decode cannot be combined with VAE decoder partitioning")
        self._device = torch.device(device)
        if video_vae_fp16 and self._device.type != "npu":
            raise ValueError("MiniMax-H3 FP16 video VAE decode requires an NPU")
        if task_type not in ("fl2va", "ref2va"):
            raise ValueError(f"Unsupported MiniMax-H3 task_type: {task_type}")
        if tp_size > 1 and tp_broadcast is None:
            raise ValueError("MiniMax-H3 requires a TP broadcast callback for media conditioning")
        self._cache_runtime = None
        self._cache_stack = None
        self._cache_reduce_mean = None
        self._tp_collectives: tuple[Callable[[], str], Callable[[torch.Tensor], torch.Tensor]] | None = None
        self._encoder_tp = encoder_tp
        self._encoder_rank = encoder_rank
        self._encoder_broadcast = encoder_broadcast
        self._conditioning_cache_budget_bytes = conditioning_cache_mib << 20
        self._conditioning_cache_used_bytes = 0
        self._conditioning_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._conditioning_by_request_id: dict[str, torch.Tensor] = {}
        self._laser_attention_enabled = laser_attention_enabled
        self._video_vae_fp16 = video_vae_fp16
        self._is_driver = is_driver
        self._task_type = task_type
        self._fasth3: FastH3 | None = None
        self._transformer_component = "transformer_ref" if task_type == "ref2va" else "transformer"
        quant_method, descriptions = (component_quantization or {}).get(self._transformer_component, ("", {}))
        self._serialized_w8a8_tensors = w8a8_tensor_names(quant_method, descriptions, "MiniMax-H3")
        self._offload_encoder = encoder_offload == "always"
        self._auto_offload = encoder_offload == "auto"
        if encoder_tp and self._auto_offload and self._device.type == "npu":
            # BF16 Ref2VA with DiT TP2 and Qwen TP4 exhausted 64 GiB. Smaller
            # shards of either model reduce the per-rank weight footprint.
            self._offload_encoder = (
                task_type == "ref2va"
                and not (w8a8_enabled or self._serialized_w8a8_tensors)
                and tp_size <= 2
                and encoder_tp[1] <= 4
                and torch.npu.get_device_properties(self._device).total_memory <= 64 << 30
            )
        self._stage_decoder = False
        if encoder_tp and self._auto_offload and not self._offload_encoder:
            resident = os.getenv("XLLM_H3_QWEN_RESIDENT_LAYERS", "0")
            if resident not in ("0", "nondecoder"):
                raise ValueError("Expected XLLM_H3_QWEN_RESIDENT_LAYERS to be 0 or nondecoder")
            self._stage_decoder = resident == "nondecoder"
        if w8a8_enabled and self._serialized_w8a8_tensors:
            raise ValueError("Disable dit_online_quantization when loading a serialized MiniMax-H3 W8A8 checkpoint")
        self._rainfusion_enabled = rainfusion_enabled
        self._rainfusion_wide = rainfusion_wide
        self._w8a8_enabled = w8a8_enabled
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather, tp_broadcast)
        self._sp = SequenceParallel(sp_rank, sp_size, sp_gather, sp_exchange, sp_exchange_async)
        self._tiles = TileParallel(vae_rank, vae_size, vae_gather, vae_barrier, is_driver=is_driver)
        self._vae_decoder_partition = vae_decoder_partition
        self._scheduler_shifts = {"scheduler": 12.0, "audio_scheduler": 3.0}
        self._packed_layout = lru_cache(maxsize=1)(_build_layout)
        self._initial_noise = lru_cache(maxsize=1)(_prepare_noise)
        self._denoise_schedule = lru_cache(maxsize=1)(_build_denoise_schedule)

    def set_cache_reduce_mean(self, callback: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self._cache_reduce_mean = callback

    def set_tp_collectives(
        self,
        comm_name: Callable[[], str],
        gather_tokens: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        if supports_h3_tp_collectives(self._device, self._tp.size):
            self._tp_collectives = comm_name, gather_tokens

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        audio_weights = self._tp.rank == 0 if self._task_type == "ref2va" else self._is_driver
        encoder = (ComponentLoad("text_encoder"),) if self._encoder_tp else ()
        return encoder + (
            ComponentLoad(self._transformer_component),
            ComponentLoad("vae"),
            ComponentLoad("audio_vae", load_weights=audio_weights),
            ComponentLoad("scheduler", required=False, load_weights=False),
            ComponentLoad("audio_scheduler", required=False, load_weights=False),
        )

    def _place_nondecoder(self, encoder: torch.nn.Module) -> None:
        text = encoder.language_model
        if not isinstance(text.norm, torch.nn.Identity):
            raise ValueError("Expected pre-norm H3 conditioning")
        resident = (encoder.visual, text.embed_tokens, text.rotary_emb)
        seen = {weight for module in resident for weight in module.parameters()}
        for layer in text.layers:
            if next(layer.buffers(), None) is not None or not seen.isdisjoint(layer.parameters()):
                raise ValueError("Expected independent buffer-free Qwen decoder layers")
            seen.update(layer.parameters())
        for module in resident:
            module.to(self._device)

    @contextmanager
    def _encoder_on_device(self) -> Iterator[None]:
        if self._stage_decoder:
            with ExitStack() as hooks, ExitStack() as restore:

                def load(layer: torch.nn.Module, args: tuple) -> None:
                    # Snapshot tied names before swapping any read-only CPU weights.
                    copies = {}
                    for name, weight in list(layer.named_parameters(remove_duplicate=False)):
                        if weight not in copies:
                            copies[weight] = torch.nn.Parameter(weight.to(self._device, copy=True), requires_grad=False)
                        path, _, key = name.rpartition(".")
                        owner = layer.get_submodule(path)
                        restore.callback(setattr, owner, key, weight)
                        setattr(owner, key, copies[weight])

                def unload(layer: torch.nn.Module, args: tuple, output: Any) -> None:
                    restore.close()

                # Existing local hooks must see the same weights as the forward pass.
                for layer in self._encoder.language_model.layers:
                    hooks.enter_context(layer.register_forward_pre_hook(load, prepend=True))
                    hooks.enter_context(layer.register_forward_hook(unload))
                yield
            return
        if not self._offload_encoder:
            yield
            return
        try:
            # Module.to can fail after moving only part of the encoder.
            self._encoder.to(self._device)
            yield
        except BaseException:
            try:
                self._encoder.cpu()
            except Exception:
                logger.exception("MiniMax-H3 encoder offload also failed")
            raise
        else:
            self._encoder.cpu()

    @torch.no_grad()
    def prepare_conditioning(
        self,
        inputs: dict[str, torch.Tensor],
        key: str,
        request_ids: Sequence[str],
        probe: bool = False,
        progress_callback: Callable[[int, int], bool] | None = None,
    ) -> bool:
        hidden = self._conditioning_cache.pop(key, None)
        hit = hidden is not None
        if self._conditioning_cache_budget_bytes and self._encoder_tp[1] > 1:
            # All encoder ranks must enter the same Qwen collectives.
            _, size, reduce = self._encoder_tp
            votes = torch.tensor([float(hit)], device=self._device)
            hit = reduce(votes).item() == size
        if hit:
            self._conditioning_cache[key] = hidden
            self._conditioning_by_request_id.update(dict.fromkeys(request_ids, hidden))
            return True
        if hidden is not None:
            self._conditioning_cache_used_bytes -= hidden.untyped_storage().nbytes()
        if probe or (progress_callback and progress_callback(0, 0)):
            return False
        inputs = {name: value.to(self._device) for name, value in inputs.items()}
        with self._encoder_on_device():
            if self._offload_encoder and progress_callback and progress_callback(0, 0):
                return False
            hidden = self._encoder(**inputs, use_cache=False).last_hidden_state.contiguous()
        if progress_callback and progress_callback(0, 0):
            return False
        if hidden.dtype != torch.bfloat16 or hidden.shape != (1, inputs["input_ids"].shape[1], 5120):
            raise ValueError("Expected H3 BF16 conditioning with shape [1, L, 5120]")
        self._conditioning_by_request_id.update(dict.fromkeys(request_ids, hidden))
        size = hidden.untyped_storage().nbytes()
        if size <= self._conditioning_cache_budget_bytes:
            while self._conditioning_cache_used_bytes + size > self._conditioning_cache_budget_bytes:
                _, evicted = self._conditioning_cache.popitem(last=False)
                self._conditioning_cache_used_bytes -= evicted.untyped_storage().nbytes()
            self._conditioning_cache[key] = hidden
            self._conditioning_cache_used_bytes += size
        return False

    def release_conditioning(self, request_id: str) -> None:
        # A group cancelled before Qwen completed has no prepared slots.
        self._conditioning_by_request_id.pop(request_id, None)

    def _take_conditioning(self, parameters: Mapping[str, Any]) -> torch.Tensor:
        encoder_root_rank = parameters["encoder_root_rank"]
        broadcast = parameters["broadcast"]
        owns_slot = (
            self._encoder_tp is not None
            and encoder_root_rank <= self._encoder_rank < encoder_root_rank + self._encoder_tp[1]
        )
        if not broadcast or owns_slot:
            hidden = self._conditioning_by_request_id.pop(parameters["request_id"])
        else:
            hidden = torch.empty(
                (1, len(parameters["prompt_token_tags"]), 5120), device=self._device, dtype=torch.bfloat16
            )
        if broadcast:
            self._encoder_broadcast(hidden, encoder_root_rank)
        return hidden

    def _select_omni_staging(self) -> bool:
        _, size, reduce = self._encoder_tp
        supported = (
            self._auto_offload
            and self._offload_encoder
            and self._tp.size == self._sp.size == 2
            and size == self._tiles.size == 4
            and not self._conditioning_cache_budget_bytes
        )
        # Reloading all Qwen layers alongside the warm video working set can
        # exhaust the allocator on 64 GiB ranks. Keep an explicit opt-out.
        option = os.getenv("XLLM_FASTH3_OMNI_STAGE_DECODER", "1" if supported else "0")
        # Even disabled ranks must vote. Reject invalid settings on every rank
        # before any worker starts placing weights or enters Qwen collectives.
        enabled = option == "1" and supported
        invalid = option != "0" and not enabled
        votes = torch.tensor([float(enabled), float(invalid)], device=self._device)
        count, errors = (reduce(votes) if size > 1 else votes).tolist()
        if errors or count not in (0, size):
            raise ValueError(
                "XLLM_FASTH3_OMNI_STAGE_DECODER must be uniformly 0 or 1; 1 requires protected auto "
                "offload, DiT TP2/SP2, shared Qwen TP4, VAE4 and no conditioning cache"
            )
        return count == size

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "text_encoder" and self._encoder_tp:
            from xllm_omni.python.dit.minimax_h3_conditioning import load_parallel_encoder

            if self._task_type == "ref2va" and load_fasth3(Path(path).parent, self._task_type) is FastH3.OMNI:
                if self._select_omni_staging():
                    self._stage_decoder = True
            rank, size, reduce = self._encoder_tp
            group = TensorParallel(rank, size, reduce, self._tp.gather)
            device = torch.device("cpu") if self._offload_encoder or self._stage_decoder else self._device
            encoder = load_parallel_encoder(path, shards, device, group)
            if self._stage_decoder:
                self._place_nondecoder(encoder)
            self._encoder = encoder
        elif name == self._transformer_component:
            self._fasth3 = load_fasth3(Path(path).parent, self._task_type)
            if (
                self._fasth3 is FastH3.OMNI
                and not self._encoder_tp
                and os.getenv("XLLM_FASTH3_OMNI_STAGE_DECODER", "0") != "0"
            ):
                raise ValueError("FastH3 Omni decoder staging requires a shared encoder on every rank")
            if self._fasth3 is not None:
                self._scheduler_shifts["scheduler"] = self._fasth3.video_shift
            self._denoiser = MiniMaxH3Denoiser(
                path,
                shards,
                self._device,
                self._tp,
                self._sp,
                laser_attention_enabled=self._laser_attention_enabled,
                tp_collectives=self._tp_collectives,
                rainfusion_enabled=self._rainfusion_enabled,
                w8a8_enabled=self._w8a8_enabled,
                serialized_w8a8_tensors=self._serialized_w8a8_tensors,
                vsa_tile_size=self._fasth3.tile_size if self._fasth3 is not None else None,
            )
        elif name == "vae":
            self._video_decoder = load_video_decoder(
                path,
                shards,
                self._device,
                self._tiles,
                with_encoder=self._task_type == "ref2va" or self._tp.rank == 0,
                encoder_on_cpu=self._task_type == "fl2va",
                partition=self._tp if self._vae_decoder_partition else None,
                decode_fp16=self._video_vae_fp16,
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
            shift = float(config.get("shift", self._scheduler_shifts[name]))
            if self._fasth3 is not None and shift != self._scheduler_shifts[name]:
                raise ValueError(f"FastH3 {name} shift conflicts with fastvideo_inference.json")
            self._scheduler_shifts[name] = shift
        else:
            raise ValueError(f"Unknown MiniMax-H3 component: {name}")

    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if batch["batch_size"] != 1:
            raise ValueError("MiniMax-H3 requires one prompt")
        name, embedding, parameters = next(
            source for source in batch["tensor_sources"] if source[0] in ("prompt_embed", "conditioning")
        )
        if name == "conditioning":
            embedding = self._take_conditioning(parameters)
        generation = batch["generation_params"]
        cache_parameters = generation["cache_dit_params"] if generation["enable_cache_dit"] else None
        output = self._generate(
            prompt_embed=embedding,
            prompt_tags=parameters["prompt_token_tags"],
            height=generation["height"],
            width=generation["width"],
            frames=generation["seconds"] * 24 if generation.get("use_exact_duration") else generation["num_frames"],
            exact_frames=generation.get("use_exact_duration", False),
            fps=generation["video_fps"],
            sampling_rate=generation["audio_sampling_rate"],
            steps=generation["num_inference_steps"],
            seed=generation["seed"] if generation["seed_is_set"] else 42,
            cache_parameters=cache_parameters,
            progress_callback=batch.get("progress_callback"),
            media_sources=batch["media_sources"],
        )
        if output is None:
            return [], []
        video, audio = output
        return [video], [audio]

    def _video_geometry(self, height: int, width: int, frames: int) -> _VideoGeometry:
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
        return _VideoGeometry(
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

    def _prepare_keyframes(
        self,
        images: Sequence[torch.Tensor],
        geometry: _VideoGeometry,
        scheduler: MiniMaxH3Scheduler,
        seed: int,
        condition_rows: int,
        row_width: int,
    ) -> torch.Tensor:
        if self._tp.rank == 0:
            if self._video_decoder.quant_conv.weight.device != self._device:
                self._video_decoder.encoder.to(self._device)
                self._video_decoder.quant_conv.to(self._device)
            height = geometry.latent_height * geometry.spatial_ratio
            width = geometry.latent_width * geometry.spatial_ratio
            latents = []
            for index, image in enumerate(images):
                pixels = prepare_keyframe_image(image, height, width, is_follower=index > 0)
                pixels = pixels.to(self._device, torch.uint8).unsqueeze(0).unsqueeze(2)
                latents.append(self._video_decoder.encode_reference_condition(pixels))
            rows = torch.cat(_pack_video_conditions(latents, geometry, scheduler, seed), dim=1)
        else:
            rows = torch.empty((1, condition_rows, row_width), device=self._device, dtype=torch.float32)
        if self._tp.size > 1:
            rows = self._tp.broadcast(rows, 0)
        return rows

    def _decode_output(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        geometry: _VideoGeometry,
        audio_latents: int,
        audio_samples: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        video_latents = geometry.unpatchify(video)
        audio_stream = self._audio_stream if self._is_driver else None
        if audio_stream is not None:
            audio_stream.wait_for_current()
            with audio_stream.activate():
                audio_stream.record_on_current(audio)
                audio = audio.reshape(_AUDIO_CHANNELS, audio_latents, -1).transpose(1, 2)
                waveform = self._audio_decoder.decode(audio * self._audio_std + self._audio_mean, return_dict=False)[0]
                waveform = waveform.transpose(0, 1)[..., :audio_samples].contiguous()
        video_bytes = self._video_decoder.decode_pixels(video_latents, packed_rgb24=True)
        del video_latents
        if audio_stream is None:
            return None
        assert video_bytes is not None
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
        *,
        exact_frames: bool = False,
        progress_callback: Callable[[int, int], bool] | None = None,
        media_sources: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]] = (),
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fasth3 is not None:
            self._fasth3.validate_request(steps, cache_parameters is not None, [item[1] for item in media_sources])
        geometry = self._video_geometry(height, width, frames)
        duration = geometry.output_frames / fps
        trim_frames = geometry.output_frames - frames if exact_frames else 0
        if sampling_rate != self._audio_geometry.sampling_rate:
            raise ValueError("MiniMax-H3 requires the checkpoint sampling rate")
        audio_latents = floor(duration * (sampling_rate // self._audio_geometry.hop_length) + 0.5)
        video_config = self._denoiser.model.config

        video_template, audio_template, step_layouts, pdd_blocks = self._denoise_schedule(
            steps,
            self._scheduler_shifts["scheduler"],
            self._scheduler_shifts["audio_scheduler"],
            self._device,
            self._fasth3,
        )
        # Schedule tensors are read-only. Each request advances its own cursor.
        video_scheduler, audio_scheduler = copy(video_template), copy(audio_template)
        audio_shape = (1, _AUDIO_CHANNELS * audio_latents, video_config.audio_in_channels)
        # The denoiser reads the initial noise and the scheduler returns new tensors.
        video, audio = self._initial_noise(geometry, video_config.in_channels, audio_shape, seed, self._device)
        if pdd_blocks:
            # Scale targets only, without mutating the cached unit noise.
            video = video * video_scheduler.sigmas[0]
            audio = audio * audio_scheduler.sigmas[0]
        if media_sources and self._task_type == "ref2va":
            references = encode_reference_media(
                media_sources,
                geometry.output_frames,
                fps,
                canvas_multiple=geometry.spatial_ratio * geometry.patch_height,
                video_encoder=self._video_decoder,
                audio_codec=self._audio_codec if self._tp.rank == 0 else None,
                audio_geometry=self._audio_geometry,
                tp=self._tp,
                device=self._device,
            )
            layout = build_reference_layout(
                prompt_tags, references.blocks, geometry, audio_latents, self._device, spatial_grid=_spatial_grid
            )
            if references.video_latents:
                packed_references = _pack_video_conditions(references.video_latents, geometry, video_scheduler, seed)
                video = torch.cat([*packed_references, video], dim=1)
            if references.audio_rows:
                audio = torch.cat([*references.audio_rows, audio], dim=1)
        else:
            keyframe_count = len(media_sources)
            last_only = keyframe_count == 1 and media_sources[0][0] == "last_image"
            layout = self._packed_layout(
                tuple(prompt_tags), geometry, audio_latents, self._device, keyframe_count, last_only, trim_frames
            )
            if keyframe_count:
                keyframes = self._prepare_keyframes(
                    [tensor for _, _, tensor, _ in media_sources],
                    geometry,
                    video_scheduler,
                    seed,
                    layout.num_condition_video_rows,
                    video.shape[-1],
                )
                video = torch.cat((keyframes, video), dim=1)

        grid_t = geometry.latent_frames
        grid_h = geometry.latent_height // geometry.patch_height
        grid_w = geometry.latent_width // geometry.patch_width
        video_grid = (grid_t, grid_h, grid_w) if self._fasth3 is not None else None
        conditioning = self._denoiser.prepare_conditioning(prompt_embed, layout, video_grid=video_grid)
        rainfusion_request = None
        if self._rainfusion_enabled:
            executed_steps = int(video_scheduler.timesteps.numel())
            rainfusion_request, rainfusion_reason = self._prepare_rainfusion(
                layout, grid_t, grid_h, grid_w, executed_steps
            )
            if rainfusion_request is None:
                logger.info(
                    "MINIMAX_H3_RF_ADMISSION rank=%d decision=DENSE_FALLBACK reason=%s "
                    "grid=%dx%dx%d valid_rows=%d video_start=%d steps=%d",
                    self._sp.rank * self._tp.size + self._tp.rank,
                    rainfusion_reason,
                    grid_t,
                    grid_h,
                    grid_w,
                    int(layout.tags.numel()),
                    int(layout.video_start),
                    executed_steps,
                )
            else:
                logger.info(
                    "MINIMAX_H3_RF_ADMISSION rank=%d decision=SPARSE policy=%s "
                    "storage_rows=%d grid=%dx%dx%d valid_rows=%d video_start=%d "
                    "steps=%d",
                    self._sp.rank * self._tp.size + self._tp.rank,
                    rainfusion_request.policy.name,
                    rainfusion_request.geometry.total_rows,
                    grid_t,
                    grid_h,
                    grid_w,
                    int(layout.tags.numel()),
                    int(layout.video_start),
                    executed_steps,
                )
        denoised = self._denoise(
            video,
            audio,
            conditioning,
            video_scheduler,
            audio_scheduler,
            step_layouts,
            cache_parameters,
            rainfusion_request,
            progress_callback,
            pdd_blocks=pdd_blocks,
        )
        if denoised is None:
            return None
        video, audio = denoised
        output = self._decode_output(
            video[:, layout.num_condition_video_rows :],
            audio[:, layout.num_condition_audio_rows :],
            geometry,
            audio_latents,
            floor((geometry.output_frames - trim_frames) * sampling_rate / fps + 0.5),
        )
        if output is None or not trim_frames:
            return output
        pixels, waveform = output
        return pixels[:, :frames], waveform

    def _prepare_rainfusion(
        self, layout: PackedLayout, grid_t: int, grid_h: int, grid_w: int, steps: int
    ) -> tuple["MinimaxH3RainfusionRequest | None", str]:
        if self._task_type == "fl2va" and layout.num_condition_video_rows:
            return None, "unsupported_keyframes"
        return self._denoiser.prepare_rainfusion(layout, grid_t, grid_h, grid_w, steps, wide=self._rainfusion_wide)

    @contextmanager
    def _cache_request(self, cache_parameters: Mapping[str, Any] | None, steps: int) -> Iterator[None]:
        try:
            if cache_parameters is None:
                if self._cache_runtime is not None:
                    self._cache_runtime.disable()
            else:
                from xllm_omni.python.dit.cache_dit.adapters.minimax_h3 import MiniMaxH3CacheStack
                from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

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
                self._cache_stack.configure_adaln(
                    self._tp, cache_parameters["Fn_compute_blocks"], cache_parameters["Bn_compute_blocks"]
                )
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
        video_scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        step_layouts: tuple[tuple[torch.Tensor, int], ...],
        cache_parameters: Mapping[str, Any] | None,
        rainfusion: "MinimaxH3RainfusionRequest | None",
        progress_callback: Callable[[int, int], bool] | None = None,
        *,
        pdd_blocks: tuple[_PDDBlock, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        layout = conditioning.layout
        time_inputs = build_step_layouts(
            layout,
            video_scheduler.timesteps,
            step_layouts,
            _KEYFRAME_NOISE_AUG,
            target_audio_times=audio_scheduler.timesteps if pdd_blocks else None,
        )
        ref2va = self._task_type == "ref2va"
        with self._cache_request(cache_parameters, len(time_inputs)):
            for step, (times, timestep_indices) in enumerate(time_inputs):
                if progress_callback is not None and progress_callback(step, len(time_inputs)):
                    return None
                video_t = video_scheduler.timesteps[step]
                audio_t = audio_scheduler.timesteps[step]
                step_rainfusion = (
                    rainfusion if rainfusion is not None and rainfusion.policy.includes_step(step) else None
                )
                video_pred, audio_pred = self._denoiser(
                    video,
                    audio,
                    times,
                    timestep_indices,
                    conditioning,
                    rainfusion=step_rainfusion,
                    pdd_block=pdd_blocks[step] if pdd_blocks else None,
                )
                if self._fasth3 is FastH3.V2:
                    video_pred, audio_pred = video_pred.float(), audio_pred.float()
                video = _step_generated_rows(
                    video_scheduler, video_t, video, video_pred, layout.num_condition_video_rows, ref2va
                )
                audio = _step_generated_rows(
                    audio_scheduler, audio_t, audio, audio_pred, layout.num_condition_audio_rows, ref2va
                )
        if progress_callback is not None and progress_callback(len(time_inputs), len(time_inputs)):
            return None
        return video, audio
