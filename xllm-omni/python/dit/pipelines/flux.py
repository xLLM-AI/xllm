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

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from typing import Any, ClassVar

import numpy as np
import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxControlPipeline,
    FluxFillPipeline,
    FluxPipeline,
)
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

from scripts.logger import logger
from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.models.transformers.flux import load_transformer
from xllm_omni.python.dit.parallel import StateDictShard, load_component_weights


def _image(pixels: torch.Tensor) -> Image.Image:
    # Use the same resizing and mask conversion as the PIL input path.
    return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())


def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = latents.shape
    patches = latents.reshape(batch_size, channels, height // 2, 2, width // 2, 2)
    return patches.permute(0, 2, 4, 1, 3, 5).reshape(batch_size, -1, channels * 4)


def _unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
    # The transformer sees one token per 2x2 latent patch, with the four pixels
    # of a patch folded into the channel axis.
    patch = vae_scale_factor * 2
    height, width = 2 * (height // patch), 2 * (width // patch)
    batch_size, channels = latents.shape[0], latents.shape[2] // 4
    latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
    return latents.permute(0, 3, 1, 4, 2, 5).reshape(batch_size, channels, height, width)


class FluxT2IPipeline:
    pipeline_class: ClassVar[type] = FluxPipeline
    in_channels = 64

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
        *,
        laser_attention_enabled: bool = False,
    ) -> None:
        self._device = torch.device(device)
        self._is_driver = is_driver
        self._components: dict[str, Any] = {}
        self._cache_reduce_mean: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._cache_runtime = None
        self._cache_stack = None

    def set_cache_reduce_mean(self, callback: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self._cache_reduce_mean = callback

    def _disable_cache(self) -> None:
        runtime = self._cache_runtime
        self._cache_runtime = None
        self._cache_stack = None
        if runtime is not None:
            runtime.disable()

    @contextmanager
    def _cache_request(self, generation: Mapping[str, Any], steps: int) -> Iterator[torch.nn.Module | None]:
        if not generation["enable_cache_dit"]:
            self._disable_cache()
            yield None
            return

        from xllm_omni.python.dit.cache_dit.adapters.flux import FluxCacheStack
        from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

        if self._cache_runtime is None:
            if self._cache_reduce_mean is None:
                raise RuntimeError("Cache-DiT requires the xLLM statistics callback")
            self._cache_stack = FluxCacheStack(self._components["transformer"])
            self._cache_runtime = CacheDiTRuntime(
                self._cache_reduce_mean, rank=0, parallel_size=1, forward_pattern="Pattern_1"
            )
        try:
            self._cache_runtime.begin_request(self._cache_stack, generation["cache_dit_params"], steps)
            yield self._cache_stack
            self._cache_runtime.end_request()
        except BaseException:
            try:
                self._disable_cache()
            except Exception:
                logger.exception("Failed to detach FLUX Cache-DiT after a request error")
            raise

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        return (
            ComponentLoad("transformer"),
            ComponentLoad("text_encoder"),
            ComponentLoad("tokenizer", load_weights=False),
            ComponentLoad("text_encoder_2"),
            ComponentLoad("tokenizer_2", load_weights=False),
            ComponentLoad("vae"),
            ComponentLoad("scheduler", load_weights=False),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "transformer":
            self._disable_cache()
            component = load_transformer(path, shards, self._device, self.in_channels)
        elif name == "text_encoder":
            config = CLIPTextConfig.from_pretrained(path, local_files_only=True)
            with torch.device("meta"):
                component = CLIPTextModel(config)
            # CLIP position IDs are non-persistent and stay on meta after weight loading.
            component.embeddings.position_ids = torch.arange(config.max_position_embeddings, device=self._device)[None]
            # The checkpoint keeps the nesting CLIPTextModel had before it was
            # flattened, so load through a holder that restores the prefix.
            holder = torch.nn.Module()
            holder.text_model = component
            load_component_weights(holder, shards, self._device, lambda _: torch.bfloat16)
        elif name == "text_encoder_2":
            config = T5Config.from_pretrained(path, local_files_only=True)
            with torch.device("meta"):
                component = T5EncoderModel(config)
            component.tie_weights()
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
        elif name == "tokenizer":
            component = CLIPTokenizer.from_pretrained(path, local_files_only=True)
        elif name == "tokenizer_2":
            component = T5TokenizerFast.from_pretrained(path, local_files_only=True)
        elif name == "vae":
            config = AutoencoderKL.load_config(path)
            with torch.device("meta"):
                component = AutoencoderKL.from_config(config)
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
        elif name == "scheduler":
            component = FlowMatchEulerDiscreteScheduler.from_config(FlowMatchEulerDiscreteScheduler.load_config(path))
        else:
            raise ValueError(f"Unknown FLUX component: {name}")
        self._components[name] = component
        if name == "scheduler":
            self._pipeline = self.pipeline_class(**self._components)
            self._pipeline.set_progress_bar_config(disable=True)

    def _prepare_latents(
        self,
        pipeline: Any,
        batch: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        generation = batch["generation_params"]
        latents, ids = pipeline.prepare_latents(
            batch_size=1,
            num_channels_latents=pipeline.vae.config.latent_channels,
            height=generation["height"],
            width=generation["width"],
            dtype=pipeline.transformer.dtype,
            device=self._device,
            generator=generator,
            latents=tensors.get("latent"),
        )
        return latents, ids, None

    @torch.inference_mode()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        # Fill reads pipeline.scheduler in prepare_latents. Keep it local to the request.
        pipeline = copy(self._pipeline)
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipeline.scheduler.config)
        pipeline.scheduler = scheduler
        height, width = generation["height"], generation["width"]
        transformer_dtype = pipeline.transformer.dtype

        prompt_embed = tensors.get("prompt_embed")
        pooled_embed = tensors.get("pooled_prompt_embed")
        prompt_embed, pooled_embed, text_ids = pipeline.encode_prompt(
            prompt=None if prompt_embed is not None else batch["prompts"],
            prompt_2=None if prompt_embed is not None else (batch["prompts_2"] or None),
            prompt_embeds=prompt_embed,
            pooled_prompt_embeds=pooled_embed,
            device=self._device,
            max_sequence_length=generation["max_sequence_length"],
        )
        prompt_embed = prompt_embed.to(transformer_dtype)
        pooled_embed = pooled_embed.to(transformer_dtype)

        # seed_is_set is what tells an explicit seed=0 from an unset seed.
        seed = generation["seed"] if generation["seed_is_set"] else 42
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # One image token covers a 2x2 patch in VAE space.
        unit = 2 * pipeline.vae_scale_factor
        steps = generation["num_inference_steps"]
        scheduler.set_timesteps(
            steps,
            # Left out, the schedule would end at the scheduler's sigma_min, not 1 / steps.
            sigmas=np.linspace(1.0, 1.0 / steps, steps),
            device=self._device,
            mu=calculate_shift(
                (height // unit) * (width // unit),
                scheduler.config.base_image_seq_len,
                scheduler.config.max_image_seq_len,
                scheduler.config.base_shift,
                scheduler.config.max_shift,
            ),
        )

        latents, latent_ids, extra = self._prepare_latents(pipeline, batch, tensors, generator)
        condition = pipeline.transformer.prepare_condition(prompt_embed, text_ids, latent_ids)
        guidance = torch.full([1], generation["guidance_scale"], device=self._device, dtype=transformer_dtype)
        conditions = pipeline.transformer.step_conditions(scheduler.timesteps, pooled_embed, guidance)
        progress = batch.get("progress_callback")
        total = len(scheduler.timesteps)
        with self._cache_request(generation, total) as cache_stack:
            for index, (timestep, step) in enumerate(zip(scheduler.timesteps, conditions, strict=True)):
                if progress and progress(index, total):
                    return [], []
                model_input = latents if extra is None else torch.cat((latents, extra), dim=-1)
                noise = pipeline.transformer(model_input, condition, step, cache_stack)
                latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]

        if progress and progress(total, total):
            return [], []
        if not self._is_driver:
            return [], []
        latents = _unpack_latents(latents, height, width, pipeline.vae_scale_factor)
        latents = latents / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
        image = pipeline.vae.decode(latents.to(transformer_dtype), return_dict=False)[0]
        # The image encoder scales float32 [0, 1] itself, unlike the video one.
        image = image.float().mul_(0.5).add_(0.5).clamp_(0, 1)
        return [image], []


class FluxFillInpaintPipeline(FluxT2IPipeline):
    pipeline_class = FluxFillPipeline
    in_channels = 384

    def _prepare_latents(
        self,
        pipeline: FluxFillPipeline,
        batch: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generation = batch["generation_params"]
        height, width = generation["height"], generation["width"]
        media = {name: value for name, _, value, _ in batch["media_sources"]}
        image = pipeline.image_processor.preprocess(_image(media["image"]), height=height, width=width)
        dtype = pipeline.transformer.dtype
        channels = pipeline.vae.config.latent_channels
        latents, ids = pipeline.prepare_latents(
            image,
            pipeline.scheduler.timesteps[:1],
            1,
            channels,
            height,
            width,
            dtype,
            self._device,
            generator,
            tensors.get("latent"),
        )
        if "masked_image_latent" in tensors:
            return latents, ids, tensors["masked_image_latent"].to(device=self._device, dtype=dtype)

        # The media decoder emits RGB even for grayscale masks.
        mask = pipeline.mask_processor.preprocess(_image(media["mask_image"]), height=height, width=width)
        masked = (image * (1 - mask)).to(device=self._device, dtype=dtype)
        packed_mask, packed_image = pipeline.prepare_mask_latents(
            mask, masked, 1, channels, 1, height, width, dtype, self._device, generator
        )
        return latents, ids, torch.cat((packed_image, packed_mask), dim=-1)


class FluxControlT2IPipeline(FluxT2IPipeline):
    pipeline_class = FluxControlPipeline
    in_channels = 128

    def _prepare_latents(
        self,
        pipeline: FluxControlPipeline,
        batch: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generation = batch["generation_params"]
        _, _, control_image, _ = batch["media_sources"][0]
        control = pipeline.prepare_image(
            image=_image(control_image),
            width=generation["width"],
            height=generation["height"],
            batch_size=1,
            num_images_per_prompt=1,
            device=self._device,
            dtype=pipeline.vae.dtype,
        )
        # Sample the control image before the initial noise to reproduce seeded runs.
        vae = pipeline.vae
        encoded = vae.encode(control).latent_dist.sample(generator=generator)
        encoded = (encoded - vae.config.shift_factor) * vae.config.scaling_factor
        packed = _pack_latents(encoded)
        latents, ids, _ = super()._prepare_latents(pipeline, batch, tensors, generator)
        return latents, ids, packed
