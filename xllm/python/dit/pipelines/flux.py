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

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

from xllm.python.dit import ComponentLoad
from xllm.python.dit.parallel import StateDictShard, load_component_weights


def unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
    # The transformer sees one token per 2x2 latent patch, with the four pixels
    # of a patch folded into the channel axis.
    patch = vae_scale_factor * 2
    height, width = 2 * (height // patch), 2 * (width // patch)
    batch_size, channels = latents.shape[0], latents.shape[2] // 4
    latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
    return latents.permute(0, 3, 1, 4, 2, 5).reshape(batch_size, channels, height, width)


class FluxT2IPipeline:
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
            config = FluxTransformer2DModel.load_config(path)
            with torch.device("meta"):
                component = FluxTransformer2DModel.from_config(config)
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
        elif name == "text_encoder":
            config = CLIPTextConfig.from_pretrained(path, local_files_only=True)
            config._attn_implementation = "eager"
            with torch.device("meta"):
                component = CLIPTextModel(config)
            # The checkpoint keeps the nesting CLIPTextModel had before it was
            # flattened, so load through a holder that restores the prefix.
            holder = torch.nn.Module()
            holder.text_model = component
            load_component_weights(holder, shards, self._device, lambda _: torch.bfloat16)
        elif name == "text_encoder_2":
            config = T5Config.from_pretrained(path, local_files_only=True)
            config._attn_implementation = "eager"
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
            self._pipeline = FluxPipeline(**self._components)
            self._pipeline.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        pipeline = self._pipeline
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
        latents, latent_ids = pipeline.prepare_latents(
            batch_size=1,
            num_channels_latents=pipeline.transformer.config.in_channels // 4,
            height=height,
            width=width,
            dtype=transformer_dtype,
            device=self._device,
            generator=generator,
            latents=tensors.get("latent"),
        )

        # FLUX shifts the flow-matching schedule by the packed latent length, so
        # the solver settings depend on the requested resolution.
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(self._components["scheduler"].config)
        steps = generation["num_inference_steps"]
        scheduler.set_timesteps(
            steps,
            # Left out, the schedule would end at the scheduler's sigma_min, not 1 / steps.
            sigmas=torch.linspace(1.0, 1.0 / steps, steps).tolist(),
            device=self._device,
            mu=calculate_shift(
                latents.shape[1],
                scheduler.config.base_image_seq_len,
                scheduler.config.max_image_seq_len,
                scheduler.config.base_shift,
                scheduler.config.max_shift,
            ),
        )

        guidance = None
        if pipeline.transformer.config.guidance_embeds:
            guidance = torch.full([1], generation["guidance_scale"], device=self._device, dtype=torch.float32)

        for timestep in scheduler.timesteps:
            noise = pipeline.transformer(
                hidden_states=latents,
                timestep=timestep.expand(1).to(latents.dtype) / 1000,
                guidance=guidance,
                pooled_projections=pooled_embed,
                encoder_hidden_states=prompt_embed,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
            latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]

        if not self._is_driver:
            return [], []
        latents = unpack_latents(latents, height, width, pipeline.vae_scale_factor)
        latents = latents / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
        image = pipeline.vae.decode(latents.to(transformer_dtype), return_dict=False)[0]
        # The image encoder scales float32 [0, 1] itself, unlike the video one.
        image = image.float().mul_(0.5).add_(0.5).clamp_(0, 1)
        return [image], []
