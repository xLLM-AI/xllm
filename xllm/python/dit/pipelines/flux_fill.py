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

from collections.abc import Mapping
from typing import Any

import torch
from diffusers import FluxFillPipeline

from xllm.python.dit.pipelines.flux_common import FluxFamilyPipeline, as_float_image


class FluxFillInpaintPipeline(FluxFamilyPipeline):
    pipeline_class = FluxFillPipeline

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        media = {name: tensor for name, _, tensor, _ in batch["media_sources"]}
        pipeline = self._pipeline
        height, width = generation["height"], generation["width"]
        transformer_dtype = pipeline.transformer.dtype

        prompt_embed, pooled_embed, text_ids = self._encode_prompt(batch, tensors)

        image = pipeline.image_processor.preprocess(as_float_image(media["image"]), height=height, width=width)
        mask = pipeline.mask_processor.preprocess(as_float_image(media["mask_image"]), height=height, width=width)

        generator = self._generator(generation)
        # prepare_latents and get_timesteps read the scheduler, so install the
        # request's one before calling them.
        scheduler = self._fresh_scheduler(generation["num_inference_steps"], height, width)
        pipeline.scheduler = scheduler
        timesteps, _ = pipeline.get_timesteps(generation["num_inference_steps"], generation["strength"], self._device)
        latent_channels = pipeline.vae.config.latent_channels
        latents, latent_ids = pipeline.prepare_latents(
            image,
            timesteps[:1],
            1,
            latent_channels,
            height,
            width,
            transformer_dtype,
            self._device,
            generator,
            tensors.get("latent"),
        )

        conditioning = tensors.get("masked_image_latent")
        if conditioning is None:
            masked_image = (image * (1 - mask)).to(device=self._device, dtype=transformer_dtype)
            packed_mask, masked_image_latents = pipeline.prepare_mask_latents(
                mask,
                masked_image,
                1,
                latent_channels,
                1,
                image.shape[-2],
                image.shape[-1],
                transformer_dtype,
                self._device,
                generator,
            )
            conditioning = torch.cat((masked_image_latents, packed_mask), dim=-1)
        conditioning = conditioning.to(device=self._device, dtype=transformer_dtype)

        guidance = self._guidance(generation)

        runtime = self._begin_cache_request(generation, len(timesteps))
        for timestep in timesteps:
            noise = pipeline.transformer(
                hidden_states=torch.cat((latents, conditioning), dim=2),
                timestep=timestep.expand(1).to(latents.dtype) / 1000,
                guidance=guidance,
                pooled_projections=pooled_embed,
                encoder_hidden_states=prompt_embed,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
            latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]
        if runtime is not None:
            runtime.end_request()

        return self._output(latents, height, width)
