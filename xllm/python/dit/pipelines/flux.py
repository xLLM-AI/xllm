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
from diffusers import FluxPipeline

from xllm.python.dit.pipelines.flux_common import FluxFamilyPipeline


class FluxT2IPipeline(FluxFamilyPipeline):
    pipeline_class = FluxPipeline

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        pipeline = self._pipeline
        height, width = generation["height"], generation["width"]
        transformer_dtype = pipeline.transformer.dtype

        prompt_embed, pooled_embed, text_ids = self._encode_prompt(batch, tensors)

        generator = self._generator(generation)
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
        scheduler = self._fresh_scheduler(generation["num_inference_steps"], height, width)

        guidance = self._guidance(generation)

        runtime = self._begin_cache_request(generation, len(scheduler.timesteps))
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
        if runtime is not None:
            runtime.end_request()

        return self._output(latents, height, width)
