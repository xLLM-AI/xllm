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

"""FLUX.2 text to image, with the transformer sharded over the tensor-parallel group."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Pipeline
from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu, retrieve_timesteps
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3Model

from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.models.transformers.flux2 import load_transformer
from xllm_omni.python.dit.parallel import StateDictShard, TensorParallel, load_component_weights


class Flux2T2IPipeline:
    """Run FLUX.2-dev with precomputed Mistral prompt embeddings."""

    is_klein = False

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
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather)
        self._components: dict[str, Any] = {}

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        # The text encoder answers on its own service and hands over prompt_embed.
        return (
            ComponentLoad("transformer"),
            ComponentLoad("vae"),
            ComponentLoad("scheduler", load_weights=False),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "transformer":
            component = load_transformer(path, shards, self._device, self._tp, is_klein=self.is_klein)
        elif name == "vae":
            config = AutoencoderKLFlux2.load_config(path)
            with torch.device("meta"):
                component = AutoencoderKLFlux2.from_config(config)
            # The C++ loader exposes scalar tensors as [1]. Decoding needs the
            # running statistics but never updates the training batch counter.
            component.bn.num_batches_tracked = None
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
        elif name == "scheduler":
            component = FlowMatchEulerDiscreteScheduler.from_config(FlowMatchEulerDiscreteScheduler.load_config(path))
        else:
            raise ValueError(f"Unknown FLUX.2 component: {name}")
        self._components[name] = component
        if name == "scheduler":
            self._pipeline = self._build_pipeline()

    def _build_pipeline(self) -> Flux2Pipeline | Flux2KleinPipeline:
        return Flux2Pipeline(text_encoder=None, tokenizer=None, **self._components)

    def _fresh_scheduler(self, num_inference_steps: int, image_seq_len: int) -> FlowMatchEulerDiscreteScheduler:
        """A scheduler for this request, shifted by the packed latent length."""
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(self._components["scheduler"].config)
        sigmas = (
            None
            if scheduler.config.get("use_flow_sigmas")
            else np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        )
        retrieve_timesteps(
            scheduler,
            num_inference_steps,
            self._device,
            sigmas=sigmas,
            mu=compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps),
        )
        scheduler.set_begin_index(0)
        return scheduler

    def _decode(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        vae = self._components["vae"]
        # No reference tokens are appended for text-to-image. The tokens
        # already follow raster order, with four spatial samples per channel.
        grid = latents.transpose(1, 2).reshape(1, -1, height // 16, width // 16)
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        samples = torch.nn.functional.pixel_shuffle(grid * std + mean, 2)
        image = vae.decode(samples, return_dict=False)[0]
        return image.float().mul_(0.5).add_(0.5).clamp_(0, 1)

    @torch.inference_mode()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        pipeline = self._pipeline
        height, width = generation["height"], generation["width"]
        transformer_dtype = pipeline.transformer.dtype

        embed = tensors.get("prompt_embed")
        if embed is not None:
            # The Mistral service returns one hidden state per selected layer.
            embed = embed.to(self._device).permute(0, 2, 1, 3).flatten(2)
        prompt_embed, text_ids = pipeline.encode_prompt(
            prompt=batch["prompts"] if embed is None else None,
            prompt_embeds=embed,
            device=self._device,
            max_sequence_length=generation["max_sequence_length"] if self.is_klein else 512,
        )
        prompt_embed = prompt_embed.to(transformer_dtype)

        seed = generation["seed"] if generation["seed_is_set"] else 42
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latents, latent_ids = pipeline.prepare_latents(
            batch_size=1,
            num_latents_channels=pipeline.transformer.config.in_channels // 4,
            height=height,
            width=width,
            dtype=transformer_dtype,
            device=self._device,
            generator=generator,
            latents=tensors.get("latent"),
        )
        scheduler = self._fresh_scheduler(generation["num_inference_steps"], latents.shape[1])
        guidance = torch.full([1], generation["guidance_scale"], device=self._device, dtype=transformer_dtype)
        condition = pipeline.transformer.prepare_condition(prompt_embed, text_ids, latent_ids)
        steps = pipeline.transformer.step_conditions(scheduler.timesteps, guidance)
        progress = batch.get("progress_callback")
        total = len(scheduler.timesteps)
        for index, (timestep, step) in enumerate(zip(scheduler.timesteps, steps, strict=True)):
            if progress and progress(index, total):
                return [], []
            noise = pipeline.transformer(latents, condition, step)
            latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]

        if progress and progress(total, total):
            return [], []
        if not self._is_driver:
            return [], []
        return [self._decode(latents, height, width)], []


class Flux2KleinT2IPipeline(Flux2T2IPipeline):
    """Distilled Klein uses Qwen3 hidden states from layers 9, 18 and 27."""

    is_klein = True

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        return (
            ComponentLoad("text_encoder"),
            ComponentLoad("tokenizer", load_weights=False),
            *super().checkpoint_components(),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "text_encoder":
            index = json.loads((Path(path).parent / "model_index.json").read_text())
            if index.get("is_distilled") is not True:
                raise ValueError("Only distilled FLUX.2 Klein checkpoints are supported")
            config = Qwen3Config.from_pretrained(path, local_files_only=True)
            # Layer 27 is an intermediate state. Skip the remaining decoder
            # layers, final normalization and vocabulary projection.
            config.num_hidden_layers = 27
            with torch.device("meta"):
                encoder = Qwen3Model(config)
            encoder.norm = torch.nn.Identity()
            encoder.rotary_emb = type(encoder.rotary_emb)(config).to(self._device)
            holder = torch.nn.Module()
            holder.model = encoder
            load_component_weights(holder, shards, self._device, lambda _: torch.bfloat16)
            self._components[name] = encoder
        elif name == "tokenizer":
            self._components[name] = Qwen2TokenizerFast.from_pretrained(path, local_files_only=True)
        else:
            super().load_component(name, path, shards)

    def _build_pipeline(self) -> Flux2KleinPipeline:
        width = self._components["text_encoder"].config.hidden_size
        if 3 * width != self._components["transformer"].config.joint_attention_dim:
            raise ValueError("FLUX.2 Klein text encoder and transformer widths do not match")
        return Flux2KleinPipeline(is_distilled=True, **self._components)
