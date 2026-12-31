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

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
from diffusers import QwenImageEditPipeline as DiffusersEdit
from diffusers import QwenImageEditPlusPipeline as DiffusersEditPlus
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    CONDITION_IMAGE_SIZE,
    VAE_IMAGE_SIZE,
    calculate_dimensions,
    calculate_shift,
)
from PIL import Image
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLModel, Qwen2VLProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLRotaryEmbedding,
    Qwen2_5_VLVisionRotaryEmbedding,
)

from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.models.transformers.qwen_image import QwenImageTransformer, load_transformer
from xllm_omni.python.dit.parallel import SequenceParallel, StateDictShard, TensorParallel, load_component_weights


def _load_text_encoder(path: str, shards: Sequence[StateDictShard], device: torch.device) -> Qwen2_5_VLModel:
    config = Qwen2_5_VLConfig.from_pretrained(path, local_files_only=True)
    config.text_config.use_cache = False
    with torch.device("meta"):
        encoder = Qwen2_5_VLModel(config)
    # Both checkpoints predate the Transformers language_model namespace.
    # Only hidden states are consumed, so the generation head stays unloaded.
    weights = torch.nn.ModuleDict({"model": encoder.language_model, "visual": encoder.visual})
    load_component_weights(weights, shards, device, lambda _: torch.bfloat16)
    encoder.language_model.rotary_emb = Qwen2_5_VLRotaryEmbedding(config.text_config).to(device)
    encoder.visual.rotary_pos_emb = Qwen2_5_VLVisionRotaryEmbedding(config.vision_config).to(device)
    return encoder.eval()


class QwenImageEditPipeline:
    _pipeline_type = DiffusersEdit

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
        vae_image_size: int = VAE_IMAGE_SIZE,
        vae_tiling: bool = False,
    ) -> None:
        self._device = torch.device(device)
        self._is_driver = is_driver
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather)
        self._sp = SequenceParallel(sp_rank, sp_size, sp_gather, sp_exchange)
        self._vae_area = vae_image_size if vae_image_size > 0 else VAE_IMAGE_SIZE
        self._vae_tiling = vae_tiling
        self._components: dict[str, Any] = {}

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        return (
            ComponentLoad("transformer"),
            ComponentLoad("text_encoder"),
            ComponentLoad("processor", load_weights=False),
            ComponentLoad("vae"),
            ComponentLoad("scheduler", load_weights=False),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "transformer":
            component = load_transformer(path, shards, self._device, self._tp, self._sp)
        elif name == "text_encoder":
            component = _load_text_encoder(path, shards, self._device)
        elif name == "processor":
            component = Qwen2VLProcessor.from_pretrained(path, local_files_only=True)
            self._components["tokenizer"] = component.tokenizer
        elif name == "vae":
            config = AutoencoderKLQwenImage.load_config(path)
            with torch.device("meta"):
                component = AutoencoderKLQwenImage.from_config(config)
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
            if self._vae_tiling:
                component.enable_tiling()
        elif name == "scheduler":
            config = FlowMatchEulerDiscreteScheduler.load_config(path)
            component = FlowMatchEulerDiscreteScheduler.from_config(config)
        else:
            raise ValueError(f"Unknown Qwen Image Edit component: {name}")
        self._components[name] = component
        if name == "scheduler":
            self._pipeline = self._pipeline_type(**self._components)

    def _prepare_images(
        self, media: Sequence[tuple[str, str, torch.Tensor, Mapping[str, Any]]]
    ) -> tuple[Image.Image | list[Image.Image], torch.Tensor | list[torch.Tensor], list[tuple[int, int, int]]]:
        pipe = self._pipeline
        plus = isinstance(pipe, DiffusersEditPlus)
        condition_images = []
        vae_images = []
        shapes = []
        patch_size = 2 * pipe.vae_scale_factor
        for _, _, pixels, _ in media:
            image = Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())
            ratio = image.width / image.height
            width, height = calculate_dimensions(self._vae_area, ratio)
            # Edit shares the resized image between the VLM and VAE. Plus
            # encodes each reference twice at different resolutions.
            if plus:
                cond_width, cond_height = calculate_dimensions(CONDITION_IMAGE_SIZE, ratio)
                condition_images.append(pipe.image_processor.resize(image, cond_height, cond_width))
            else:
                image = pipe.image_processor.resize(image, height, width)
                condition_images.append(image)
            vae_images.append(pipe.image_processor.preprocess(image, height, width).unsqueeze(2))
            shapes.append((1, height // patch_size, width // patch_size))
        if plus:
            return condition_images, vae_images, shapes
        return condition_images[0], vae_images[0], shapes

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        pipe = self._pipeline
        transformer: QwenImageTransformer = pipe.transformer
        tensors = {name: tensor.to(transformer.dtype) for name, tensor, _ in batch["tensor_sources"]}
        height, width = generation["height"], generation["width"]
        count = generation["num_images_per_prompt"]
        prompt_images, vae_images, shapes = self._prepare_images(batch["media_sources"])
        patch_size = 2 * pipe.vae_scale_factor
        shapes.insert(0, (1, height // patch_size, width // patch_size))

        def encode(prompts: list[str], embedding: torch.Tensor | None) -> torch.Tensor:
            return pipe.encode_prompt(
                prompt=None if embedding is not None else prompts,
                prompt_embeds=embedding,
                image=prompt_images,
                device=self._device,
                num_images_per_prompt=count,
            )[0]

        positive = transformer.prepare_condition(encode(batch["prompts"], tensors.get("prompt_embed")), shapes)
        scale = generation["true_cfg_scale"]
        negative = None
        if scale > 1 and (batch["negative_prompts"] or "negative_prompt_embed" in tensors):
            negative = transformer.prepare_condition(
                encode(batch["negative_prompts"], tensors.get("negative_prompt_embed")), shapes
            )

        seed = generation["seed"]
        latents, references = pipe.prepare_latents(
            vae_images,
            batch_size=count,
            num_channels_latents=pipe.vae.config.z_dim,
            height=height,
            width=width,
            dtype=transformer.dtype,
            device=self._device,
            generator=torch.Generator(device="cpu").manual_seed(seed if seed >= 0 else 42),
            latents=tensors.get("latent"),
        )
        scheduler = pipe.scheduler
        config = scheduler.config
        mu = calculate_shift(
            latents.size(1), config.base_image_seq_len, config.max_image_seq_len, config.base_shift, config.max_shift
        )
        steps = generation["num_inference_steps"]
        if steps == 1 and config.shift_terminal:
            # Stretching a single sigma of 1 to the terminal value divides by zero.
            scheduler = FlowMatchEulerDiscreteScheduler.from_config(config, shift_terminal=None)
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), device=self._device, mu=mu)
        scheduler.set_begin_index(0)
        progress = batch.get("progress_callback")
        total = len(scheduler.timesteps)
        for index, step in enumerate(scheduler.timesteps):
            if progress and progress(index, total):
                return [], []
            states = torch.cat((latents, references), dim=1)
            timestep = step.expand(count).to(latents.dtype) / 1000
            noise = transformer(states, timestep, positive)[:, : latents.size(1)]
            if negative is not None:
                uncond = transformer(states, timestep, negative)[:, : latents.size(1)]
                guided = uncond + scale * (noise - uncond)
                noise = guided * (noise.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True))
            latents = scheduler.step(noise, step, latents, return_dict=False)[0]

        if progress and progress(total, total):
            return [], []
        if not self._is_driver:
            return [], []
        latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
        mean = latents.new_tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        inv_std = 1.0 / latents.new_tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1)
        image = pipe.vae.decode(latents / inv_std + mean, return_dict=False)[0][:, :, 0]
        return [pipe.image_processor.postprocess(image, output_type="pt")], []


class QwenImageEditPlusPipeline(QwenImageEditPipeline):
    _pipeline_type = DiffusersEditPlus
