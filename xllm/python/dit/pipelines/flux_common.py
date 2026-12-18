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

"""Weight loading and schedule shared by the FLUX.1 pipelines."""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

from xllm.python.dit import ComponentLoad
from xllm.python.dit.parallel import StateDictShard, load_component_weights

if TYPE_CHECKING:
    from xllm.python.dit.cache_dit.runtime import CacheDiTRuntime


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """Packs a BCHW latent into one token per 2x2 patch, the layout the transformer reads."""
    batch_size, channels, height, width = latents.shape
    latents = latents.view(batch_size, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)


def unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
    """Folds the four channels of each packed token back into a 2x2 latent patch."""
    patch = vae_scale_factor * 2
    height, width = 2 * (height // patch), 2 * (width // patch)
    batch_size, channels = latents.shape[0], latents.shape[2] // 4
    latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
    return latents.permute(0, 3, 1, 4, 2, 5).reshape(batch_size, channels, height, width)


def as_float_image(media: torch.Tensor) -> torch.Tensor:
    """The worker hands over decoded RGB8 as BCHW; the processors want [0, 1]."""
    return media.to(dtype=torch.float32).div_(255) if media.dtype == torch.uint8 else media


class FluxFamilyPipeline:
    """Loads the FLUX.1 components; subclasses add the task's denoising loop."""

    # The diffusers pipeline that holds the loaded components.
    pipeline_class: ClassVar[type]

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
        self._cache_runtime: CacheDiTRuntime | None = None

    def set_cache_reduce_mean(self, callback: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self._cache_reduce_mean = callback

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
            self._pipeline = self.pipeline_class(**self._components)
            self._pipeline.set_progress_bar_config(disable=True)

    def _fresh_scheduler(self, num_inference_steps: int, height: int, width: int) -> FlowMatchEulerDiscreteScheduler:
        """A scheduler for this request, shifted by the packed latent length."""
        config = self._components["scheduler"].config
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
        patch = self._pipeline.vae_scale_factor * 2
        scheduler.set_timesteps(
            num_inference_steps,
            # Left out, the schedule would end at the scheduler's sigma_min, not 1 / steps.
            sigmas=torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).tolist(),
            device=self._device,
            mu=calculate_shift(
                (height // patch) * (width // patch),
                config.base_image_seq_len,
                config.max_image_seq_len,
                config.base_shift,
                config.max_shift,
            ),
        )
        return scheduler

    def _encode_prompt(
        self, batch: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The prompt embeddings, taken from the request when it carries them."""
        pipeline = self._pipeline
        prompt_embed = tensors.get("prompt_embed")
        pooled_embed = tensors.get("pooled_prompt_embed")
        prompt_embed, pooled_embed, text_ids = pipeline.encode_prompt(
            prompt=None if prompt_embed is not None else batch["prompts"],
            prompt_2=None if prompt_embed is not None else (batch["prompts_2"] or None),
            prompt_embeds=prompt_embed,
            pooled_prompt_embeds=pooled_embed,
            device=self._device,
            max_sequence_length=batch["generation_params"]["max_sequence_length"],
        )
        dtype = pipeline.transformer.dtype
        return prompt_embed.to(dtype), pooled_embed.to(dtype), text_ids

    def _generator(self, generation: Mapping[str, Any]) -> torch.Generator:
        """The noise generator, falling back to 42 when the request carries no seed."""
        seed = generation["seed"] if generation["seed_is_set"] else 42
        return torch.Generator(device="cpu").manual_seed(seed)

    def _guidance(self, generation: Mapping[str, Any]) -> torch.Tensor | None:
        if not self._pipeline.transformer.config.guidance_embeds:
            return None
        return torch.full([1], generation["guidance_scale"], device=self._device, dtype=torch.float32)

    def _begin_cache_request(self, generation: Mapping[str, Any], steps: int) -> "CacheDiTRuntime | None":
        """Attach Cache-DiT to the transformer for this request, when it asks for it."""
        if not generation["enable_cache_dit"]:
            if self._cache_runtime is not None:
                self._cache_runtime.disable()
                self._cache_runtime = None
            return None

        from xllm.python.dit.cache_dit.runtime import CacheDiTRuntime

        if self._cache_runtime is None:
            # The layout cache-dit 1.5.1 registers for FluxTransformer2DModel in
            # caching/block_adapters/adapters.py: both streams cached as one
            # list, and a patch functor that routes the single stream through
            # the double stream's forward pattern.
            self._cache_runtime = CacheDiTRuntime(
                self._cache_reduce_mean,
                # validate_flux requires one rank, so nothing is reduced.
                rank=0,
                parallel_size=1,
                forward_pattern="Pattern_1",
                blocks_name="transformer_blocks",
                dummy_blocks_names=("single_transformer_blocks",),
                patch_functor="FluxPatchFunctor",
            )
        self._cache_runtime.begin_request(self._pipeline.transformer, generation["cache_dit_params"], steps)
        return self._cache_runtime

    def _output(self, latents: torch.Tensor, height: int, width: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Only the driver decodes and returns the image."""
        if not self._is_driver:
            return [], []
        return [self._decode(latents, height, width)], []

    def _decode(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        pipeline = self._pipeline
        latents = unpack_latents(latents, height, width, pipeline.vae_scale_factor)
        latents = latents / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
        image = pipeline.vae.decode(latents.to(pipeline.transformer.dtype), return_dict=False)[0]
        # The image encoder scales float32 [0, 1] itself, unlike the video one.
        return image.float().mul_(0.5).add_(0.5).clamp_(0, 1)
