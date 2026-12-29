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

import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
    UMT5Config,
    UMT5EncoderModel,
)

from scripts.logger import logger
from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.models.transformers.wan_i2v import (
    WanI2VTransformer,
    WanRainFusionConfig,
    agree_wan_load,
    load_transformer,
)
from xllm_omni.python.dit.models.vaes.wan_vae import WanVAEParallel, load_vae
from xllm_omni.python.dit.parallel import (
    AsyncExchange,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    load_component_weights,
    w8a8_tensor_names,
)

if TYPE_CHECKING:
    from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime


_RGB_CHUNK_FRAMES = 16


def _to_rgb8(video: torch.Tensor) -> torch.Tensor:
    """Convert decoded BCFHW samples to contiguous BFCHW bytes for the native encoder."""
    batch, channels, frames, height, width = video.shape
    rgb = video.new_empty((batch, frames, channels, height, width), dtype=torch.uint8)
    # A full FP32 copy of a 241-frame 720p video would take another 2.48 GiB.
    for start in range(0, frames, _RGB_CHUNK_FRAMES):
        end = min(start + _RGB_CHUNK_FRAMES, frames)
        chunk = video[:, :, start:end].float().mul_(0.5).add_(0.5).clamp_(0, 1).mul_(255).to(torch.uint8)
        rgb[:, start:end].copy_(chunk.transpose(1, 2))
        del chunk
    return rgb


class _DenoisingStage(NamedTuple):
    transformer: WanI2VTransformer
    steps: slice
    guidance_scale: float


class WanI2VPipeline:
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
        sp_exchange_async: AsyncExchange | None = None,
        tp_comm_name: Callable[[], str] | None = None,
        dual_transformer: bool = False,
        laser_attention_enabled: bool = False,
        rainfusion: Mapping[str, Any] | None = None,
        w8a8_enabled: bool = False,
        vae_decode_dtype: str = "fp32",
        component_quantization: Mapping[str, tuple[str, Mapping[str, str]]] | None = None,
    ) -> None:
        self._device = torch.device(device)
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather)
        self._sp = SequenceParallel(sp_rank, sp_size, sp_gather, sp_exchange, sp_exchange_async)
        self._reuse_condition_kv = not dual_transformer and os.getenv("XLLM_WAN21_REUSE_CONDITION_KV", "1") == "1"
        self._reuse_cache_dit_kv = (
            self._reuse_condition_kv and os.getenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV") == "1"
        )
        # Compare native options before parsing can reject a single rank or
        # change the component list, projection types or attention exchanges.
        settings = (
            dual_transformer,
            laser_attention_enabled,
            rainfusion,
            w8a8_enabled,
            component_quantization,
            vae_decode_dtype,
            vae_size,
            sp_exchange_async is not None,
            self._reuse_condition_kv,
            self._reuse_cache_dit_kv,
        )
        requested = agree_wan_load(
            self._device,
            self._tp,
            self._sp,
            lambda: (settings, tp_comm_name is not None and os.getenv("XLLM_WAN21_FFN_MMAR") == "1"),
        )
        quant_method, descriptions = (component_quantization or {}).get("transformer", ("", {}))
        self._serialized_w8a8_tensors = w8a8_tensor_names(quant_method, descriptions, "Wan2.1 I2V")
        if w8a8_enabled and self._serialized_w8a8_tensors:
            raise ValueError("Disable dit_online_quantization when loading a serialized Wan2.1 I2V W8A8 checkpoint")
        self._w8a8_enabled = w8a8_enabled
        decode_dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
        if vae_decode_dtype not in decode_dtypes:
            raise ValueError(f"Invalid vae_decode_dtype: {vae_decode_dtype!r}. Expected fp32 or bf16.")
        self._vae_decode_dtype = decode_dtypes[vae_decode_dtype]
        self._is_driver = is_driver
        self._tp_comm_name = tp_comm_name if requested else None
        # Only the contiguous VAE group containing the driver produces a video.
        self._participates_in_decode = sp_rank * tp_size + tp_rank < vae_size
        self._vae_parallel = WanVAEParallel(vae_rank, vae_size, vae_gather) if vae_size > 1 else None
        self._dual_transformer = dual_transformer
        self._laser_attention_enabled = laser_attention_enabled
        self._rainfusion = WanRainFusionConfig.from_options(**rainfusion) if rainfusion is not None else None
        self._components: dict[str, Any] = {}
        self._cache_reduce_mean: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._cache_runtimes: dict[str, CacheDiTRuntime] = {}
        self._cache_stacks: dict[str, torch.nn.Module] = {}

    def set_cache_reduce_mean(self, callback: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self._cache_reduce_mean = callback

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        variant_components = (
            (ComponentLoad("transformer_2"),)
            if self._dual_transformer
            else (ComponentLoad("image_encoder"), ComponentLoad("image_processor", load_weights=False))
        )
        return (
            ComponentLoad("transformer"),
            ComponentLoad("text_encoder"),
            ComponentLoad("tokenizer", load_weights=False),
            *variant_components,
            ComponentLoad("vae"),
            ComponentLoad("scheduler", load_weights=False),
        )

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name in ("transformer", "transformer_2"):
            component = load_transformer(
                path,
                shards,
                self._device,
                self._tp,
                self._sp,
                use_clip=not self._dual_transformer,
                tp_comm_name=self._tp_comm_name,
                laser_attention_enabled=self._laser_attention_enabled,
                rainfusion=self._rainfusion,
                w8a8_enabled=self._w8a8_enabled,
                serialized_w8a8_tensors=self._serialized_w8a8_tensors,
            )
        elif name == "text_encoder":
            config = UMT5Config.from_pretrained(path, local_files_only=True)
            config._attn_implementation = "eager"
            with torch.device("meta"):
                component = UMT5EncoderModel(config)
            component.tie_weights()
            load_component_weights(component, shards, self._device, lambda _: torch.bfloat16)
        elif name == "tokenizer":
            # Match the SentencePiece tokenizer used to train Wan's UMT5 encoder.
            component = AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)
        elif name == "image_encoder":
            config = CLIPVisionConfig.from_pretrained(path, local_files_only=True)
            config._attn_implementation = "eager"
            with torch.device("meta"):
                component = CLIPVisionModelWithProjection(config)
            load_component_weights(component, shards, self._device, lambda _: torch.float32)
            embeddings = component.vision_model.embeddings
            embeddings.position_ids = torch.arange(embeddings.num_positions, device=self._device).expand(1, -1)
        elif name == "image_processor":
            component = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
        elif name == "vae":
            component = load_vae(path, shards, self._device, self._vae_parallel, decode_dtype=self._vae_decode_dtype)
        elif name == "scheduler":
            config = UniPCMultistepScheduler.load_config(path)
            if config.get("_class_name") != "UniPCMultistepScheduler" or not config.get("use_flow_sigmas"):
                raise ValueError("Wan I2V requires a UniPC flow-matching scheduler")
            component = UniPCMultistepScheduler.from_config(config)
        else:
            raise ValueError(f"Unknown Wan I2V component: {name}")
        self._components[name] = component
        if name == "scheduler":
            self._pipeline = WanImageToVideoPipeline(**self._components)
            self._pipeline.set_progress_bar_config(disable=True)

    def _denoising_stages(
        self, scheduler: UniPCMultistepScheduler, generation: Mapping[str, Any]
    ) -> tuple[_DenoisingStage, ...]:
        scale = generation["guidance_scale"]
        steps = len(scheduler.timesteps)
        if not self._dual_transformer:
            return (_DenoisingStage(self._pipeline.transformer, slice(0, steps), scale),)

        # UniPC timesteps descend after the flow shift. Split once, keeping the
        # boundary in the high-noise stage and the solver history across both.
        boundary = generation["boundary_ratio"] * scheduler.config.num_train_timesteps
        split = int((scheduler.timesteps >= boundary).sum())
        low_scale = generation["guidance_scale_2"]
        return (
            _DenoisingStage(self._pipeline.transformer, slice(0, split), scale),
            _DenoisingStage(self._pipeline.transformer_2, slice(split, steps), scale if low_scale < 0 else low_scale),
        )

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        tensors = {name: tensor for name, tensor, _ in batch["tensor_sources"]}
        # The worker batches decoded RGB8 media as BCHW. CLIP's processor expects
        # byte pixels, while the VAE processor expects floating point [0, 1].
        image = batch["media_sources"][0][2].cpu()
        pipeline = self._pipeline
        do_cfg = generation["guidance_scale"] > 1
        image_embed = None
        if not self._dual_transformer:
            image_embed = pipeline.encode_image(image, device=self._device).to(pipeline.transformer.dtype)
        prompt_embed = tensors.get("prompt_embed")
        negative_embed = tensors.get("negative_prompt_embed")
        prompt_embed, negative_embed = pipeline.encode_prompt(
            prompt=None if prompt_embed is not None else batch["prompts"],
            negative_prompt=None if negative_embed is not None else batch["negative_prompts"] or None,
            do_classifier_free_guidance=do_cfg,
            prompt_embeds=prompt_embed,
            negative_prompt_embeds=negative_embed,
            max_sequence_length=512,
            device=self._device,
            dtype=pipeline.transformer.dtype,
        )
        prompt_embed = prompt_embed.to(pipeline.transformer.dtype)
        if negative_embed is not None:
            negative_embed = negative_embed.to(pipeline.transformer.dtype)
        # Keep the checkpoint solver settings while applying xLLM's request shift.
        scheduler = UniPCMultistepScheduler.from_config(
            self._components["scheduler"].config, flow_shift=generation["flow_shift"]
        )
        scheduler.set_timesteps(generation["num_inference_steps"], device=self._device)
        stages = self._denoising_stages(scheduler, generation)
        frames = generation["num_frames"] // pipeline.vae_scale_factor_temporal
        frames = frames * pipeline.vae_scale_factor_temporal + 1
        height, width = generation["height"], generation["width"]
        pixels = pipeline.video_processor.preprocess(image.float() / 255, height=height, width=width).to(self._device)
        generator = torch.Generator(device="cpu").manual_seed(generation["seed"])
        latents, condition = pipeline.prepare_latents(
            image=pixels,
            batch_size=1,
            num_channels_latents=pipeline.vae.config.z_dim,
            height=height,
            width=width,
            num_frames=frames,
            dtype=torch.float32,
            device=self._device,
            generator=generator,
            latents=tensors.get("latent"),
        )
        rotary_emb = pipeline.transformer.prepare_rotary(latents)
        transformer_dtype = pipeline.transformer.dtype
        condition = condition.to(transformer_dtype)
        for stage in stages:
            timesteps = scheduler.timesteps[stage.steps]
            if len(timesteps) == 0:
                continue
            runtimes: list[CacheDiTRuntime] = []
            reuse = self._reuse_cache_dit_kv if generation["enable_cache_dit"] else self._reuse_condition_kv
            stage_conditions = {} if reuse else None
            try:
                self._begin_cache_request(generation, stage, do_cfg, runtimes)
                for step_idx, timestep in enumerate(timesteps, start=stage.steps.start):
                    model_input = torch.cat((latents.to(transformer_dtype), condition), dim=1)
                    noise = stage.transformer(
                        hidden_states=model_input,
                        timestep=timestep.expand(1),
                        step_idx=step_idx,
                        encoder_hidden_states=prompt_embed,
                        encoder_hidden_states_image=image_embed,
                        return_dict=False,
                        rotary_emb=rotary_emb,
                        negative_encoder_hidden_states=negative_embed if do_cfg else None,
                        guidance_scale=stage.guidance_scale,
                        stage_conditions=stage_conditions,
                    )[0]
                    latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]
                for runtime in runtimes:
                    runtime.end_request()
            except BaseException:
                stage.transformer.cache_stacks = {}
                for runtime in runtimes:
                    try:
                        runtime.disable()
                    except Exception:
                        # Continue unwinding the other CFG branch without masking the request failure.
                        logger.exception("Cache-DiT cleanup failed")
                raise
            finally:
                # A retained traceback can keep the transformer's arguments alive.
                if stage_conditions is not None:
                    stage_conditions.clear()

        if not self._participates_in_decode:
            return [], []
        mean = latents.new_tensor(pipeline.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = latents.new_tensor(pipeline.vae.config.latents_std).view(1, -1, 1, 1, 1)
        video = pipeline.vae.decode(latents * std + mean, return_dict=False)[0]
        if not self._is_driver:
            return [], []
        return [_to_rgb8(video)], []

    def _begin_cache_request(
        self,
        generation: Mapping[str, Any],
        stage: _DenoisingStage,
        do_cfg: bool,
        runtimes: list["CacheDiTRuntime"],
    ) -> None:
        transformer = stage.transformer
        transformer.cache_stacks = {}
        if not generation["enable_cache_dit"]:
            # Leave only unattempted branches for the request's exception handler.
            runtimes.extend(reversed(self._cache_runtimes.values()))
            while runtimes:
                runtimes.pop().disable()
            self._cache_runtimes.clear()
            self._cache_stacks.clear()
            return

        from xllm_omni.python.dit.cache_dit.adapters.wan_i2v import WanI2VCacheStack
        from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

        if self._cache_reduce_mean is None:
            raise RuntimeError("Cache-DiT requires the xLLM TPxSP statistics callback")
        parameters = generation["cache_dit_params"]
        if mask := parameters.get("static_step_mask"):
            # An expert cannot reuse residuals computed with different weights.
            parameters = {**parameters, "static_step_mask": "1" + mask[stage.steps][1:]}
        steps = stage.steps.stop - stage.steps.start
        # Each expert and CFG branch owns its residuals and TaylorSeer history.
        for branch in ("positive", "negative") if do_cfg else ("positive",):
            key = branch if transformer is self._pipeline.transformer else f"transformer_2.{branch}"
            if key not in self._cache_runtimes:
                self._cache_stacks[key] = WanI2VCacheStack(transformer.blocks)
                self._cache_runtimes[key] = CacheDiTRuntime(
                    self._cache_reduce_mean,
                    self._sp.rank * self._tp.size + self._tp.rank,
                    self._tp.size * self._sp.size,
                    forward_pattern="Pattern_2",
                    branch=key,
                )
            runtime = self._cache_runtimes[key]
            # A partial begin may already own hooks when it raises.
            runtimes.append(runtime)
            runtime.begin_request(self._cache_stacks[key], parameters, steps)
            transformer.cache_stacks[branch] = self._cache_stacks[key]
