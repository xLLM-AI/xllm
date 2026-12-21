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


"""MiniMax-H3-Image generation and reference editing with the native DiT worker."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    MiniMaxH3ImageEditPrepareLatentsStep,
    MiniMaxH3ImageEditPrepareLayoutStep,
    MiniMaxH3ImagePrepareCanvasStep,
    MiniMaxH3ImagePrepareLatentsStep,
    MiniMaxH3ImagePrepareLayoutStep,
)
from diffusers.modular_pipelines.minimax_h3_image.before_encoder import MiniMaxH3ImageEditResizeStep
from diffusers.modular_pipelines.minimax_h3_image.decoders import (
    MiniMaxH3ImageAfterDenoiseStep,
    MiniMaxH3ImageDecodeStep,
)
from diffusers.modular_pipelines.minimax_h3_image.encoders import MiniMaxH3ImageEditVaeEncoderStep
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import MiniMaxH3ImageModularPipeline
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.minimax_h3_conditioning import load_parallel_encoder
from xllm_omni.python.dit.models.transformers.minimax_h3 import (
    MiniMaxH3ImageDenoiser,
    PackedLayout,
    supports_h3_tp_collectives,
)
from xllm_omni.python.dit.models.vaes.minimax_h3_image import load_image_vae
from xllm_omni.python.dit.models.vaes.minimax_h3_vae import TileParallel
from xllm_omni.python.dit.parallel import AsyncExchange, SequenceParallel, StateDictShard, TensorParallel


class MiniMaxH3ImagePipeline:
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
        encoder_tp: tuple[int, int, Callable[[torch.Tensor], torch.Tensor]],
        laser_attention_enabled: bool = False,
        sp_exchange_async: AsyncExchange | None = None,
    ) -> None:
        self._device = torch.device(device)
        self._is_driver = is_driver
        self._tp = TensorParallel(tp_rank, tp_size, tp_reduce, tp_gather)
        self._sp = SequenceParallel(sp_rank, sp_size, sp_gather, sp_exchange, sp_exchange_async)
        self._tiles = TileParallel(vae_rank, vae_size, vae_gather, is_driver=is_driver)
        self._encoder_tp = TensorParallel(*encoder_tp, tp_gather)
        self._laser_attention_enabled = laser_attention_enabled
        self._tp_collectives: tuple[Callable[[], str], Callable[[torch.Tensor], torch.Tensor]] | None = None

    def set_tp_collectives(
        self, comm_name: Callable[[], str], gather_tokens: Callable[[torch.Tensor], torch.Tensor]
    ) -> None:
        if supports_h3_tp_collectives(self._device, self._tp.size):
            self._tp_collectives = comm_name, gather_tokens

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        return (
            ComponentLoad("scheduler", load_weights=False),
            ComponentLoad("tokenizer", load_weights=False),
            ComponentLoad("processor", load_weights=False),
            ComponentLoad("transformer"),
            ComponentLoad("text_encoder"),
            ComponentLoad("vae"),
        )

    @torch.no_grad()
    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "scheduler":
            self._pipe = MiniMaxH3ImageModularPipeline.from_pretrained(str(Path(path).parent), local_files_only=True)
            scheduler = MiniMaxH3Scheduler.from_pretrained(path, local_files_only=True)
            self._pipe.update_components(
                scheduler=scheduler, image_processor=VaeImageProcessor(do_normalize=False, do_resize=False)
            )
            # The released Euler sampler rounds the sigmas through FP32 timesteps.
            times = torch.tensor([1.0 - s for s in self._pipe.config.sample_sigmas[:-1]], dtype=torch.float32)
            sigmas = torch.cat((1.0 - times, torch.zeros(1)))
            scheduler.set_timesteps(sigmas=sigmas, device=self._device)
            self._deltas = (sigmas[:-1] - sigmas[1:]).to(self._device)
        elif name == "tokenizer":
            self._tokenizer = Qwen2TokenizerFast.from_pretrained(path, local_files_only=True)
        elif name == "processor":
            self._processor = Qwen3VLProcessor.from_pretrained(path, local_files_only=True)
        elif name == "transformer":
            self._denoiser = MiniMaxH3ImageDenoiser(
                path,
                shards,
                self._device,
                self._tp,
                self._sp,
                laser_attention_enabled=self._laser_attention_enabled,
                tp_collectives=self._tp_collectives,
            )
            self._denoiser.prepare_timesteps(self._pipe.scheduler.timesteps, self._pipe.reference_noise_aug)
        elif name == "text_encoder":
            self._encoder = load_parallel_encoder(path, shards, self._device, self._encoder_tp)
        elif name == "vae":
            self._pipe.update_components(vae=load_image_vae(path, shards, self._device, self._tiles))
        else:
            raise ValueError(f"Unknown MiniMax-H3-Image component: {name}")

    def _encode_prompt(self, prompt: str, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        pipe = self._pipe
        tokenizer = self._tokenizer
        processor = self._processor
        ids, tags = [], []
        vision_inputs = {}
        if images:
            vision = processor.image_processor(images=images, return_tensors="pt")
            merge_area = processor.image_processor.merge_size**2
            start, pad, end = tokenizer.convert_tokens_to_ids(["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
            for index, grid in enumerate(vision["image_grid_thw"], 1):
                label = tokenizer(f"Picture {index}: ", add_special_tokens=False)["input_ids"]
                tokens = [start] + [pad] * (int(grid.prod()) // merge_area) + [end]
                ids.extend(label + tokens)
                tags.extend([pipe.text_tag] * len(label) + [pipe.image_tag] * len(tokens))
            vision_inputs = {
                "pixel_values": vision["pixel_values"].to(self._device, torch.bfloat16),
                "image_grid_thw": vision["image_grid_thw"].to(self._device),
            }
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][: pipe.max_sequence_length]
        ids.extend(prompt_ids)
        tags.extend([pipe.text_tag] * len(prompt_ids))
        input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        token_types = torch.tensor(processor.create_mm_token_type_ids([ids]), dtype=torch.long, device=self._device)
        # The sharded encoder ends before the final norm at Qwen hidden_states[50].
        hidden = self._encoder(
            input_ids=input_ids,
            mm_token_type_ids=token_types,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            **vision_inputs,
        ).last_hidden_state
        return hidden, torch.tensor(tags, dtype=torch.long)

    def _prepare_latents(self, state: PipelineState) -> None:
        pipe = self._pipe
        ratio = pipe.vae_spatial_compression_ratio
        state.set("latent_height", state.height // ratio)
        state.set("latent_width", state.width // ratio)
        # The original sampler draws the target, all anchor noise, then VAE
        # posteriors from one CPU generator. Reordering changes seeded edits.
        MiniMaxH3ImagePrepareLatentsStep()(pipe, state)
        if state.image:
            multiple = pipe.canvas_multiple
            noise = [
                torch.randn(
                    (
                        1,
                        pipe.vae_latent_channels,
                        image.height // multiple * multiple // ratio,
                        image.width // multiple * multiple // ratio,
                    ),
                    generator=state.generator,
                    device="cpu",
                    dtype=torch.float32,
                )
                for image in state.reference_images
            ]
            state.set("reference_noise", noise)
            MiniMaxH3ImageEditVaeEncoderStep()(pipe, state)
            MiniMaxH3ImageEditPrepareLayoutStep()(pipe, state)
            MiniMaxH3ImageEditPrepareLatentsStep()(pipe, state)
        else:
            MiniMaxH3ImagePrepareLayoutStep()(pipe, state)

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        images = [
            Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy()) for _, _, pixels, _ in batch["media_sources"]
        ]
        generator = torch.Generator(device="cpu").manual_seed(generation["seed"])
        state = PipelineState(
            dict(
                height=generation["height"],
                width=generation["width"],
                image=images,
                generator=generator,
                output_type="pt",
            )
        )
        pipe = self._pipe
        MiniMaxH3ImagePrepareCanvasStep()(pipe, state)
        if images:
            MiniMaxH3ImageEditResizeStep()(pipe, state)
        prompt, tags = self._encode_prompt(batch["prompts"][0], state.vision_images if images else [])
        state.set("text_token_tags", tags)
        self._prepare_latents(state)
        layout = PackedLayout(
            positions=state.position_ids.float(),
            tags=state.token_tags,
            video_indices=state.image_indices,
            audio_indices=state.image_indices[:0],
            text_indices=state.text_indices,
            timestep_indices=None,
            num_condition_video_rows=state.num_reference_rows,
            text_audio_video_order=True,
        )
        conditioning = self._denoiser.prepare_conditioning(prompt, layout)
        target = state.latents[state.num_reference_rows :]
        progress = batch.get("progress_callback")
        for step, delta in enumerate(self._deltas.unbind()):
            if progress and progress(step, len(self._deltas)):
                return [], []
            velocity = self._denoiser(state.latents[None], step, conditioning)
            target.add_(delta * velocity[0])
        if progress and progress(len(self._deltas), len(self._deltas)):
            return [], []
        MiniMaxH3ImageAfterDenoiseStep()(pipe, state)
        MiniMaxH3ImageDecodeStep()(pipe, state)
        # PIL resizing returns a strided CHW view. The shared-memory codec
        # requires dense contiguous outputs, including for unaligned sizes.
        return ([state.images.contiguous()] if self._is_driver else []), []
