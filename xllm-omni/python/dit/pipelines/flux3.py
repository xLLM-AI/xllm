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

"""Text-to-image inference for FLUX.3 Image Klein with a supplied caption."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from transformers import Qwen3VLConfig, Qwen3VLProcessor, Qwen3VLTextModel

from xllm_omni.python.dit import ComponentLoad
from xllm_omni.python.dit.models.transformers.flux3 import load_transformer
from xllm_omni.python.dit.parallel import StateDictShard, TensorParallel, load_component_weights


class Flux3T2IPipeline:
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

    def checkpoint_components(self) -> tuple[ComponentLoad, ...]:
        return (ComponentLoad("text_encoder"), ComponentLoad("transformer"), ComponentLoad("vae"))

    def load_component(self, name: str, path: str, shards: Sequence[StateDictShard]) -> None:
        if name == "text_encoder":
            # The processor and Qwen3-VL weights share a directory. Only the
            # decoder up to hidden state 32 is needed for text captions.
            self._processor = Qwen3VLProcessor.from_pretrained(path, local_files_only=True)
            config = Qwen3VLConfig.from_pretrained(path, local_files_only=True).text_config
            config.num_hidden_layers = 32
            with torch.device("meta"):
                encoder = Qwen3VLTextModel(config)
            encoder.norm = torch.nn.Identity()
            encoder.rotary_emb = type(encoder.rotary_emb)(config).to(self._device)
            holder = torch.nn.Module()
            holder.model = torch.nn.Module()
            holder.model.language_model = encoder
            load_component_weights(holder, shards, self._device, lambda _: torch.bfloat16)
            self._encoder = encoder
        elif name == "transformer":
            self._transformer = load_transformer(path, shards, self._device, self._tp)
        elif name == "vae":
            config = AutoencoderKLFlux2.load_config(path)
            with torch.device("meta"):
                self._vae = AutoencoderKLFlux2.from_config(config)
            self._vae.bn.num_batches_tracked = None
            load_component_weights(self._vae, shards, self._device, lambda _: torch.float32)
        else:
            raise ValueError(f"Unknown FLUX.3 component: {name}")

    def _encode(self, prompt: str, max_length: int) -> torch.Tensor:
        caption = self._processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = self._processor.tokenizer
        ids = tokenizer(caption, truncation=True, max_length=max_length, return_tensors="pt").input_ids
        # Padding participates in joint attention. Round to 80 tokens and
        # give padding position 1, matching the training-time Qwen3-VL mask.
        length = ids.size(1)
        padded = min(max_length, (length + 79) // 80 * 80)
        mask = torch.arange(padded)[None] < length
        positions = torch.arange(padded)[None].masked_fill(~mask, 1)
        ids = torch.nn.functional.pad(ids, (0, padded - length), value=tokenizer.pad_token_id)
        output = self._encoder(
            input_ids=ids.to(self._device),
            attention_mask=mask.long().to(self._device),
            position_ids=positions.to(self._device),
            output_hidden_states=True,
            use_cache=False,
        )
        return torch.cat(output.hidden_states[4:33:4], dim=-1)

    def _decode(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        grid = latents.transpose(1, 2).reshape(1, -1, height, width)
        mean = self._vae.bn.running_mean.to(grid).view(1, -1, 1, 1)
        std = torch.sqrt(self._vae.bn.running_var + self._vae.config.batch_norm_eps).to(grid).view(1, -1, 1, 1)
        samples = torch.nn.functional.pixel_shuffle(grid * std + mean, 2)
        image = self._vae.decode(samples.float(), return_dict=False)[0]
        return image.mul_(0.5).add_(0.5).clamp_(0, 1)

    @torch.inference_mode()
    def forward(self, batch: Mapping[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        generation = batch["generation_params"]
        height, width = generation["height"] // 16, generation["width"] // 16
        condition = self._transformer.prepare_condition(
            self._encode(batch["prompts"][0], generation["max_sequence_length"]), height, width
        )
        seed = generation["seed"] if generation["seed_is_set"] else 42
        # Draw in FP32 on CPU before packing to preserve the reference RNG stream.
        latents = torch.randn(
            (1, 128, height, width), generator=torch.Generator().manual_seed(seed), dtype=torch.float32
        )
        latents = latents.to(self._device, torch.bfloat16).flatten(2).transpose(1, 2)
        steps = generation["num_inference_steps"]
        scheduler = FlowMatchEulerDiscreteScheduler(shift=6.93)
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device=self._device)
        scheduler.set_begin_index(0)
        # The flow map conditions on both ends of each Euler interval.
        times = torch.nn.functional.pad(scheduler.timesteps / 1000, (0, 1))
        for i, timestep in enumerate(scheduler.timesteps):
            noise = self._transformer(latents, condition, times[i], times[i + 1])
            latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]
        if not self._is_driver:
            return [], []
        return [self._decode(latents, height, width)], []
