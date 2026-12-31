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


from collections.abc import Sequence
from itertools import chain
from typing import NamedTuple

import torch
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel
from torch import nn
from torch.nn import functional as F

from xllm_omni.python.dit.parallel import ParallelLinear, StateDictShard, TensorParallel, load_component_weights

_Rotary = tuple[torch.Tensor, torch.Tensor]


class _Condition(NamedTuple):
    text: torch.Tensor
    text_rotary: _Rotary
    image_rotary: _Rotary
    joint_rotary: _Rotary


class _Modulation(NamedTuple):
    shift: torch.Tensor
    scale: torch.Tensor
    gate: torch.Tensor


def _modulation(values: torch.Tensor) -> _Modulation:
    shift, scale, gate = values.chunk(3, dim=-1)
    return _Modulation(shift, scale + 1, gate)


def _run_blocks(blocks: nn.ModuleList, states: torch.Tensor, modulation: _Modulation, rotary: _Rotary) -> torch.Tensor:
    shift, scale, gate = modulation
    for block in blocks:
        x = block.norm(states) * scale + shift
        attn = block.attn
        q = attn.to_q(x).unflatten(-1, (-1, 128))
        k = attn.to_k(x).unflatten(-1, (-1, 128))
        v = attn.to_v(x).unflatten(-1, (-1, 128))
        # FLUX.3 normalizes and rotates in FP32 before casting back to BF16.
        q = apply_rotary_emb(attn.norm_q(q.float()), rotary, sequence_dim=1).to(v.dtype)
        k = apply_rotary_emb(attn.norm_k(k.float()), rotary, sequence_dim=1).to(v.dtype)
        attended = torch.ops.npu.npu_fusion_attention(
            q,
            k,
            v.contiguous(),
            head_num=q.size(2),
            input_layout="BSND",
            scale=q.size(3) ** -0.5,
            pre_tockens=65535,
            next_tockens=65535,
        )[0].flatten(2)
        states = states + gate * (attn.to_out[0](attended) + block.ff(x))
    return states


class Flux3Transformer(Flux3Transformer2DModel):
    def prepare_condition(self, prompt: torch.Tensor, height: int, width: int) -> _Condition:
        # Text advances on the last RoPE axis. Image coordinates are half
        # the packed row and column indices for this checkpoint.
        length = prompt.size(1)
        ids = torch.zeros((length + height * width, 4))
        ids[:length, 3] = torch.arange(length)
        grid = ids[length:].view(height, width, 4)
        grid[:, :, 1] = torch.arange(height)[:, None] * 0.5
        grid[:, :, 2] = torch.arange(width) * 0.5
        cos, sin = self.pos_embed(ids.to(prompt.device))
        return _Condition(
            self.context_embedder(prompt), (cos[:length], sin[:length]), (cos[length:], sin[length:]), (cos, sin)
        )

    def forward(
        self, latents: torch.Tensor, condition: _Condition, timestep: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        # Each flow step has a source time for image tokens, zero for
        # caption tokens and a common target time for both streams.
        times = torch.stack((timestep, torch.zeros_like(timestep), target)).to(latents.dtype)
        time, zero, target_time = self.time_proj(times * 1000).to(latents.dtype).split(1)
        target_embed = self.target_timestep_embedder(target_time)
        image_embed = self.timestep_embedder(time) + target_embed
        # Keep the checkpoint's projection shapes. Projecting just one
        # token and broadcasting changes BF16 rounding on Ascend.
        image_embed = image_embed.expand(latents.size(1), -1)
        image_act = F.silu(image_embed)
        text_act = F.silu(self.timestep_embedder(zero) + target_embed)
        text_act = text_act.expand(condition.text.size(1), -1)
        text = _run_blocks(
            self.txt_mode_blocks,
            condition.text,
            _modulation(self.early_stream_modulations["txt"](text_act)),
            condition.text_rotary,
        )
        image = _run_blocks(
            self.mode_blocks["image"],
            self.x_embedders["image"](latents),
            _modulation(self.early_stream_modulations["image"](image_act)),
            condition.image_rotary,
        )
        length = text.size(1)
        joint_mod = torch.cat(
            (
                self.single_stream_modulations["txt"](text_act),
                self.single_stream_modulations["image"](image_act),
            )
        )
        states = _run_blocks(
            self.single_transformer_blocks,
            torch.cat((text, image), dim=1),
            _modulation(joint_mod),
            condition.joint_rotary,
        )
        return self.proj_out(self.norm_out(states[:, length:], image_embed))


@torch.no_grad()
def load_transformer(
    path: str, shards: Sequence[StateDictShard], device: torch.device, tp: TensorParallel
) -> Flux3Transformer:
    config = Flux3Transformer.load_config(path)
    if (
        not config.get("flow_map")
        or config["in_channels"] != 128
        or config["attention_head_dim"] != 128
        or config["joint_attention_dim"] != 20480
    ):
        raise ValueError("Expected a distilled FLUX.3 image transformer")
    if config["num_attention_heads"] % tp.size:
        raise ValueError("FLUX.3 requires an equal number of attention heads on each TP rank")
    with torch.device("meta"):
        model = Flux3Transformer.from_config(config)
    # Text-to-image never uses the reference-image stream.
    for modules in (
        model.x_embedders,
        model.mode_blocks,
        model.early_stream_modulations,
        model.single_stream_modulations,
    ):
        del modules["image_cond"]
    blocks = chain(model.txt_mode_blocks, model.mode_blocks["image"], model.single_transformer_blocks)
    for block in blocks:
        attn = block.attn
        attn.to_q = ParallelLinear(attn.to_q, tp)
        attn.to_k = ParallelLinear(attn.to_k, tp)
        attn.to_v = ParallelLinear(attn.to_v, tp)
        attn.to_out[0] = ParallelLinear(attn.to_out[0], tp, row=True)
        block.ff.linear_in = ParallelLinear(block.ff.linear_in, tp, packed=True)
        block.ff.linear_out = ParallelLinear(block.ff.linear_out, tp, row=True)
    load_component_weights(model, shards, device, lambda _: torch.bfloat16)
    return model
