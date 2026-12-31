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

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import xllm_kernel
from diffusers import QwenImageTransformer2DModel
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope
from torch.nn import functional as F
from xllm_kernel.ops.attention.mha import FUSION_ATTENTION, fusion_attention
from xllm_kernel.ops.positional_encoding import INTERLEAVED_ROTARY_MUL_OPERATION, interleaved_rotary_mul

from xllm_omni.python.dit.parallel import (
    ParallelLinear,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    load_component_weights,
)

_COLUMN_PROJECTIONS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "img_mlp.net.0.proj",
    "txt_mlp.net.0.proj",
)
_ROW_PROJECTIONS = (
    "attn.to_out.0",
    "attn.to_add_out",
    "img_mlp.net.2",
    "txt_mlp.net.2",
)


class _JointRotary(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    text_tokens: int
    image_tokens: int


class QwenImageCondition(NamedTuple):
    text: torch.Tensor
    rotary: _JointRotary
    target_tokens: int


def _shard_sequence(states: torch.Tensor, sp: SequenceParallel) -> torch.Tensor:
    if sp.size == 1:
        return states
    padding = -states.size(1) % sp.size
    if padding:
        states = F.pad(states, (0, 0, 0, padding))
    return states.chunk(sp.size, dim=1)[sp.rank].contiguous()


def _modulate(
    states: torch.Tensor, params: torch.Tensor, lengths: tuple[int, int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    shift, scale, gate = params.chunk(3, dim=-1)
    if lengths is None:
        return states * (1 + scale) + shift, gate
    # Each normalized slice is private to this block. Broadcast its single
    # per-image scale and bias without materializing token-sized copies.
    for part, weight, bias in zip(states.split(lengths, dim=1), (scale + 1).chunk(2), shift.chunk(2), strict=True):
        part.mul_(weight).add_(bias)
    return states, gate


def _gated_residual(
    states: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    lengths: tuple[int, int] | None,
) -> torch.Tensor:
    if lengths is None:
        return states + update * gate
    for part, weight in zip(update.split(lengths, dim=1), gate.chunk(2), strict=True):
        part.mul_(weight)
    return states + update


_QKV = tuple[torch.Tensor, ...]


class _JointAttention:
    def __init__(self, sp: SequenceParallel) -> None:
        self._sp = sp

    def _exchange_qkv(self, qkv: _QKV, length: int) -> _QKV:
        if self._sp.size == 1:
            return qkv
        # Exchange Q/K/V together. The image and text streams pad independently.
        return self._sp.exchange(torch.cat(qkv), True)[:, :length].chunk(3)

    def _pad_sequence(self, states: torch.Tensor) -> torch.Tensor:
        padding = -states.size(1) % self._sp.size
        if padding:
            return F.pad(states, (0, 0, 0, 0, 0, padding))
        return states

    def _restore_sequence(self, states: torch.Tensor) -> torch.Tensor:
        if self._sp.size > 1:
            states = self._sp.exchange(self._pad_sequence(states), False)
        return states.flatten(2).contiguous()

    def start_image_qkv(self, attn: Attention, states: torch.Tensor, length: int) -> _QKV | Callable[[], _QKV]:
        heads = (-1, attn.inner_dim // attn.heads)
        image = (
            attn.norm_q(attn.to_q(states).unflatten(-1, heads)),
            attn.norm_k(attn.to_k(states).unflatten(-1, heads)),
            attn.to_v(states).unflatten(-1, heads),
        )
        if self._sp.async_exchange is None:
            return self._exchange_qkv(image, length)
        wait = self._sp.async_exchange(torch.cat(image), True)

        def finish() -> _QKV:
            nonlocal wait
            exchanged = wait()
            # The native callback owns the packed receive buffer even after unpacking.
            del wait
            return exchanged[:, :length].chunk(3)

        return finish

    def __call__(
        self,
        attn: Attention,
        image: _QKV | Callable[[], _QKV],
        encoder_hidden_states: torch.Tensor,
        rotary: _JointRotary,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        heads = (-1, attn.inner_dim // attn.heads)
        text = (
            attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, heads)),
            attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, heads)),
            attn.add_v_proj(encoder_hidden_states).unflatten(-1, heads),
        )
        if callable(image):
            image = image()
        text = self._exchange_qkv(text, rotary.text_tokens)
        query, key, value = (torch.cat(pair, dim=1) for pair in zip(text, image, strict=True))
        query = interleaved_rotary_mul(query, (rotary.cos, rotary.sin), output_dtype=value.dtype)
        key = interleaved_rotary_mul(key, (rotary.cos, rotary.sin), output_dtype=value.dtype)
        output = fusion_attention(query, key, value)
        text_output, image_output = output.split((rotary.text_tokens, rotary.image_tokens), dim=1)
        if self._sp.async_exchange is not None:
            local_text = self._restore_sequence(text_output)
            restore_image = self._sp.async_exchange(self._pad_sequence(image_output), False)
            text_update = attn.to_add_out(local_text)
            return attn.to_out[0](restore_image().flatten(2).contiguous()), text_update
        return attn.to_out[0](self._restore_sequence(image_output)), attn.to_add_out(
            self._restore_sequence(text_output)
        )


class QwenImageTransformer(QwenImageTransformer2DModel):
    _sp: SequenceParallel

    def prepare_condition(self, prompt: torch.Tensor, shapes: list[tuple[int, int, int]]) -> QwenImageCondition:
        text = self.txt_in(self.txt_norm(prompt))
        # Build complex frequencies on CPU once per prompt, then keep real
        # interleaved tables on the NPU for all blocks and denoising steps.
        image_freqs, text_freqs = self.pos_embed([shapes], max_txt_seq_len=text.size(1), device=torch.device("cpu"))
        freqs = torch.cat((text_freqs, image_freqs))
        cos, sin = (
            part.repeat_interleave(2, dim=-1)[None, :, None, :].to(prompt.device) for part in (freqs.real, freqs.imag)
        )
        rotary = _JointRotary(cos, sin, text.size(1), image_freqs.size(0))
        _, height, width = shapes[0]
        return QwenImageCondition(_shard_sequence(text, self._sp), rotary, height * width)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        condition: QwenImageCondition,
    ) -> torch.Tensor:
        image = self.img_in(_shard_sequence(hidden_states, self._sp))
        text = condition.text
        if self.zero_cond_t:
            timestep = torch.cat((timestep, torch.zeros_like(timestep)))
        temb = self.time_text_embed(timestep, image)
        text_temb = temb[: image.size(0)]
        # Images are packed as output followed by references. In 2511 the latter
        # use t=0. A sequence shard can contain either range or span both.
        image_temb = text_temb
        lengths = None
        if self.zero_cond_t:
            target = condition.target_tokens - self._sp.rank * image.size(1)
            if target <= 0:
                image_temb = temb[image.size(0) :]
            elif target < image.size(1):
                image_temb = temb
                lengths = (target, image.size(1) - target)

        attention = _JointAttention(self._sp)
        for block in self.transformer_blocks:
            img_attn, img_ff = block.img_mod(image_temb).unsqueeze(1).chunk(2, dim=-1)
            img_input, img_gate = _modulate(block.img_norm1(image), img_attn, lengths)
            # Overlap the image exchange with text modulation, normalization and QKV projection.
            image_qkv = attention.start_image_qkv(block.attn, img_input, condition.rotary.image_tokens)
            txt_attn, txt_ff = block.txt_mod(text_temb).unsqueeze(1).chunk(2, dim=-1)
            txt_input, txt_gate = _modulate(block.txt_norm1(text), txt_attn)
            img_update, txt_update = attention(block.attn, image_qkv, txt_input, condition.rotary)
            del image_qkv
            image = _gated_residual(image, img_update, img_gate, lengths)
            text = text + txt_update * txt_gate
            img_input, img_gate = _modulate(block.img_norm2(image), img_ff, lengths)
            txt_input, txt_gate = _modulate(block.txt_norm2(text), txt_ff)
            image = _gated_residual(image, block.img_mlp(img_input), img_gate, lengths)
            text = text + block.txt_mlp(txt_input) * txt_gate
        output = self.proj_out(self.norm_out(image, text_temb))
        if self._sp.size > 1:
            output = self._sp.gather(output)[:, : hidden_states.size(1)]
        return output


def load_transformer(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    tp: TensorParallel,
    sp: SequenceParallel,
) -> QwenImageTransformer:
    config = QwenImageTransformer.load_config(path)
    if (
        config["in_channels"] != 64
        or config["out_channels"] != 16
        or config["joint_attention_dim"] != 3584
        or config["patch_size"] != 2
        or config.get("guidance_embeds")
        or config.get("use_layer3d_rope")
        or config.get("use_additional_t_cond")
    ):
        raise ValueError(f"Expected a Qwen Image Edit transformer at {path}")
    if config["num_attention_heads"] % (tp.size * sp.size):
        raise ValueError("Qwen Image attention heads must be divisible by TP * SP")
    with torch.device("meta"):
        model = QwenImageTransformer.from_config(config)
    model._sp = sp
    # The checkpoint omits the non-persistent frequency tables built on meta.
    model.pos_embed = QwenEmbedRope(theta=10000, axes_dim=list(model.config.axes_dims_rope), scale_rope=True)
    if tp.size > 1:
        for block in model.transformer_blocks:
            for name in _COLUMN_PROJECTIONS + _ROW_PROJECTIONS:
                block.set_submodule(
                    name,
                    ParallelLinear(block.get_submodule(name), tp, row=name in _ROW_PROJECTIONS),
                )
    load_component_weights(model, shards, device, lambda _: torch.bfloat16)
    if device.type in ("npu", "privateuseone") and (
        FUSION_ATTENTION.prepared is None or INTERLEAVED_ROTARY_MUL_OPERATION.prepared is None
    ):
        xllm_kernel.initialize(
            device="npu", execution_mode="eager", operations=("fusion_attention", "interleaved_rotary_mul")
        )
    return model
