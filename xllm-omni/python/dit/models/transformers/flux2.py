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

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch
from diffusers import Flux2Transformer2DModel
from torch import nn
from torch.nn import functional as F

from xllm.python import _load_kernel_package
from xllm_omni.python.dit.parallel import ParallelLinear, StateDictShard, TensorParallel, load_component_weights


class _PackedLinear(ParallelLinear):
    """Shard each projection inside a FLUX.2 single-stream weight separately."""

    def __init__(self, base: nn.Linear, tp: TensorParallel, widths: tuple[int, ...], *, row: bool = False) -> None:
        super().__init__(base, tp, row=row)
        if any(width % tp.size for width in widths):
            raise ValueError(f"Cannot shard FLUX.2 projections {widths} across {tp.size} ranks")
        self._widths = widths

    def shard(self, value: torch.Tensor, parameter: str) -> torch.Tensor:
        if self._row and parameter == "bias":
            return value
        axis = 1 if self._row else 0
        pieces = value.split(self._widths, dim=axis)
        return torch.cat([piece.chunk(self._group.size, dim=axis)[self._group.rank] for piece in pieces], dim=axis)


def shard_transformer(model: Flux2Transformer2DModel, tp: TensorParallel) -> None:
    if model.config.num_attention_heads % tp.size:
        raise ValueError("FLUX.2 requires an equal number of attention heads on each TP rank")
    for block in model.transformer_blocks:
        attn = block.attn
        for name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj"):
            setattr(attn, name, ParallelLinear(getattr(attn, name), tp))
        attn.to_out[0] = ParallelLinear(attn.to_out[0], tp, row=True)
        attn.to_add_out = ParallelLinear(attn.to_add_out, tp, row=True)
        for ff in (block.ff, block.ff_context):
            ff.linear_in = ParallelLinear(ff.linear_in, tp, packed=True)
            ff.linear_out = ParallelLinear(ff.linear_out, tp, row=True)

    for block in model.single_transformer_blocks:
        attn = block.attn
        # Q, K, V and both SwiGLU halves share one input projection. Only
        # attention and the activated MLP feed the row-parallel projection.
        dim, mlp = attn.inner_dim, attn.mlp_hidden_dim
        attn.to_qkv_mlp_proj = _PackedLinear(attn.to_qkv_mlp_proj, tp, (dim, dim, dim, mlp, mlp))
        attn.to_out = _PackedLinear(attn.to_out, tp, (dim, mlp), row=True)
        attn.inner_dim = dim // tp.size
        attn.mlp_hidden_dim = mlp // tp.size


def _prepare_attention(model: Flux2Transformer2DModel) -> None:
    for block in model.transformer_blocks:
        attn = block.attn
        image = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight])
        text = torch.cat([attn.add_q_proj.weight, attn.add_k_proj.weight, attn.add_v_proj.weight])
        attn.register_buffer("image_qkv", image, persistent=False)
        attn.register_buffer("text_qkv", text, persistent=False)
        del attn.to_q, attn.to_k, attn.to_v, attn.add_q_proj, attn.add_k_proj, attn.add_v_proj


_Rotary = tuple[torch.Tensor, torch.Tensor]


class _Condition(NamedTuple):
    text: torch.Tensor
    image_rotary: _Rotary
    text_rotary: _Rotary
    joint_rotary: _Rotary


class _Step(NamedTuple):
    embedding: torch.Tensor
    image: tuple[torch.Tensor, ...]
    text: tuple[torch.Tensor, ...]
    single: tuple[torch.Tensor, ...]


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.ops.npu.npu_fusion_attention(
        q,
        k,
        v,
        head_num=q.size(2),
        input_layout="BSND",
        scale=q.size(3) ** -0.5,
        pre_tockens=65535,
        next_tockens=65535,
    )[0].flatten(2)


def _update(
    states: torch.Tensor, output: torch.Tensor, mod: tuple[torch.Tensor, ...], norm: nn.Module, ff: nn.Module
) -> torch.Tensor:
    _, _, attn_gate, shift, scale, gate = mod
    states = states + attn_gate * output
    return states + gate * ff(norm(states) * scale + shift)


def _modulations(values: torch.Tensor, width: int) -> tuple[tuple[torch.Tensor, ...], ...]:
    # All blocks in one stream use the same shift, scale and gate.
    values = values.view(values.size(0), -1, width)
    values[:, 1::3].add_(1)
    return tuple(row.unbind() for row in values.unbind())


class Flux2Transformer(Flux2Transformer2DModel):
    def prepare_condition(self, prompt: torch.Tensor, text_ids: torch.Tensor, image_ids: torch.Tensor) -> _Condition:
        cos, sin = self.pos_embed(torch.cat((text_ids[0], image_ids[0])))
        length = text_ids.size(1)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return _Condition(
            self.context_embedder(prompt),
            (cos[:, length:], sin[:, length:]),
            (cos[:, :length], sin[:, :length]),
            (cos, sin),
        )

    def step_conditions(self, timesteps: torch.Tensor, guidance: torch.Tensor) -> Iterator[_Step]:
        for times in timesteps.split(32):
            times = times.to(guidance.dtype) / 1000
            embeddings = self.time_guidance_embed(times * 1000, guidance * 1000)
            image = _modulations(self.double_stream_modulation_img(embeddings), self.inner_dim)
            text = _modulations(self.double_stream_modulation_txt(embeddings), self.inner_dim)
            single = _modulations(self.single_stream_modulation(embeddings), self.inner_dim)
            for i, embedding in enumerate(embeddings.split(1)):
                yield _Step(embedding, image[i], text[i], single[i])

    def _qkv(
        self,
        projection: torch.Tensor,
        norm_q: nn.RMSNorm,
        norm_k: nn.RMSNorm,
        rotary: _Rotary,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Like Wan, FLUX.2 rotates adjacent channels with FP32 coefficients.
        q, k, v = projection.unflatten(-1, (-1, 128)).chunk(3, dim=2)
        return self._rotary(norm_q(q), rotary), self._rotary(norm_k(k), rotary), v.contiguous()

    def forward(self, latents: torch.Tensor, condition: _Condition, step: _Step) -> torch.Tensor:
        text, image_rotary, text_rotary, joint_rotary = condition
        image = self.x_embedder(latents)
        length = text.size(1)
        img, ctx = step.image, step.text
        for block in self.transformer_blocks:
            attn = block.attn
            x = block.norm1(image) * img[1] + img[0]
            y = block.norm1_context(text) * ctx[1] + ctx[0]
            image_qkv = self._qkv(F.linear(x, attn.image_qkv), attn.norm_q, attn.norm_k, image_rotary)
            text_qkv = self._qkv(F.linear(y, attn.text_qkv), attn.norm_added_q, attn.norm_added_k, text_rotary)
            result = _attention(*(torch.cat(parts, dim=1) for parts in zip(text_qkv, image_qkv, strict=True)))
            image = _update(image, attn.to_out[0](result[:, length:]), img, block.norm2, block.ff)
            text = _update(text, attn.to_add_out(result[:, :length]), ctx, block.norm2_context, block.ff_context)

        states = torch.cat((text, image), dim=1)
        shift, scale, gate = step.single
        for block in self.single_transformer_blocks:
            attn = block.attn
            projected = attn.to_qkv_mlp_proj(block.norm(states) * scale + shift)
            width = 3 * attn.inner_dim
            qkv = self._qkv(projected[..., :width], attn.norm_q, attn.norm_k, joint_rotary)
            attended = _attention(*qkv)
            mlp = attn.mlp_act_fn(projected[..., width:])
            states = states + gate * attn.to_out(torch.cat((attended, mlp), dim=-1))
        return self.proj_out(self.norm_out(states[:, length:], step.embedding))


@torch.no_grad()
def load_transformer(
    path: str, shards: Sequence[StateDictShard], device: torch.device, tp: TensorParallel, *, is_klein: bool = False
) -> Flux2Transformer:
    config = Flux2Transformer.load_config(path)
    if (
        config["in_channels"] != 128
        or (config.get("out_channels") or 128) != 128
        or config["joint_attention_dim"] not in ((7680, 12288) if is_klein else (15360,))
        or config["attention_head_dim"] != 128
        or config.get("guidance_embeds", True) == is_klein
    ):
        raise ValueError(f"Unexpected FLUX.2 transformer configuration at {path}")
    with torch.device("meta"):
        model = Flux2Transformer.from_config(config)
    shard_transformer(model, tp)
    load_component_weights(model, shards, device, lambda _: torch.bfloat16)
    kernels = _load_kernel_package()
    from xllm_kernel.ops.positional_encoding import WAN_ROTARY_MUL_OPERATION

    if WAN_ROTARY_MUL_OPERATION.prepared is None:
        kernels.initialize(device="npu", execution_mode="eager", operations=("wan_rotary_mul",))
    model._rotary = WAN_ROTARY_MUL_OPERATION.get_prepared().function
    _prepare_attention(model)
    return model
