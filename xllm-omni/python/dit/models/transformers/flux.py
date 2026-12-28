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
from diffusers import FluxTransformer2DModel
from diffusers.models.transformers.transformer_flux import FluxAttention

from xllm.python import _load_kernel_package
from xllm_omni.python.dit.parallel import StateDictShard, load_component_weights


class _FluxCondition(NamedTuple):
    text: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]


_Modulation = tuple[torch.Tensor, ...]


class _StepCondition(NamedTuple):
    embedding: torch.Tensor
    joint: tuple[tuple[_Modulation, _Modulation], ...]
    single: tuple[_Modulation, ...]


def _modulations(projection: torch.nn.Linear, activated: torch.Tensor) -> tuple[_Modulation, ...]:
    # Each attention or MLP branch uses (shift, 1 + scale, gate).
    values = projection(activated).view(activated.size(0), -1, 3, activated.size(1))
    values[:, :, 1].add_(1)
    return tuple(row.unbind() for row in values.flatten(1, 2).unbind())


def _feed_forward(
    states: torch.Tensor, attended: torch.Tensor, modulation: _Modulation, norm: torch.nn.Module, ff: torch.nn.Module
) -> torch.Tensor:
    _, _, attention_gate, shift, scale, gate = modulation
    states = states + attention_gate * attended
    return states + gate * ff(norm(states) * scale + shift)


def _pack_rotary_pairs(projection: torch.nn.Linear, norm: torch.nn.RMSNorm) -> None:
    # FLUX interleaves each rotary pair. The fused kernel takes the two halves
    # separately, so permute Q and K once at load time, including their affine weights.
    half = norm.weight.numel() // 2
    for tensor in (projection.weight, projection.bias, norm.weight):
        tensor.copy_(tensor.unflatten(0, (-1, half, 2)).transpose(1, 2).reshape_as(tensor))


def _qkv(
    projected: torch.Tensor,
    norm_q: torch.nn.RMSNorm,
    norm_k: torch.nn.RMSNorm,
    cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from xllm_kernel.ops.positional_encoding import fused_qk_norm_rope

    dim = norm_q.weight.numel()
    heads = projected.size(-1) // (3 * dim)
    q, k, v = fused_qk_norm_rope(
        projected[0],
        num_heads_q=heads,
        num_heads_k=heads,
        eps=norm_q.eps,
        q_weight=norm_q.weight,
        k_weight=norm_k.weight,
        cos_sin_cache=cache,
        position_ids=positions,
    )
    shape = (1, -1, heads, dim)
    return q.view(shape), k.view(shape), v.view(shape)


def _attention(
    attn: FluxAttention,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    cache, positions = image_rotary_emb
    query, key, value = _qkv(
        attn.to_qkv(hidden_states), attn.norm_q, attn.norm_k, cache, positions[-hidden_states.size(1) :]
    )
    if encoder_hidden_states is not None:
        text = _qkv(
            attn.to_added_qkv(encoder_hidden_states),
            attn.norm_added_q,
            attn.norm_added_k,
            cache,
            positions[: encoder_hidden_states.size(1)],
        )
        query, key, value = (torch.cat(pair, dim=1) for pair in zip(text, (query, key, value), strict=True))
    output = torch.ops.npu.npu_fusion_attention(
        query,
        key,
        value,
        head_num=attn.heads,
        input_layout="BSND",
        scale=attn.head_dim**-0.5,
        pre_tockens=65535,
        next_tockens=65535,
    )[0].flatten(2)
    if encoder_hidden_states is None:
        return output
    text_out, image_out = output.split((encoder_hidden_states.size(1), hidden_states.size(1)), dim=1)
    return attn.to_out[0](image_out), attn.to_add_out(text_out)


def joint_block(
    block: torch.nn.Module,
    image: torch.Tensor,
    text: torch.Tensor,
    img: _Modulation,
    ctx: _Modulation,
    rotary: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    image_norm = block.norm1.norm(image) * img[1] + img[0]
    text_norm = block.norm1_context.norm(text) * ctx[1] + ctx[0]
    image_out, text_out = _attention(block.attn, image_norm, text_norm, rotary)
    image = _feed_forward(image, image_out, img, block.norm2, block.ff)
    text = _feed_forward(text, text_out, ctx, block.norm2_context, block.ff_context)
    return image, text


def single_block(
    block: torch.nn.Module, states: torch.Tensor, modulation: _Modulation, rotary: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    shift, scale, gate = modulation
    normalized = block.norm.norm(states) * scale + shift
    mlp = block.act_mlp(block.proj_mlp(normalized))
    attended = _attention(block.attn, normalized, None, rotary)
    return states + gate * block.proj_out(torch.cat((attended, mlp), dim=-1))


class FluxTransformer(FluxTransformer2DModel):
    def prepare_condition(
        self, prompt: torch.Tensor, text_ids: torch.Tensor, image_ids: torch.Tensor
    ) -> _FluxCondition:
        cos, sin = self.pos_embed(torch.cat((text_ids, image_ids)))
        cache = torch.cat((cos[:, ::2], sin[:, ::2]), dim=-1).to(prompt.dtype)
        positions = torch.arange(cache.size(0), device=prompt.device, dtype=torch.int32)
        return _FluxCondition(self.context_embedder(prompt), (cache, positions))

    def step_conditions(
        self, timesteps: torch.Tensor, pooled: torch.Tensor, guidance: torch.Tensor
    ) -> Iterator[_StepCondition]:
        # All modulation vectors depend only on the prompt and time. Project a
        # batch of steps per layer, bounding temporary storage for long schedules.
        for times in timesteps.split(32):
            times = times.to(pooled.dtype) / 1000
            temb = self.time_text_embed(times * 1000, guidance * 1000, pooled)
            activated = torch.nn.functional.silu(temb)
            joint = [
                (_modulations(block.norm1.linear, activated), _modulations(block.norm1_context.linear, activated))
                for block in self.transformer_blocks
            ]
            single = [_modulations(block.norm.linear, activated) for block in self.single_transformer_blocks]
            for i, embedding in enumerate(temb.split(1)):
                yield _StepCondition(
                    embedding, tuple((image[i], text[i]) for image, text in joint), tuple(layer[i] for layer in single)
                )

    def forward(
        self,
        latents: torch.Tensor,
        condition: _FluxCondition,
        step: _StepCondition,
        cache_stack: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        image = self.x_embedder(latents)
        if cache_stack is None:
            image = self._run_blocks(image, condition, step)
        else:
            image = cache_stack(image, condition.text, rotary=condition.rotary, step=step)
        return self.proj_out(self.norm_out(image, step.embedding))

    def _run_blocks(self, image: torch.Tensor, condition: _FluxCondition, step: _StepCondition) -> torch.Tensor:
        text = condition.text
        for block, (img, ctx) in zip(self.transformer_blocks, step.joint, strict=True):
            image, text = joint_block(block, image, text, img, ctx, condition.rotary)

        # Single-stream blocks keep the prefix until the final projection.
        states = torch.cat((text, image), dim=1)
        for block, modulation in zip(self.single_transformer_blocks, step.single, strict=True):
            states = single_block(block, states, modulation, condition.rotary)
        return states[:, text.size(1) :]


@torch.no_grad()
def load_transformer(
    path: str, shards: Sequence[StateDictShard], device: torch.device, in_channels: int
) -> FluxTransformer:
    config = FluxTransformer.load_config(path)
    if (
        config["in_channels"] != in_channels
        or (config.get("out_channels") or in_channels) != 64
        or not config.get("guidance_embeds")
    ):
        raise ValueError(
            f"Expected a guided FLUX.1 transformer with {in_channels} input and 64 output channels at {path}"
        )
    with torch.device("meta"):
        model = FluxTransformer.from_config(config)
    load_component_weights(model, shards, device, lambda _: torch.bfloat16)
    kernels = _load_kernel_package()
    from xllm_kernel.ops.positional_encoding import FUSED_QK_NORM_ROPE_OPERATION

    # The general Python runtime already prepares this operation. A standalone DiT worker does not.
    if FUSED_QK_NORM_ROPE_OPERATION.prepared is None:
        kernels.initialize(device="npu", execution_mode="eager", operations=("fused_qk_norm_rope",))
    for block in (*model.transformer_blocks, *model.single_transformer_blocks):
        attn = block.attn
        _pack_rotary_pairs(attn.to_q, attn.norm_q)
        _pack_rotary_pairs(attn.to_k, attn.norm_k)
        if attn.added_kv_proj_dim is not None:
            _pack_rotary_pairs(attn.add_q_proj, attn.norm_added_q)
            _pack_rotary_pairs(attn.add_k_proj, attn.norm_added_k)
        attn.fuse_projections()
        del attn.to_q, attn.to_k, attn.to_v
        if attn.added_kv_proj_dim is not None:
            del attn.add_q_proj, attn.add_k_proj, attn.add_v_proj
    return model
