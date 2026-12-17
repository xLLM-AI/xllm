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
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Any

import torch
from diffusers import WanTransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import WanAttention, WanRotaryPosEmbed, WanTransformerBlock
from torch.nn import functional as F

from scripts.logger import logger
from xllm.python import _load_kernel_package
from xllm.python.dit.parallel import (
    ParallelLinear,
    ParallelRMSNorm,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    load_component_weights,
)

_LaserAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]
WanSparseAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
_NormModulation = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]
_GatedResidual = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
_Rotary = Callable[[torch.Tensor, tuple[torch.Tensor, torch.Tensor]], torch.Tensor]
_RAINFUSION_TYPES = {"rain_fusion": "rf_v2", "sparse_attention": "rf_v3"}


@dataclass(frozen=True)
class WanRainFusionConfig:
    sparse_type: str
    sparsity: float
    start_step: int

    @classmethod
    def from_options(cls, *, version: str, sparsity: float, start_step: int) -> "WanRainFusionConfig | None":
        if version not in _RAINFUSION_TYPES:
            raise ValueError(f"Unsupported Wan sparse attention version: {version}")
        if not 0 <= sparsity < 1:
            raise ValueError("Wan RainFusion sparsity must be in [0, 1)")
        if type(start_step) is not int or start_step < 0:
            raise ValueError("Wan RainFusion start_step must be a nonnegative integer")
        if sparsity == 0:
            return None
        return cls(_RAINFUSION_TYPES[version], sparsity, start_step)


def _apply_rotary(states: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotated = torch.ops.npu.npu_rotary_mul(states.float(), cos, sin, rotary_mode="interleave")
    return rotated.to(states.dtype)


def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    live_rows: int | None = None,
    *,
    laser: _LaserAttention | None = None,
    rainfusion: WanSparseAttention | None = None,
) -> torch.Tensor:
    query_rows, heads, head_dim = query.shape[1:]
    padding = 0
    if live_rows is not None and live_rows < query_rows:
        # Restore the padded rows after attention for the inverse SP exchange.
        padding = query_rows - live_rows
        query, key, value = (tensor[:, :live_rows] for tensor in (query, key, value))
    if rainfusion is not None:
        output = rainfusion(query, key, value)
    elif laser is not None and query.size(1) >= 2048:
        output = laser(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), head_dim**-0.5).transpose(
            1, 2
        )
    else:
        output = torch.ops.npu.npu_fusion_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            head_num=heads,
            input_layout="BNSD",
            scale=head_dim**-0.5,
            pre_tockens=65535,
            next_tockens=65535,
        )[0].transpose(1, 2)
    return F.pad(output, (0, 0, 0, 0, 0, padding)) if padding else output


class _WanAttentionProcessor:
    def __init__(
        self, sp: SequenceParallel, laser: _LaserAttention | None = None, rotary: _Rotary = _apply_rotary
    ) -> None:
        self._sp = sp
        self._laser = laser
        self._rotary = rotary
        self.live_rows = 0
        self.rainfusion: WanSparseAttention | None = None

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        async_exchange = self._sp.async_exchange if encoder_hidden_states is None else None
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states[:, -512:]
        query = attn.norm_q(attn.to_q(hidden_states)).unflatten(-1, (attn.heads, -1))
        if async_exchange is not None:
            # Wait after the next projection so only one exchange is in flight.
            if rotary_emb is not None:
                query = self._rotary(query, rotary_emb)
            wait_query = async_exchange(query.contiguous(), True)
            del query
        key = attn.norm_k(attn.to_k(context)).unflatten(-1, (attn.heads, -1))
        if async_exchange is not None:
            if rotary_emb is not None:
                key = self._rotary(key, rotary_emb)
            query = wait_query()
            del wait_query
            wait_key = async_exchange(key.contiguous(), True)
            del key
        value = attn.to_v(context).unflatten(-1, (attn.heads, -1))

        if async_exchange is not None:
            key = wait_key()
            del wait_key
        elif rotary_emb is not None:
            query = self._rotary(query, rotary_emb)
            key = self._rotary(key, rotary_emb)
        if encoder_hidden_states is None:
            if async_exchange is None:
                query = self._sp.exchange(query.contiguous(), True)
                key = self._sp.exchange(key.contiguous(), True)
            value = self._sp.exchange(value.contiguous(), True)
            output = _attention(query, key, value, self.live_rows, laser=self._laser, rainfusion=self.rainfusion)
            output = self._sp.exchange(output, False)
        else:
            output = _attention(query, key, value)
            # Wan2.1 concatenates CLIP image tokens before 512 UMT5 tokens.
            image_states = encoder_hidden_states[:, :-512]
            image_key = attn.norm_added_k(attn.add_k_proj(image_states)).unflatten(-1, (attn.heads, -1))
            image_value = attn.add_v_proj(image_states).unflatten(-1, (attn.heads, -1))
            output = output + _attention(query, image_key, image_value)
        return attn.to_out[1](attn.to_out[0](output.flatten(-2)))


class WanI2VBlock(torch.nn.Module):
    """Wan2.1 block with shared CFG preparation and startup-bound arithmetic."""

    def __init__(
        self,
        block: WanTransformerBlock,
        norm_modulation: _NormModulation,
        gated_residual: _GatedResidual,
    ) -> None:
        super().__init__()
        # Retain the checkpoint's module names, Parameter objects and dtypes.
        self.norm1 = block.norm1
        self.attn1 = block.attn1
        self.norm2 = block.norm2
        self.attn2 = block.attn2
        self.norm3 = block.norm3
        self.ffn = block.ffn
        self.scale_shift_table = block.scale_shift_table
        self._norm_modulation = norm_modulation
        self._gated_residual = gated_residual
        self._cross_attn_norm = not isinstance(self.norm2, torch.nn.Identity)

    def set_self_attention(self, live_rows: int, rainfusion: WanSparseAttention | None) -> None:
        self.attn1.processor.live_rows = live_rows
        self.attn1.processor.rainfusion = rainfusion

    def prepare_self_attention(
        self,
        states: torch.Tensor,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = (self.scale_shift_table + timestep_proj.float()).chunk(
            6, dim=1
        )
        normalized = self._norm_modulation(states, scale, shift, self.norm1.eps)
        attention = self.attn1(normalized, None, None, rotary)
        states = self._gated_residual(states, attention, gate)
        return states, (ffn_shift, ffn_scale, ffn_gate)

    def finish(
        self,
        states: torch.Tensor,
        context: torch.Tensor,
        ffn_modulation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift, scale, gate = ffn_modulation
        normalized = self.norm2(states.float()).type_as(states) if self._cross_attn_norm else states
        # Keep the BF16 cross-attention residual boundary before norm3.
        states = states + self.attn2(normalized, context, None, None)
        normalized = self._norm_modulation(states, scale, shift, self.norm3.eps)
        return self._gated_residual(states, self.ffn(normalized), gate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        states, modulation = self.prepare_self_attention(hidden_states, timestep_proj, rotary)
        return self.finish(states, encoder_hidden_states, modulation)


class WanI2VTransformer(WanTransformer3DModel):
    _sp: SequenceParallel
    _rainfusion: Callable[..., torch.Tensor] | None = None
    _rainfusion_start_step: int = 0
    cache_stacks: dict[str, torch.nn.Module] | None = None

    def prepare_rotary(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The rotary frequencies depend only on the latent grid, which is fixed
        # across denoising steps and both CFG branches of a request.
        cos, sin = self.rope(latents)
        padding = (-cos.size(1)) % self._sp.size
        if padding:
            cos = F.pad(cos, (0, 0, 0, 0, 0, padding))
            sin = F.pad(sin, (0, 0, 0, 0, 0, padding))
        return (
            cos.chunk(self._sp.size, dim=1)[self._sp.rank].contiguous(),
            sin.chunk(self._sp.size, dim=1)[self._sp.rank].contiguous(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        *,
        step_idx: int = 0,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        negative_encoder_hidden_states: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        rotary = self.prepare_rotary(hidden_states) if rotary_emb is None else rotary_emb
        states = self.patch_embedding(hidden_states)
        grid = tuple(states.shape[2:])
        states = states.flatten(2).transpose(1, 2)
        live_rows = states.shape[1]
        # Select once per scheduler step, even when Cache-DiT skips the middle blocks.
        # MindIE-SD rearranges 8x8 tiles. Keep short sequences (<32 blocks) dense.
        rainfusion = None
        if (
            self._rainfusion is not None
            and step_idx >= self._rainfusion_start_step
            and live_rows >= 32 * 128
            and min(grid[1:]) >= 8
        ):
            rainfusion = partial(self._rainfusion, grid=grid)
        padding = (-live_rows) % self._sp.size
        if padding:
            states = F.pad(states, (0, 0, 0, padding))
        states = states.chunk(self._sp.size, dim=1)[self._sp.rank].contiguous()
        temb, timestep_proj, text, image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
        context = torch.cat((image, text), dim=1)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if negative_encoder_hidden_states is None:
            output = self._run_blocks(states, context, temb, timestep_proj, rotary, grid, rainfusion)
        else:
            negative_text = self.condition_embedder.text_embedder(negative_encoder_hidden_states)
            negative_context = torch.cat((image, negative_text), dim=1)
            block_inputs = states
            first = self.blocks[0]
            first.set_self_attention(live_rows, rainfusion)
            # The two CFG branches first diverge at the first block's cross-attention.
            shared_first_block = first.prepare_self_attention(states, timestep_proj, rotary)
            positive = self._run_blocks(
                block_inputs,
                context,
                temb,
                timestep_proj,
                rotary,
                grid,
                rainfusion,
                shared_first_block=shared_first_block,
            )
            unconditional = self._run_blocks(
                block_inputs,
                negative_context,
                temb,
                timestep_proj,
                rotary,
                grid,
                rainfusion,
                branch="negative",
                shared_first_block=shared_first_block,
            )
            output = unconditional + guidance_scale * (positive - unconditional)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)

    def _run_blocks(
        self,
        states: torch.Tensor,
        context: torch.Tensor,
        temb: torch.Tensor,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        grid: tuple[int, int, int],
        rainfusion: WanSparseAttention | None,
        *,
        branch: str = "positive",
        shared_first_block: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        live_rows = prod(grid)
        if self.cache_stacks:
            states = self.cache_stacks[branch](
                states,
                context,
                timestep_proj=timestep_proj,
                rotary=rotary,
                live_rows=live_rows,
                rainfusion=rainfusion,
                shared_first_block=shared_first_block,
            )
        else:
            start = 0
            if shared_first_block is not None:
                states, modulation = shared_first_block
                states = self.blocks[0].finish(states, context, modulation)
                start = 1
            for index in range(start, len(self.blocks)):
                block = self.blocks[index]
                block.set_self_attention(live_rows, rainfusion)
                states = block(states, context, timestep_proj, rotary)

        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        states = (self.norm_out(states.float()) * (1 + scale) + shift).to(states.dtype)
        states = self._sp.gather(self.proj_out(states).contiguous())[:, :live_rows]
        states = states.reshape(states.size(0), *grid, *self.config.patch_size, -1)
        return states.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def load_transformer(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    tp: TensorParallel,
    sp: SequenceParallel,
    *,
    laser_attention_enabled: bool = False,
    rainfusion: WanRainFusionConfig | None = None,
) -> WanI2VTransformer:
    config = WanI2VTransformer.load_config(path)
    if (
        config.get("in_channels") != 36
        or config.get("out_channels") != 16
        or config.get("image_dim") != 1280
        or config.get("added_kv_proj_dim") != 5120
        or config.get("num_attention_heads") != 40
        or config.get("attention_head_dim") != 128
        or config.get("num_layers") != 40
        or config.get("text_dim") != 4096
        or config.get("pos_embed_seq_len") is not None
        or tuple(config.get("patch_size", ())) != (1, 2, 2)
    ):
        raise ValueError("Python Wan I2V requires the dense Wan2.1-I2V-14B checkpoint")
    if config["num_attention_heads"] % (tp.size * sp.size) or config["ffn_dim"] % tp.size:
        raise ValueError("Wan attention heads and feed-forward width must be divisible by the TP/SP topology")
    operations = ("wan_layer_norm_modulation", "wan_gated_residual", "wan_rotary_mul")
    if device.type == "npu" and tp.size == 1:
        operations += ("wan_rms_norm",)
    if laser_attention_enabled:
        operations += ("laser_attention",)
    if rainfusion is not None:
        operations += ("wan_rainfusion_attention",)
    prepared = _load_kernel_package().initialize(device="npu", execution_mode="eager", operations=operations)
    norm_modulation = prepared["wan_layer_norm_modulation"].function
    gated_residual = prepared["wan_gated_residual"].function
    rotary = prepared["wan_rotary_mul"].function
    logger.info("Wan RoPE kernel: %s", prepared["wan_rotary_mul"].spec.name)
    logger.info("Wan block kernels: %s", {name: prepared[name].spec.name for name in operations[:2]})
    rms_norm = None
    laser = None
    if "wan_rms_norm" in operations:
        rms_norm = prepared["wan_rms_norm"].function
        logger.info("Wan RMSNorm kernel: %s", prepared["wan_rms_norm"].spec.name)
    if laser_attention_enabled:
        from xllm_kernel.ops.attention.laser import laser_attention

        laser = laser_attention
        logger.info("Wan self-attention kernel: %s", prepared["laser_attention"].spec.name)
    with torch.device("meta"):
        model = WanI2VTransformer.from_config(config)
    model.blocks = torch.nn.ModuleList(WanI2VBlock(block, norm_modulation, gated_residual) for block in model.blocks)
    model._sp = sp
    if rainfusion is not None:
        kernel = prepared["wan_rainfusion_attention"]
        model._rainfusion = partial(kernel.function, sparse_type=rainfusion.sparse_type, sparsity=rainfusion.sparsity)
        model._rainfusion_start_step = rainfusion.start_step
        logger.info("Wan sparse self-attention kernel: %s, config=%s", kernel.spec.name, rainfusion)
    for block in model.blocks:
        for attn in (block.attn1, block.attn2):
            for name in ("to_q", "to_k", "to_v"):
                setattr(attn, name, ParallelLinear(getattr(attn, name), tp))
            attn.to_out[0] = ParallelLinear(attn.to_out[0], tp, row=True)
            attn.norm_q = ParallelRMSNorm(attn.norm_q, tp, rms_norm=rms_norm)
            attn.norm_k = ParallelRMSNorm(attn.norm_k, tp, rms_norm=rms_norm)
            attn.heads //= tp.size
            attn.set_processor(_WanAttentionProcessor(sp, laser, rotary))
        block.attn2.add_k_proj = ParallelLinear(block.attn2.add_k_proj, tp)
        block.attn2.add_v_proj = ParallelLinear(block.attn2.add_v_proj, tp)
        block.attn2.norm_added_k = ParallelRMSNorm(block.attn2.norm_added_k, tp, rms_norm=rms_norm)
        block.ffn.net[0].proj = ParallelLinear(block.ffn.net[0].proj, tp)
        block.ffn.net[2] = ParallelLinear(block.ffn.net[2], tp, row=True)

    def weight_dtype(name: str) -> torch.dtype:
        return torch.float32 if any(part in model._keep_in_fp32_modules for part in name.split(".")) else torch.bfloat16

    load_component_weights(model, shards, device, weight_dtype)
    # Non-persistent RoPE buffers are not checkpoint tensors; materialize them separately.
    model.rope = WanRotaryPosEmbed(
        config["attention_head_dim"], config["patch_size"], model.config.rope_max_seq_len
    ).to(device=device, dtype=torch.float32)
    return model
