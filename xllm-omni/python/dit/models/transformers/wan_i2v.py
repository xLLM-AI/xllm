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

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Any, NamedTuple

import torch
import xllm_kernel
from diffusers import WanTransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import WanAttention, WanRotaryPosEmbed, WanTransformerBlock
from torch.nn import functional as F
from xllm_kernel.ops.attention.mha import fusion_attention
from xllm_kernel.ops.collectives import has_matmul_all_reduce
from xllm_kernel.ops.positional_encoding import interleaved_rotary_mul

from scripts.logger import logger
from xllm_omni.python.dit.parallel import (
    AsyncExchange,
    ParallelLinear,
    ParallelRMSNorm,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    W8A8ParallelLinear,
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


@dataclass(frozen=True)
class _RainFusionHeadSwap:
    block: int
    grid: tuple[int, int, int]
    heads: tuple[int, int]

    @classmethod
    def select(
        cls, config: WanRainFusionConfig, tp: TensorParallel, sp: SequenceParallel, *, use_clip: bool, quantized: bool
    ) -> "_RainFusionHeadSwap | None":
        if (
            use_clip
            and not quantized
            and tp.size == 1
            and sp.size == 8
            and sp.async_exchange is not None
            and config == WanRainFusionConfig("rf_v3", sparsity=0.8, start_step=12)
        ):
            # At this grid, heads 33 and 34 dominate rank 6. Move head 34 to rank 2.
            return cls(block=38, grid=(61, 45, 80), heads=(14, 34))
        return None


def _swap_heads(tensor: torch.Tensor, pair: tuple[int, int]) -> None:
    # Split the last dimension of folded RoPE [B,T,8,640] or linear [B,T,40,128].
    heads = tensor.unflatten(-1, (-1, 128))
    group_size = heads.size(3)
    left = heads[:, :, pair[0] // group_size, pair[0] % group_size]
    right = heads[:, :, pair[1] // group_size, pair[1] % group_size]
    saved = left.clone()
    left.copy_(right)
    right.copy_(saved)


_BLOCK_PROJECTIONS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)
_CLIP_PROJECTIONS = ("attn2.add_k_proj", "attn2.add_v_proj")
_ROW_PROJECTIONS = {"attn1.to_out.0", "attn2.to_out.0", "ffn.net.2"}


class _WanTimesteps(torch.nn.Module):
    """Compute Wan's frequencies with the same FP32 power and rounding as ComfyUI."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._half = dim // 2

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(self._half, device=timestep.device, dtype=torch.float32)
        phase = torch.outer(timestep.float(), torch.pow(10000, -positions.div(self._half)))
        return torch.cat((phase.cos(), phase.sin()), dim=1)


def _bf16_modulation(states: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    # Round the normalization and 1 + scale before the fused multiply-add.
    normalized = F.layer_norm(states, (states.size(-1),), eps=eps)
    return torch.addcmul(shift, normalized, 1 + scale)


def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    live_rows: int | None = None,
    *,
    laser: _LaserAttention | None = None,
    rainfusion: WanSparseAttention | None = None,
) -> torch.Tensor:
    query_rows, _, head_dim = query.shape[1:]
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
        output = fusion_attention(query, key, value)
    return F.pad(output, (0, 0, 0, 0, 0, padding)) if padding else output


@dataclass(frozen=True)
class _ProjectedCondition:
    text_key: torch.Tensor
    text_value: torch.Tensor
    image_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def project(
        cls, attention: WanAttention, context: torch.Tensor, shared_image: "_ProjectedCondition | None" = None
    ) -> "_ProjectedCondition":
        # Wan2.1 concatenates CLIP image tokens before 512 UMT5 tokens.
        text = context if attention.add_k_proj is None else context[:, -512:]
        heads = (attention.heads, -1)
        text_key = attention.norm_k(attention.to_k(text)).unflatten(-1, heads)
        text_value = attention.to_v(text).unflatten(-1, heads)
        if attention.add_k_proj is None:
            return cls(text_key, text_value)
        if shared_image is not None:
            return cls(text_key, text_value, shared_image.image_kv)
        image = context[:, :-512]
        image_key = attention.norm_added_k(attention.add_k_proj(image)).unflatten(-1, heads)
        image_value = attention.add_v_proj(image).unflatten(-1, heads)
        return cls(text_key, text_value, (image_key, image_value))


class _ConditionSlot(NamedTuple):
    stage: dict[tuple[str, int], _ProjectedCondition]
    branch: str
    index: int

    def get_or_project(self, attention: WanAttention, context: torch.Tensor) -> _ProjectedCondition:
        key = (self.branch, self.index)
        if key not in self.stage:
            # CFG shares the image tokens, but not the prompt.
            self.stage[key] = _ProjectedCondition.project(attention, context, self.stage.get(("positive", self.index)))
        return self.stage[key]


class _WanAttentionProcessor:
    def __init__(
        self,
        sp: SequenceParallel,
        laser: _LaserAttention | None = None,
        rotary: _Rotary = interleaved_rotary_mul,
        *,
        quantized_qkv: bool = False,
    ) -> None:
        self._sp = sp
        self._laser = laser
        self._rotary = rotary
        self._quantized_qkv_enabled = quantized_qkv
        self.head_swap: tuple[int, int] | None = None
        self.live_rows = 0
        self.rainfusion: WanSparseAttention | None = None

    def _overlap_rainfusion(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        async_exchange: AsyncExchange,
    ) -> torch.Tensor:
        # Fold each half into the channel dimension so SP packs the strided
        # rank slices directly and skips the outgoing head transpose.
        heads = query.size(2)
        q0, q1 = query.chunk(2, dim=2)
        k0, k1 = key.chunk(2, dim=2)
        v0, v1 = value.unflatten(2, (self._sp.size, heads)).chunk(2, dim=3)
        first = self._sp.exchange(v0.flatten(3), True).view_as(q0)
        wait_value = async_exchange(v1.flatten(3), True)
        left = _attention(q0, k0, first, self.live_rows, rainfusion=self.rainfusion)
        second = wait_value().view_as(q1)
        wait_left = async_exchange(left.flatten(2).unsqueeze(2), False)
        right = _attention(q1, k1, second, self.live_rows, rainfusion=self.rainfusion)
        left = wait_left()
        right = self._sp.exchange(right.flatten(2).unsqueeze(2), False)
        return torch.cat((left, right), dim=3).view_as(value)

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        projected_condition: _ProjectedCondition | None = None,
    ) -> torch.Tensor:
        if projected_condition is not None or encoder_hidden_states is not None:
            query = attn.norm_q(attn.to_q(hidden_states)).unflatten(-1, (attn.heads, -1))
            if projected_condition is None:
                projected_condition = _ProjectedCondition.project(attn, encoder_hidden_states)
            output = _attention(query, projected_condition.text_key, projected_condition.text_value)
            if projected_condition.image_kv is not None:
                output = output + _attention(query, *projected_condition.image_kv)
            return attn.to_out[1](attn.to_out[0](output.flatten(-2)))

        async_exchange = self._sp.async_exchange
        swap = self.head_swap
        shared_quant = self._quantized_qkv_enabled
        if shared_quant:
            from xllm_kernel.ops.quantization import dynamic_quant

            tokens, scale = dynamic_quant(hidden_states.flatten(0, 1).contiguous())

            def project(layer: W8A8ParallelLinear) -> torch.Tensor:
                result = layer.project_quantized(tokens, scale, hidden_states.dtype, layer.bias)
                return result.unflatten(0, hidden_states.shape[:2])

        query = attn.norm_q(project(attn.to_q) if shared_quant else attn.to_q(hidden_states)).unflatten(
            -1, (attn.heads, -1)
        )
        if async_exchange is not None:
            # Wait after the next projection so only one exchange is in flight.
            if rotary_emb is not None:
                query = self._rotary(query, rotary_emb)
            if swap is not None:
                _swap_heads(query, swap)
            wait_query = async_exchange(query, True)
            del query
        key = attn.norm_k(project(attn.to_k) if shared_quant else attn.to_k(hidden_states)).unflatten(
            -1, (attn.heads, -1)
        )
        if async_exchange is not None:
            if rotary_emb is not None:
                key = self._rotary(key, rotary_emb)
            if swap is not None:
                _swap_heads(key, swap)
            query = wait_query()
            del wait_query
            wait_key = async_exchange(key, True)
            del key
        value = (project(attn.to_v) if shared_quant else attn.to_v(hidden_states)).unflatten(-1, (attn.heads, -1))
        if shared_quant:
            del tokens, scale

        if async_exchange is not None:
            if swap is not None:
                _swap_heads(value, swap)
            key = wait_key()
            del wait_key
        elif rotary_emb is not None:
            query = self._rotary(query, rotary_emb)
            key = self._rotary(key, rotary_emb)
        if async_exchange is None:
            query = self._sp.exchange(query, True)
            key = self._sp.exchange(key, True)
        # RoPE folds the heads for each SP destination into the channel dimension.
        query = query.view(value.size(0), -1, attn.heads // self._sp.size, value.size(-1))
        key = key.view_as(query)
        if async_exchange is not None and self.rainfusion is not None and query.size(2) == 10:
            output = self._overlap_rainfusion(query, key, value, async_exchange)
        else:
            value = self._sp.exchange(value.contiguous(), True)
            output = _attention(query, key, value, self.live_rows, laser=self._laser, rainfusion=self.rainfusion)
            output = self._sp.exchange(output, False)
            if swap is not None:
                _swap_heads(output, swap)
        return attn.to_out[1](attn.to_out[0](output.flatten(-2)))


class WanI2VBlock(torch.nn.Module):
    """Wan I2V block with shared CFG preparation and startup-bound arithmetic."""

    def __init__(
        self,
        block: WanTransformerBlock,
        norm_modulation: _NormModulation,
        gated_residual: _GatedResidual,
        *,
        fused_norm: bool = False,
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
        self._fused_norm = fused_norm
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
        modulation = self.scale_shift_table + timestep_proj.to(self.scale_shift_table.dtype)
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = modulation.chunk(6, dim=1)
        normalized = self._norm_modulation(states, scale, shift, self.norm1.eps)
        attention = self.attn1(normalized, None, None, rotary)
        states = self._gated_residual(states, attention, gate)
        return states, (ffn_shift, ffn_scale, ffn_gate)

    def finish(
        self,
        states: torch.Tensor,
        context: torch.Tensor,
        ffn_modulation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        condition_slot: _ConditionSlot | None = None,
    ) -> torch.Tensor:
        projected_condition = condition_slot.get_or_project(self.attn2, context) if condition_slot is not None else None
        shift, scale, gate = ffn_modulation
        normalized = states
        if self._cross_attn_norm and self._fused_norm:
            normalized = self._norm_modulation(states, self.norm2.weight, self.norm2.bias, self.norm2.eps)
        elif self._cross_attn_norm:
            normalized = self.norm2(states)
        # Keep the BF16 cross-attention residual boundary before norm3.
        if projected_condition is None:
            states = states + self.attn2(normalized, context, None, None)
        else:
            states = states + self.attn2(normalized, projected_condition=projected_condition)
        normalized = self._norm_modulation(states, scale, shift, self.norm3.eps)
        return self._gated_residual(states, self.ffn(normalized), gate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        *,
        condition_slot: _ConditionSlot | None = None,
    ) -> torch.Tensor:
        states, modulation = self.prepare_self_attention(hidden_states, timestep_proj, rotary)
        return self.finish(states, encoder_hidden_states, modulation, condition_slot)


def agree_wan_load(
    device: torch.device, tp: TensorParallel, sp: SequenceParallel, inspect: Callable[[], tuple[object, bool]]
) -> bool:
    # Only the native topology is shared before inspection. Do not gate this
    # exchange on any local model option, environment variable or callback.
    if tp.size <= 1:
        return False
    error = None
    try:
        settings, ready = inspect()
        signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).digest()
        record = [int(ready), *signature]
    except Exception as exc:
        # A checkpoint reader or native probe may fail on just one worker.
        # Report failure to peers before propagating it, never silently opt out.
        error = exc
        record = [-1, *bytes(32)]
    local = torch.tensor([[record]], dtype=torch.float32, device=device)
    # Native TP concatenates the last dimension, SP concatenates dimension 1.
    rows = sp.gather(tp.gather(local)).reshape(tp.size * sp.size, len(record)).tolist()
    if any(row[0] < 0 or row[1:] != rows[0][1:] for row in rows):
        raise RuntimeError("Wan load failed or inconsistent settings across TP/SP ranks") from error
    return device.type == "npu" and all(row[0] for row in rows)


class _WanDownMMAR:
    def __init__(self, comm_name: str, kernel: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]) -> None:
        self._comm_name = comm_name
        self._kernel = kernel

    def __call__(self, states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Never switch collectives locally after the load vote. ParallelLinear adds bias after SUM.
        if states.dtype not in (torch.float16, torch.bfloat16) or states.dtype != weight.dtype:
            raise RuntimeError("Wan FFN MMAR requires matching FP16 or BF16 operands")
        matrix = states.reshape(-1, states.shape[-1]).contiguous()
        result = self._kernel(matrix, weight.contiguous().t(), self._comm_name)
        return result.reshape(*states.shape[:-1], weight.shape[0])


class WanI2VTransformer(WanTransformer3DModel):
    _sp: SequenceParallel
    _comfyui_bf16: bool = False
    _rainfusion: Callable[..., torch.Tensor] | None = None
    _rainfusion_start_step: int = 0
    _rainfusion_head_swap: _RainFusionHeadSwap | None = None
    cache_stacks: dict[str, torch.nn.Module] | None = None

    def _materialize_rope(self, device: torch.device) -> None:
        # Non-persistent RoPE buffers are not checkpoint tensors.
        self.rope = WanRotaryPosEmbed(
            self.config.attention_head_dim, self.config.patch_size, self.config.rope_max_seq_len
        ).to(device=device, dtype=torch.float32)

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

    def _embed_patches(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if self._sp.size == 1:
            states = self.patch_embedding(hidden_states.to(self.patch_embedding.weight.dtype)).to(hidden_states.dtype)
            return states.flatten(2).transpose(1, 2).contiguous(), tuple(states.shape[2:])

        # Wan's (1, 2, 2) patches never span frames. Only boundary frames
        # can contribute tokens to more than one rotary shard.
        batch, _, frames, height, width = hidden_states.shape
        _, patch_height, patch_width = self.config.patch_size
        grid = (frames, height // patch_height, width // patch_width)
        tokens_per_frame = grid[1] * grid[2]
        tokens = prod(grid)
        shard_size = (tokens + self._sp.size - 1) // self._sp.size
        start = self._sp.rank * shard_size
        if start >= tokens:
            return hidden_states.new_zeros((batch, shard_size, self.patch_embedding.out_channels)), grid

        end = min(start + shard_size, tokens)
        first_frame, offset = divmod(start, tokens_per_frame)
        end_frame = (end + tokens_per_frame - 1) // tokens_per_frame
        states = self.patch_embedding(hidden_states[:, :, first_frame:end_frame].contiguous())
        states = states.flatten(2).transpose(1, 2).narrow(1, offset, end - start)
        if states.size(1) < shard_size:
            states = F.pad(states, (0, 0, 0, shard_size - states.size(1)))
        return states.contiguous(), grid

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
        stage_conditions: dict[tuple[str, int], _ProjectedCondition] | None = None,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        rotary = self.prepare_rotary(hidden_states) if rotary_emb is None else rotary_emb
        states, grid = self._embed_patches(hidden_states)
        live_rows = prod(grid)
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
        swap = self._rainfusion_head_swap
        if swap is not None:
            processor = self.blocks[swap.block].attn1.processor
            processor.head_swap = swap.heads if rainfusion is not None and grid == swap.grid else None
        temb, timestep_proj, text, image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
        context = torch.cat((image, text), dim=1) if image is not None else text
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if negative_encoder_hidden_states is None:
            output = self._run_blocks(
                states, context, temb, timestep_proj, rotary, grid, rainfusion, stage_conditions=stage_conditions
            )
        else:
            negative_text = self.condition_embedder.text_embedder(negative_encoder_hidden_states)
            negative_context = torch.cat((image, negative_text), dim=1) if image is not None else negative_text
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
                stage_conditions=stage_conditions,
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
                stage_conditions=stage_conditions,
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
        stage_conditions: dict[tuple[str, int], _ProjectedCondition] | None = None,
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
                **({"stage_conditions": stage_conditions, "branch": branch} if stage_conditions is not None else {}),
            )
        else:
            for index, block in enumerate(self.blocks):
                slot = _ConditionSlot(stage_conditions, branch, index) if stage_conditions is not None else None
                if index == 0 and shared_first_block is not None:
                    states, modulation = shared_first_block
                    states = block.finish(states, context, modulation, slot)
                else:
                    block.set_self_attention(live_rows, rainfusion)
                    states = block(states, context, timestep_proj, rotary, condition_slot=slot)

        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        if self._comfyui_bf16:
            states = _bf16_modulation(states, scale, shift, self.norm_out.eps)
        else:
            states = (self.norm_out(states.float()) * (1 + scale) + shift).to(states.dtype)
        states = self._sp.gather(self.proj_out(states).contiguous())[:, :live_rows]
        states = states.reshape(states.size(0), *grid, *self.config.patch_size, -1)
        return states.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def _load_comfyui_bf16(
    config: dict[str, Any],
    shards: Sequence[StateDictShard],
    device: torch.device,
    sp: SequenceParallel,
    *,
    laser_attention_enabled: bool,
    prepare_laser_attention: bool,
) -> WanI2VTransformer:
    """Bind single-device arithmetic before loading the BF16 checkpoint."""
    operations = ("wan_rotary_mul", "interleaved_rotary_mul", "fusion_attention")
    # Interactive loaders can switch attention per model after the kernel registry freezes.
    if laser_attention_enabled or prepare_laser_attention:
        operations += ("laser_attention",)
    prepared = xllm_kernel.initialize(device="npu", execution_mode="eager", operations=operations)
    rotary = prepared["wan_rotary_mul"].function
    laser = prepared["laser_attention"].function if laser_attention_enabled else None
    with torch.device("meta"):
        model = WanI2VTransformer.from_config(config)
        model._sp = sp
        model._comfyui_bf16 = True
        model.condition_embedder.timesteps_proj = _WanTimesteps(model.config.freq_dim)
        image = model.condition_embedder.image_embedder
        if image is not None:
            image.norm1 = torch.nn.LayerNorm(image.norm1.normalized_shape, eps=image.norm1.eps)
            image.norm2 = torch.nn.LayerNorm(image.norm2.normalized_shape, eps=image.norm2.eps)
        for index, block in enumerate(model.blocks):
            if isinstance(block.norm2, torch.nn.LayerNorm):
                block.norm2 = torch.nn.LayerNorm(block.norm2.normalized_shape, eps=block.norm2.eps)
            # Keep Linear's bias inside the projection and RMSNorm's full batch.
            for attention in (block.attn1, block.attn2):
                attention.set_processor(_WanAttentionProcessor(model._sp, laser, rotary))
            model.blocks[index] = WanI2VBlock(block, _bf16_modulation, torch.addcmul)
    load_component_weights(model, shards, device, lambda name: torch.bfloat16)
    # ComfyUI runs Conv3d in FP32 on weights rounded to checkpoint BF16.
    model.patch_embedding.float()
    model._materialize_rope(device)
    return model


def load_transformer(
    path: str,
    shards: Sequence[StateDictShard],
    device: torch.device,
    tp: TensorParallel,
    sp: SequenceParallel,
    *,
    use_clip: bool,
    tp_comm_name: Callable[[], str] | None = None,
    laser_attention_enabled: bool = False,
    comfyui_bf16: bool = False,
    prepare_laser_attention: bool = False,
    rainfusion: WanRainFusionConfig | None = None,
    w8a8_enabled: bool = False,
    serialized_w8a8_tensors: frozenset[str] = frozenset(),
) -> WanI2VTransformer:
    config = None
    comm_name = ""

    def inspect_transformer() -> tuple[object, bool]:
        nonlocal config, comm_name
        config = WanI2VTransformer.load_config(path)
        # Online W8A8 leaves the down projection unquantized. Serialized weights vary by block.
        has_down = any(
            f"blocks.{index}.ffn.net.2.weight" not in serialized_w8a8_tensors for index in range(config["num_layers"])
        )
        if tp_comm_name is not None and has_down and has_matmul_all_reduce():
            # The pipeline's first gather has already initialized TP on all ranks.
            comm_name = tp_comm_name()
        settings = (
            config,
            use_clip,
            w8a8_enabled,
            sorted(serialized_w8a8_tensors),
            laser_attention_enabled,
            repr(rainfusion),
        )
        return settings, bool(comm_name)

    enable_mmar = device.type == "npu" and agree_wan_load(device, tp, sp, inspect_transformer)
    if config is None:
        config = WanI2VTransformer.load_config(path)
    if (
        config.get("in_channels") != 36
        or config.get("out_channels") != 16
        or config.get("image_dim") != (1280 if use_clip else None)
        or config.get("added_kv_proj_dim") != (5120 if use_clip else None)
        or config.get("num_attention_heads") != 40
        or config.get("attention_head_dim") != 128
        or config.get("num_layers") != 40
        or config.get("text_dim") != 4096
        or config.get("pos_embed_seq_len") is not None
        or tuple(config.get("patch_size", ())) != (1, 2, 2)
    ):
        checkpoint = "Wan2.1-I2V-14B" if use_clip else "Wan2.2-I2V-A14B"
        raise ValueError(f"Expected a {checkpoint} transformer at {path}")
    if config["num_attention_heads"] % (tp.size * sp.size) or config["ffn_dim"] % tp.size:
        raise ValueError("Wan attention heads and feed-forward width must be divisible by the TP/SP topology")
    if comfyui_bf16:
        if tp.size != 1 or sp.size != 1 or w8a8_enabled or serialized_w8a8_tensors or rainfusion:
            raise ValueError("ComfyUI BF16 requires single-device, unquantized Wan with dense attention")
        return _load_comfyui_bf16(
            config,
            shards,
            device,
            sp,
            laser_attention_enabled=laser_attention_enabled,
            prepare_laser_attention=prepare_laser_attention,
        )
    projections = _BLOCK_PROJECTIONS + _CLIP_PROJECTIONS if use_clip else _BLOCK_PROJECTIONS
    serialized = {name for name in serialized_w8a8_tensors if name.endswith(".weight")}
    if serialized:
        unsupported = serialized.difference(
            f"blocks.{index}.{path}.weight" for index in range(config["num_layers"]) for path in projections
        )
        if unsupported:
            raise ValueError(f"Unsupported Wan2.1 I2V W8A8 projection: {min(unsupported)}")
    operations = (
        "wan_layer_norm_modulation",
        "wan_gated_residual",
        "wan_rotary_mul",
        "interleaved_rotary_mul",
        "fusion_attention",
    )
    if enable_mmar:
        operations += ("matmul_all_reduce",)
    if w8a8_enabled or serialized:
        operations += ("dynamic_quant", "quant_matmul")
    if device.type == "npu" and tp.size == 1:
        operations += ("wan_rms_norm",)
    if laser_attention_enabled:
        operations += ("laser_attention",)
    if rainfusion is not None:
        operations += ("wan_rainfusion_attention",)
    prepared = xllm_kernel.initialize(device="npu", execution_mode="eager", operations=operations)
    down_matmul = _WanDownMMAR(comm_name, prepared["matmul_all_reduce"].function) if enable_mmar else None
    norm_modulation = prepared["wan_layer_norm_modulation"]
    gated_residual = prepared["wan_gated_residual"].function
    rotary = prepared["wan_rotary_mul"].function
    if sp.size > 1:
        rotary = partial(rotary, sp_size=sp.size)
    logger.info("Wan RoPE kernel: %s", prepared["wan_rotary_mul"].spec.name)
    logger.info("Wan block kernels: %s", {name: prepared[name].spec.name for name in operations[:2]})
    rms_norm = None
    laser = None
    if "wan_rms_norm" in operations:
        rms_norm = prepared["wan_rms_norm"].function
        logger.info("Wan RMSNorm kernel: %s", prepared["wan_rms_norm"].spec.name)
    if laser_attention_enabled:
        kernel = prepared["laser_attention"]
        laser = kernel.function
        if use_clip and tp.size == 1 and sp.size in (4, 8) and not (w8a8_enabled or serialized):
            from xllm_kernel.ops.attention.laser import wan_laser_attention

            laser = wan_laser_attention(device)
        logger.info("Wan self-attention kernel: %s, wan_packing=%s", kernel.spec.name, laser is not kernel.function)
    with torch.device("meta"):
        model = WanI2VTransformer.from_config(config)
    model.blocks = torch.nn.ModuleList(
        WanI2VBlock(block, norm_modulation.function, gated_residual, fused_norm=norm_modulation.spec.variant == "fused")
        for block in model.blocks
    )
    model._sp = sp
    if rainfusion is not None:
        kernel = prepared["wan_rainfusion_attention"]
        model._rainfusion = partial(kernel.function, sparse_type=rainfusion.sparse_type, sparsity=rainfusion.sparsity)
        model._rainfusion_start_step = rainfusion.start_step
        model._rainfusion_head_swap = _RainFusionHeadSwap.select(
            rainfusion, tp, sp, use_clip=use_clip, quantized=w8a8_enabled or bool(serialized)
        )
        logger.info(
            "Wan sparse self-attention kernel: %s, config=%s, head_swap=%s",
            kernel.spec.name,
            rainfusion,
            model._rainfusion_head_swap,
        )
    for index, block in enumerate(model.blocks):
        for projection in projections:
            base = block.get_submodule(projection)
            weight = f"blocks.{index}.{projection}.weight"
            row = projection in _ROW_PROJECTIONS
            # Keep the FFN down projection in BF16 online; offline precision follows the checkpoint.
            if (w8a8_enabled and projection != "ffn.net.2") or weight in serialized:
                linear = W8A8ParallelLinear(
                    base,
                    tp,
                    row=row,
                    serialized=weight in serialized,
                    requires_weight_offset=f"{weight}_offset" in serialized_w8a8_tensors,
                    use_transposed_weight=True,
                )
            else:
                row_matmul = down_matmul if projection == "ffn.net.2" else None
                linear = ParallelLinear(base, tp, row=row, row_matmul=row_matmul)
            block.set_submodule(projection, linear)
        for attn in (block.attn1, block.attn2):
            attn.norm_q = ParallelRMSNorm(attn.norm_q, tp, rms_norm=rms_norm)
            attn.norm_k = ParallelRMSNorm(attn.norm_k, tp, rms_norm=rms_norm)
            attn.heads //= tp.size
            quantized_qkv = all(isinstance(layer, W8A8ParallelLinear) for layer in (attn.to_q, attn.to_k, attn.to_v))
            attn.set_processor(_WanAttentionProcessor(sp, laser, rotary, quantized_qkv=quantized_qkv))
        if use_clip:
            block.attn2.norm_added_k = ParallelRMSNorm(block.attn2.norm_added_k, tp, rms_norm=rms_norm)

    def weight_dtype(name: str) -> torch.dtype:
        return torch.float32 if any(part in model._keep_in_fp32_modules for part in name.split(".")) else torch.bfloat16

    load_component_weights(model, shards, device, weight_dtype)
    model._materialize_rope(device)
    return model
