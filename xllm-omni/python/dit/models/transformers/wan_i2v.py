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
from diffusers import WanTransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import WanAttention, WanRotaryPosEmbed, WanTransformerBlock
from torch.nn import functional as F

from scripts.logger import logger
from xllm.python import _load_kernel_package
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
    bsnd: bool = False,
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
        if not bsnd:
            query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        output = torch.ops.npu.npu_fusion_attention(
            query,
            key,
            value,
            head_num=heads,
            input_layout="BSND" if bsnd else "BNSD",
            scale=head_dim**-0.5,
            pre_tockens=65535,
            next_tockens=65535,
        )[0]
        if not bsnd:
            output = output.transpose(1, 2)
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
        rotary: _Rotary = _apply_rotary,
        *,
        quantized_qkv: bool = False,
    ) -> None:
        self._sp = sp
        self._laser = laser
        self._rotary = rotary
        self._quantized_qkv_enabled = quantized_qkv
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
            output = _attention(query, projected_condition.text_key, projected_condition.text_value, bsnd=True)
            if projected_condition.image_kv is not None:
                output = output + _attention(query, *projected_condition.image_kv, bsnd=True)
            return attn.to_out[1](attn.to_out[0](output.flatten(-2)))

        async_exchange = self._sp.async_exchange
        shared_quant = self._quantized_qkv_enabled
        if shared_quant:
            from xllm.python.kernels_npu.quantization import dynamic_quant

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
            wait_query = async_exchange(query, True)
            del query
        key = attn.norm_k(project(attn.to_k) if shared_quant else attn.to_k(hidden_states)).unflatten(
            -1, (attn.heads, -1)
        )
        if async_exchange is not None:
            if rotary_emb is not None:
                key = self._rotary(key, rotary_emb)
            query = wait_query()
            del wait_query
            wait_key = async_exchange(key, True)
            del key
        value = (project(attn.to_v) if shared_quant else attn.to_v(hidden_states)).unflatten(-1, (attn.heads, -1))
        if shared_quant:
            del tokens, scale

        if async_exchange is not None:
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
        condition_slot: _ConditionSlot | None = None,
    ) -> torch.Tensor:
        projected_condition = condition_slot.get_or_project(self.attn2, context) if condition_slot is not None else None
        shift, scale, gate = ffn_modulation
        normalized = states
        if self._cross_attn_norm and self._fused_norm:
            normalized = self._norm_modulation(states, self.norm2.weight, self.norm2.bias, self.norm2.eps)
        elif self._cross_attn_norm:
            normalized = self.norm2(states.float()).type_as(states)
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
    if device.type != "npu" or tp.size != 2 or sp.size not in (2, 4):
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
    return all(row[0] for row in rows)


def _supports_mmar(device: torch.device) -> bool:
    _load_kernel_package()
    from xllm_kernel.ops.collectives import has_matmul_all_reduce

    return torch.npu.get_device_name(device).startswith("Ascend910B2") and has_matmul_all_reduce()


class _WanDownMMAR:
    def __init__(self, comm_name: str, sp_size: int) -> None:
        self._comm_name = comm_name
        self._rows = 5 * 30 * 52 // sp_size
        self._selected = False

    def select(self, frames: int, height: int, width: int, *, cache_dit: bool) -> None:
        # Eager single-request execution: all ranks receive the same generation
        # parameters. Refresh the decision even after a supported request.
        self._selected = (frames, height, width) == (17, 480, 832) and not cache_dit

    def __call__(self, states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        if not self._selected:
            return None
        # 5 x 30 x 52 patches / SP; 13824 channels / TP2. Local contract
        # violations must never switch one peer to a different collective.
        if (
            states.shape != (1, self._rows, 6912)
            or weight.shape != (5120, 6912)
            or states.device.type != "npu"
            or states.device != weight.device
            or states.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not states.is_contiguous()
            or not weight.is_contiguous()
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
        ):
            raise RuntimeError("Invalid Wan FFN MMAR operands or execution mode")
        from xllm_kernel.ops.collectives import matmul_all_reduce

        return matmul_all_reduce(states.squeeze(0), weight.t(), self._comm_name).unsqueeze(0)


class WanI2VTransformer(WanTransformer3DModel):
    down_mmar: _WanDownMMAR | None = None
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

    def _embed_patches(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if self._sp.size == 1:
            states = self.patch_embedding(hidden_states)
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
    use_clip: bool,
    tp_comm_name: Callable[[], str] | None = None,
    laser_attention_enabled: bool = False,
    rainfusion: WanRainFusionConfig | None = None,
    w8a8_enabled: bool = False,
    serialized_w8a8_tensors: frozenset[str] = frozenset(),
) -> WanI2VTransformer:
    config = None
    comm_name = ""

    def inspect_transformer() -> tuple[object, bool]:
        nonlocal config, comm_name
        config = WanI2VTransformer.load_config(path)
        if (
            use_clip
            and not w8a8_enabled
            and not serialized_w8a8_tensors
            and not laser_attention_enabled
            and rainfusion is None
            and config.get("ffn_dim") == 13824
            and tp_comm_name is not None
            and _supports_mmar(device)
        ):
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

    enable_mmar = agree_wan_load(device, tp, sp, inspect_transformer)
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
    projections = _BLOCK_PROJECTIONS + _CLIP_PROJECTIONS if use_clip else _BLOCK_PROJECTIONS
    serialized = {name for name in serialized_w8a8_tensors if name.endswith(".weight")}
    if serialized:
        unsupported = serialized.difference(
            f"blocks.{index}.{path}.weight" for index in range(config["num_layers"]) for path in projections
        )
        if unsupported:
            raise ValueError(f"Unsupported Wan2.1 I2V W8A8 projection: {min(unsupported)}")
    operations = ("wan_layer_norm_modulation", "wan_gated_residual", "wan_rotary_mul")
    down_matmul = _WanDownMMAR(comm_name, sp.size) if enable_mmar else None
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
    prepared = _load_kernel_package().initialize(device="npu", execution_mode="eager", operations=operations)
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
        from xllm_kernel.ops.attention.laser import laser_attention

        laser = laser_attention
        logger.info("Wan self-attention kernel: %s", prepared["laser_attention"].spec.name)
    with torch.device("meta"):
        model = WanI2VTransformer.from_config(config)
    model.blocks = torch.nn.ModuleList(
        WanI2VBlock(block, norm_modulation.function, gated_residual, fused_norm=norm_modulation.spec.variant == "fused")
        for block in model.blocks
    )
    model._sp = sp
    model.down_mmar = down_matmul
    if rainfusion is not None:
        kernel = prepared["wan_rainfusion_attention"]
        model._rainfusion = partial(kernel.function, sparse_type=rainfusion.sparse_type, sparsity=rainfusion.sparsity)
        model._rainfusion_start_step = rainfusion.start_step
        logger.info("Wan sparse self-attention kernel: %s, config=%s", kernel.spec.name, rainfusion)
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
    # Non-persistent RoPE buffers are not checkpoint tensors; materialize them separately.
    model.rope = WanRotaryPosEmbed(
        config["attention_head_dim"], config["patch_size"], model.config.rope_max_seq_len
    ).to(device=device, dtype=torch.float32)
    return model
