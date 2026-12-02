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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from math import lcm

import torch
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3RotaryPosEmbed,
)
from torch import nn
from torch.nn import functional as F

from xllm.python import _load_kernel_package
from xllm.python.dit.parallel import (
    ParallelLinear,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    load_component_weights,
)

_LaserAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]


def _fused_tp_matmul(
    states: torch.Tensor,
    weight: torch.Tensor,
    *,
    get_comm_name: Callable[[], str],
    gather_tokens: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor | None:
    if states.dtype != torch.bfloat16 or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    tokens = states.numel() // states.size(-1)
    # Matmul-AllReduce pays off at a larger token count than matmul-ReduceScatter.
    min_tokens = 8192 if gather_tokens is None else 4096
    if tokens < min_tokens or tokens > 65536 or tokens % 2 != 0:
        return None
    expected_input_width = 3584 if gather_tokens is None else 7168
    if weight.shape != (5376, expected_input_width):
        return None

    from xllm_kernel.ops.collectives import matmul_all_reduce, matmul_reduce_scatter

    matrix = states.reshape(tokens, expected_input_width)
    comm_name = get_comm_name()
    if gather_tokens is None:
        output = matmul_all_reduce(matrix, weight.t(), comm_name)
    else:
        shard = matmul_reduce_scatter(matrix, weight.t(), comm_name, 2, comm_mode=None)
        output = gather_tokens(shard)
    return output.view(*states.shape[:-1], weight.size(0))


@dataclass(frozen=True)
class PackedLayout:
    positions: torch.Tensor
    tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    timestep_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class PackedConditioning:
    text: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    layout: PackedLayout
    local_start: int
    local_rows: int
    padded_rows: int


def _apply_rotary(states: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dims = cos.size(-1)
    first, second = states[..., :rotary_dims].chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    position = states[..., :rotary_dims] * cos[None, :, None] + rotated * sin[None, :, None]
    return torch.cat((position, states[..., rotary_dims:]), dim=-1)


def _dense_attention(
    attn: MiniMaxH3Attention,
    states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    sp: SequenceParallel | None = None,
    live_rows: int | None = None,
    laser: _LaserAttention | None = None,
) -> torch.Tensor:
    query = attn.norm_q(attn.to_q(states).unflatten(-1, (-1, attn.head_dim)))
    key = attn.norm_k(attn.to_k(states).unflatten(-1, (-1, attn.head_dim)))
    value = attn.to_v(states).unflatten(-1, (-1, attn.head_dim))
    if rotary is not None:
        query = _apply_rotary(query, rotary)
        key = _apply_rotary(key, rotary)
    if sp is not None:
        query = sp.exchange(query, True)
        key = sp.exchange(key, True)
        value = sp.exchange(value, True)
    rows, heads, head_dim = query.shape[1:]
    if live_rows is None:
        live_rows = rows
    if laser is not None and live_rows >= 2048 and head_dim <= 128:
        # Exclude sequence-parallel padding from the softmax, then restore the
        # full sequence for the reverse all-to-all.
        attended = laser(
            query[:, :live_rows].transpose(1, 2),
            key[:, :live_rows].transpose(1, 2),
            value[:, :live_rows].transpose(1, 2),
            head_dim**-0.5,
        ).transpose(1, 2)
        if live_rows != rows:
            attended = F.pad(attended, (0, 0, 0, 0, 0, rows - live_rows))
        attended = attended.contiguous()
    else:
        # Padding is a separate document in the packed dense NPU attention.
        sequence_ends = [live_rows] if live_rows == rows else [live_rows, rows]
        attended, _ = torch.ops.npu.npu_fused_infer_attention_score(
            query[0].contiguous(),
            key[0].contiguous(),
            value[0].contiguous(),
            actual_seq_lengths=sequence_ends,
            actual_seq_lengths_kv=sequence_ends,
            num_heads=heads,
            num_key_value_heads=heads,
            scale=head_dim**-0.5,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            input_layout="TND",
        )
        attended = attended.unsqueeze(0)
    if sp is not None:
        attended = sp.exchange(attended, False)
    return attn.to_out[0](attended.flatten(-2))


def _forward_block(
    block: nn.Module,
    hidden: torch.Tensor,
    *,
    temb: torch.Tensor,
    modulation_indices: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    sp: SequenceParallel,
    live_rows: int,
    laser: _LaserAttention | None,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    if adaln_params is None:
        adaln_params = block.adaln_proj(temb)
    shift_attn, scale_attn, gate_attn, shift_ff, scale_ff, gate_ff = adaln_params
    attn_scale = scale_attn.index_select(0, modulation_indices)
    attn_shift = shift_attn.index_select(0, modulation_indices)
    attn_input = block.norm1(hidden) * (1 + attn_scale) + attn_shift
    attended = _dense_attention(block.attn, attn_input, rotary, sp, live_rows, laser)
    hidden = hidden + gate_attn.index_select(0, modulation_indices) * attended
    ff_scale = scale_ff.index_select(0, modulation_indices)
    ff_shift = shift_ff.index_select(0, modulation_indices)
    ff_input = block.norm2(hidden) * (1 + ff_scale) + ff_shift
    hidden = hidden + gate_ff.index_select(0, modulation_indices) * block.ff(ff_input)
    return hidden


class _RefinerAttention:
    def __init__(self, laser: _LaserAttention | None) -> None:
        self._laser = laser

    def __call__(
        self,
        attn: MiniMaxH3Attention,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _dense_attention(attn, hidden_states, rotary_emb, laser=self._laser)


class MiniMaxH3Denoiser(nn.Module):
    def __init__(
        self,
        path: str,
        shards: Sequence[StateDictShard],
        device: torch.device,
        tp: TensorParallel,
        sp: SequenceParallel,
        *,
        laser_attention_enabled: bool = False,
        tp_collectives: tuple[Callable[[], str], Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> None:
        super().__init__()
        self._tp = tp
        self._sp = sp
        self._laser: _LaserAttention | None = None
        operations = ("laser_attention",) if laser_attention_enabled else ()
        if tp_collectives is not None:
            operations += ("matmul_all_reduce", "matmul_reduce_scatter")
        if operations:
            _load_kernel_package().initialize(device=device.type, execution_mode="eager", operations=operations)
        if laser_attention_enabled:
            from xllm_kernel.ops.attention.laser import laser_attention

            self._laser = laser_attention
        config = MiniMaxH3Transformer3DModel.load_config(path)
        with torch.device("meta"):
            model = MiniMaxH3Transformer3DModel.from_config(config)
        cfg = model.config
        if (
            cfg.num_attention_heads % (tp.size * sp.size)
            or cfg.in_channels * cfg.patch_size[1] * cfg.patch_size[2] % tp.size
            or cfg.audio_in_channels % tp.size
            or tuple(cfg.patch_size[:1]) != (1,)
            or cfg.text_dim != 5120
        ):
            raise ValueError("MiniMax-H3 checkpoint dimensions are incompatible with the T2VA topology")

        attention_matmul = ffn_matmul = None
        if tp_collectives is not None:
            comm_name, gather_tokens = tp_collectives
            # Resolve the name on first use, after normal TP operations have initialized HCCL.
            get_comm_name = cache(comm_name)
            attention_matmul = partial(_fused_tp_matmul, get_comm_name=get_comm_name)
            ffn_matmul = partial(_fused_tp_matmul, get_comm_name=get_comm_name, gather_tokens=gather_tokens)
        for index, block in enumerate([*model.transformer_blocks, *model.token_refiner.refiner_blocks]):
            is_transformer_block = index < len(model.transformer_blocks)
            attn = block.attn
            attn.to_q = ParallelLinear(attn.to_q, tp)
            attn.to_k = ParallelLinear(attn.to_k, tp)
            attn.to_v = ParallelLinear(attn.to_v, tp)
            attn.to_out[0] = ParallelLinear(
                attn.to_out[0], tp, row=True, row_matmul=attention_matmul if is_transformer_block else None
            )
            block.ff.net[0].proj = ParallelLinear(block.ff.net[0].proj, tp, packed=True)
            block.ff.net[2] = ParallelLinear(
                block.ff.net[2], tp, row=True, row_matmul=ffn_matmul if is_transformer_block else None
            )
        for block in model.token_refiner.refiner_blocks:
            block.attn.set_processor(_RefinerAttention(self._laser))
        for block in model.transformer_blocks:
            block.adaln_proj.linear = ParallelLinear(block.adaln_proj.linear, tp, gather=True)

        model.time_embedder.linear_1 = ParallelLinear(model.time_embedder.linear_1, tp)
        model.time_embedder.linear_2 = ParallelLinear(model.time_embedder.linear_2, tp, row=True)
        model.norm_out.linear = ParallelLinear(model.norm_out.linear, tp, gather=True)
        model.proj_out = ParallelLinear(model.proj_out, tp)
        model.audio_proj_out = ParallelLinear(model.audio_proj_out, tp)

        def weight_dtype(name: str) -> torch.dtype:
            fp32 = ("proj_in", "audio_proj_in", "proj_out", "audio_proj_out", "time_embedder")
            return torch.float32 if name.split(".", 1)[0] in fp32 else torch.bfloat16

        load_component_weights(model, shards, device, weight_dtype)
        # The non-persistent frequency buffer is initialized on CPU, then moved.
        model.rope = MiniMaxH3RotaryPosEmbed(cfg.rope_freq_dim, cfg.rope_theta).to(device)
        self.model = model
        self.cache_stack: nn.Module | None = None

    def _batch_block_adaln(self, temb: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], ...]:
        # Activate in the timestep embedding's FP32 precision before casting to
        # each BF16 projection, matching diffusers' per-block AdaLN order.
        activated = F.silu(temb)
        local_outputs = []
        for block in self.model.transformer_blocks:
            linear = block.adaln_proj.linear
            local_outputs.append(F.linear(activated.to(linear.weight.dtype), linear.weight, linear.bias))
        outputs = self._tp.gather(torch.stack(local_outputs))
        return tuple(
            output.view(-1, 6 * block.adaln_proj.hidden_size).chunk(6, dim=-1)
            for block, output in zip(self.model.transformer_blocks, outputs)
        )

    def prepare_conditioning(self, prompt_embed: torch.Tensor, layout: PackedLayout) -> PackedConditioning:
        text = self.model.token_refiner(self.model.context_embedder(prompt_embed.to(torch.bfloat16)))
        alignment = lcm(64, self._sp.size)
        rows = layout.tags.numel()
        padded_rows = rows + (-rows) % alignment
        local_rows = padded_rows // self._sp.size
        local_start = self._sp.rank * local_rows
        positions = F.pad(layout.positions, (0, 0, 0, padded_rows - rows))
        positions = positions.narrow(0, local_start, local_rows)
        cos, sin = self.model.rope(positions)
        return PackedConditioning(
            text,
            (cos.to(torch.bfloat16), sin.to(torch.bfloat16)),
            layout,
            local_start,
            local_rows,
            padded_rows,
        )

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        conditioning: PackedConditioning,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.model
        layout = conditioning.layout
        hidden = conditioning.text.new_zeros((1, conditioning.padded_rows, conditioning.text.size(-1)))
        hidden.index_copy_(1, layout.text_indices, conditioning.text)
        hidden.index_copy_(1, layout.video_indices, model.proj_in(video).to(hidden.dtype))
        hidden.index_copy_(1, layout.audio_indices, model.audio_proj_in(audio).to(hidden.dtype))
        hidden = hidden.narrow(1, conditioning.local_start, conditioning.local_rows)
        temb = model.time_embedder(model.time_proj(timestep))

        padding = conditioning.padded_rows - layout.tags.numel()
        modulation_indices = F.pad(timestep_indices * 3 + layout.tags, (0, padding))
        modulation_indices = modulation_indices.narrow(0, conditioning.local_start, conditioning.local_rows)
        block_kwargs = dict(
            temb=temb,
            modulation_indices=modulation_indices,
            rotary=conditioning.rotary,
            live_rows=layout.tags.numel(),
        )
        if self.cache_stack is not None:
            hidden = self.cache_stack(hidden, **block_kwargs)
        else:
            # The pipeline requires resident eager weights. Keep precomputation
            # outside the cache path so skipped blocks do no extra projection.
            adaln_params = (
                self._batch_block_adaln(temb) if self._tp.size > 1 and not torch.compiler.is_compiling() else None
            )
            for index, block in enumerate(model.transformer_blocks):
                hidden = _forward_block(
                    block,
                    hidden,
                    sp=self._sp,
                    laser=self._laser,
                    adaln_params=adaln_params[index] if adaln_params is not None else None,
                    **block_kwargs,
                )

        return self._project_output(hidden, temb, timestep_indices, conditioning)

    def _project_output(
        self,
        hidden: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        conditioning: PackedConditioning,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.model
        layout = conditioning.layout
        padding = conditioning.padded_rows - layout.tags.numel()
        local_timesteps = F.pad(timestep_indices, (0, padding)).narrow(
            0, conditioning.local_start, conditioning.local_rows
        )
        hidden = model.norm_out(hidden, temb, local_timesteps).float()
        video = model.proj_out(hidden)
        audio = model.audio_proj_out(hidden)
        # Equal-length SP shards retain packed row order, including text and
        # padding. Gather only TP-local predictions, then discard unused rows
        # before gathering the output columns across TP ranks.
        predictions = self._sp.gather(torch.cat((video, audio), dim=-1))
        video, audio = predictions.split((video.size(-1), audio.size(-1)), dim=-1)
        return (
            self._tp.gather(video.index_select(1, layout.video_indices).contiguous()),
            self._tp.gather(audio.index_select(1, layout.audio_indices).contiguous()),
        )
