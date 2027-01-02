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

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from importlib.util import find_spec
from math import lcm, prod, sqrt
from typing import TYPE_CHECKING, Any

import torch
import xllm_kernel
from diffusers import MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Attention,
)
from torch import nn
from torch.nn import functional as F
from xllm_kernel.ops.attention.mha import PACKED_ATTENTION, packed_attention

from xllm_omni.python.dit.models.transformers.minimax_h3_vsa import FastH3VSA, VideoGrid
from xllm_omni.python.dit.models.transformers.minimax_h3_weights import (
    MINIMAX_H3_BLOCK_PROJECTIONS,
    MINIMAX_H3_VSA_PROJECTIONS,
    PDDParallelLinear,
    minimax_h3_w8a8_weight_names,
)
from xllm_omni.python.dit.parallel import (
    ParallelLinear,
    SequenceParallel,
    StateDictShard,
    TensorParallel,
    W8A8ParallelLinear,
    load_component_weights,
)

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.rainfusion.backend import MinimaxH3RainfusionRequest

    from xllm_omni.python.dit.pipelines.minimax_h3 import _VideoGeometry

AUDIO_CHANNELS = 2
ROPE_FRAME_SCALE = 5 / 3

_LaserAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]
_PDDBlock = tuple[int, torch.Tensor, torch.Tensor]

# Rows per SP rank. Pure TP keeps the full 64-row aligned sequence.
_TP_FFN_ROWS = range(37760, 131072 + 1, 64)
_TOKEN_SHARDED_FFN_LOCAL_ROWS = {
    (2, 2): (37760 // 2, 63232 // 2),
    (2, 4): (37760 // 4,),
    (4, 1): _TP_FFN_ROWS,
    (4, 2): (37760 // 2,),
    (8, 1): _TP_FFN_ROWS,
}


@dataclass(frozen=True)
class _TokenShardedFFN:
    """Keep the attention residual and both FFN gates on the owning TP token shard."""

    rank: int
    size: int
    comm_name: Callable[[], str]
    gather_tokens: Callable[[torch.Tensor], torch.Tensor]
    sp_local_rows: Sequence[int] = range(8192, 65536 + 1)
    reduce_scatter_mode: str | None = None

    def _quantized_projection(self, states: torch.Tensor, layer: W8A8ParallelLinear, *, gather: bool) -> torch.Tensor:
        from xllm_kernel.ops.collectives import w8a8_matmul_collective
        from xllm_kernel.ops.quantization import dynamic_quant

        tokens, scale = dynamic_quant(states.squeeze(0).contiguous())
        return w8a8_matmul_collective(
            tokens, layer.weight, scale, layer.weight_scale, self.comm_name(), self.size, gather=gather
        ).unsqueeze(0)

    def project_shard(self, states: torch.Tensor, layer: ParallelLinear) -> torch.Tensor:
        from xllm_kernel.ops.collectives import matmul_reduce_scatter

        if isinstance(layer, W8A8ParallelLinear):
            return self._quantized_projection(states, layer, gather=False)
        result = matmul_reduce_scatter(
            states.flatten(0, 1), layer.weight.t(), self.comm_name(), self.size, comm_mode=self.reduce_scatter_mode
        )
        return result.unsqueeze(0)

    def gather_and_project(self, states: torch.Tensor, layer: ParallelLinear) -> torch.Tensor:
        from xllm_kernel.ops.collectives import all_gather_matmul

        if isinstance(layer, W8A8ParallelLinear):
            return self._quantized_projection(states, layer, gather=True)
        result = all_gather_matmul(states.squeeze(0), layer.weight.t(), self.comm_name(), self.size)
        return result.unsqueeze(0)


def _fused_tp_matmul(
    states: torch.Tensor,
    weight: torch.Tensor,
    *,
    get_comm_name: Callable[[], str],
    tp_size: int,
    gather_tokens: Callable[[torch.Tensor], torch.Tensor] | None = None,
    prefer_all_reduce: bool = False,
) -> torch.Tensor | None:
    if states.dtype != torch.bfloat16 or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    tokens = states.numel() // states.size(-1)
    # Matmul-AllReduce pays off at a larger token count than matmul-ReduceScatter.
    min_tokens = 8192 if gather_tokens is None else 4096
    if tokens < min_tokens or tokens > 65536 or tokens % tp_size != 0:
        return None
    expected_input_width = (7168 if gather_tokens is None else 14336) // tp_size
    if weight.shape != (5376, expected_input_width):
        return None

    from xllm_kernel.ops.collectives import matmul_all_reduce, matmul_reduce_scatter

    matrix = states.reshape(tokens, expected_input_width)
    comm_name = get_comm_name()
    if gather_tokens is None or prefer_all_reduce:
        output = matmul_all_reduce(matrix, weight.t(), comm_name)
    else:
        # AIV lowers the communication tail of TP4/TP8 FFN shards on 910B.
        shard = matmul_reduce_scatter(matrix, weight.t(), comm_name, tp_size, comm_mode="aiv" if tp_size > 2 else None)
        output = gather_tokens(shard)
    return output.view(*states.shape[:-1], weight.size(0))


@dataclass(frozen=True)
class PackedLayout:
    positions: torch.Tensor
    tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    timestep_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    num_condition_video_rows: int = 0
    num_condition_audio_rows: int = 0
    text_audio_video_order: bool = False
    reference_segments: tuple[int | VideoGrid, ...] = ()

    @property
    def video_start(self) -> int:
        # Generated video occupies the final contiguous segment of the packed sequence.
        target_video_rows = self.video_indices.numel() - self.num_condition_video_rows
        return self.tags.numel() - target_video_rows


@dataclass(frozen=True)
class PackedConditioning:
    text: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    layout: PackedLayout
    local_start: int
    local_rows: int
    padded_rows: int
    vsa: FastH3VSA | None = None

    def local_indices(self, indices: torch.Tensor) -> torch.Tensor:
        padding = self.padded_rows - self.layout.tags.numel()
        return F.pad(indices, (0, padding)).narrow(0, self.local_start, self.local_rows)


def _local_rows(tensor: torch.Tensor, offset: int, start: int, end: int) -> torch.Tensor:
    return tensor[:, max(0, start - offset) : max(0, end - offset)]


@dataclass(frozen=True)
class ReferenceBlock:
    kind: str
    latent_frames: int = 0
    latent_height: int = 0
    latent_width: int = 0
    audio_latents: int = 0


def video_rope_time_positions(num_frames: int, origin: float, geometry: "_VideoGeometry") -> tuple[torch.Tensor, float]:
    positions = []
    position = origin
    # Keep the reference span independent of origin rounding.
    duration = 0.0
    for frame in range(num_frames):
        positions.append(position)
        span = 1 if frame % geometry.latents_per_clip == 0 else geometry.temporal_ratio
        increment = ROPE_FRAME_SCALE * span
        position += increment
        duration += increment
    return torch.tensor(positions, dtype=torch.float64), duration


def fill_audio_rope_positions(
    positions: torch.Tensor,
    num_latents: int,
    origin: float,
    width_grid: torch.Tensor,
) -> None:
    positions[:, 0] = (origin + torch.arange(num_latents, dtype=torch.float64)).repeat(AUDIO_CHANNELS)
    positions[:, 2] = torch.stack((width_grid[0], width_grid[-1])).repeat_interleave(num_latents)


def build_step_layouts(
    layout: PackedLayout,
    video_times: torch.Tensor,
    step_layouts: tuple[tuple[torch.Tensor, int], ...],
    min_video_timestep: float,
    *,
    target_audio_times: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if layout.timestep_indices is not None:
        return tuple((times, layout.timestep_indices[mode]) for times, mode in step_layouts)

    # Native H3 shares the target clock; Omni retains separate audio times.
    video_times = video_times.to(device="cpu", dtype=torch.float32)
    condition_video = video_times.clamp_min(min_video_timestep) if layout.num_condition_video_rows else video_times
    condition_audio = torch.ones_like(video_times) if layout.num_condition_audio_rows else video_times
    row_kinds = torch.zeros_like(layout.tags)
    row_kinds[layout.video_indices[: layout.num_condition_video_rows]] = 1
    row_kinds[layout.audio_indices[: layout.num_condition_audio_rows]] = 2
    clocks = [video_times, condition_video, condition_audio]
    if target_audio_times is not None:
        row_kinds[layout.audio_indices[layout.num_condition_audio_rows :]] = 3
        clocks.append(target_audio_times.cpu())
    step_timesteps = [torch.unique(values, sorted=True, return_inverse=True) for values in torch.stack(clocks, dim=1)]
    packed_times = torch.cat([times for times, _ in step_timesteps]).to(layout.tags.device)
    times_on_device = packed_times.split([times.numel() for times, _ in step_timesteps])
    indices_by_mode: dict[tuple[int, ...], torch.Tensor] = {}
    result = []
    for times, (_, indices) in zip(times_on_device, step_timesteps, strict=True):
        mode = tuple(indices.tolist())
        if mode not in indices_by_mode:
            indices_by_mode[mode] = row_kinds.new_tensor(mode)[row_kinds]
        result.append((times, indices_by_mode[mode]))
    return tuple(result)


def build_reference_layout(
    prompt_tags: Sequence[int],
    references: Sequence[ReferenceBlock],
    geometry: "_VideoGeometry",
    audio_latents: int,
    device: torch.device,
    *,
    spatial_grid: Callable[[int, int, float, int], torch.Tensor],
) -> PackedLayout:
    def frame_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        area_root = sqrt(height * width)
        height_grid = spatial_grid(height, geometry.patch_height, area_root, geometry.spatial_ratio)
        width_grid = spatial_grid(width, geometry.patch_width, area_root, geometry.spatial_ratio)
        return torch.cartesian_prod(height_grid, width_grid), width_grid

    text_rows = len(prompt_tags)
    target_frame_rows = (geometry.latent_height // geometry.patch_height) * (
        geometry.latent_width // geometry.patch_width
    )
    target_audio_rows = AUDIO_CHANNELS * audio_latents
    reference_video_rows = sum(
        block.latent_frames
        * (block.latent_height // geometry.patch_height)
        * (block.latent_width // geometry.patch_width)
        for block in references
        if block.kind != "audio"
    )
    reference_audio_rows = sum(AUDIO_CHANNELS * block.audio_latents for block in references)
    sequence_length = text_rows + reference_video_rows + reference_audio_rows + target_audio_rows
    sequence_length += geometry.latent_frames * target_frame_rows

    positions = torch.zeros((sequence_length, 3), dtype=torch.float64)
    positions[:text_rows, 0] = torch.arange(text_rows, dtype=torch.float64)
    target_grid, target_width_grid = frame_grid(geometry.latent_height, geometry.latent_width)
    video_blocks = []
    audio_blocks = []
    cursor = text_rows
    rotary_time = float(text_rows)
    segments: list[int | VideoGrid] = []
    for block in references:
        if block.kind == "image":
            frame_rows = (block.latent_height // geometry.patch_height) * (block.latent_width // geometry.patch_width)
            rows = block.latent_frames * frame_rows
            segments.append(rows)
            video_blocks.append(torch.arange(cursor, cursor + rows, dtype=torch.long))
            block_grid, _ = frame_grid(block.latent_height, block.latent_width)
            time, _ = video_rope_time_positions(block.latent_frames, rotary_time, geometry)
            positions[cursor : cursor + rows, 0] = time.repeat_interleave(frame_rows)
            positions[cursor : cursor + rows, 1:] = block_grid.repeat(block.latent_frames, 1)
            cursor += rows
            rotary_time += 1.0
        elif block.kind == "audio":
            rows = AUDIO_CHANNELS * block.audio_latents
            segments.append(rows)
            audio_blocks.append(torch.arange(cursor, cursor + rows, dtype=torch.long))
            fill_audio_rope_positions(
                positions[cursor : cursor + rows], block.audio_latents, rotary_time, target_width_grid
            )
            cursor += rows
            rotary_time += block.audio_latents
        else:
            frame_rows = (block.latent_height // geometry.patch_height) * (block.latent_width // geometry.patch_width)
            block_audio_rows = AUDIO_CHANNELS * block.audio_latents
            video_rows = block.latent_frames * frame_rows
            if block_audio_rows:
                segments.append(block_audio_rows)
                audio_blocks.append(torch.arange(cursor, cursor + block_audio_rows, dtype=torch.long))
            segments.append(
                (
                    block.latent_frames,
                    block.latent_height // geometry.patch_height,
                    block.latent_width // geometry.patch_width,
                )
            )
            video_blocks.append(
                torch.arange(cursor + block_audio_rows, cursor + block_audio_rows + video_rows, dtype=torch.long)
            )
            block_grid, width_grid = frame_grid(block.latent_height, block.latent_width)
            video_start = cursor + block_audio_rows
            fill_audio_rope_positions(positions[cursor:video_start], block.audio_latents, rotary_time, width_grid)
            time, duration = video_rope_time_positions(block.latent_frames, rotary_time, geometry)
            positions[video_start : video_start + video_rows, 0] = time.repeat_interleave(frame_rows)
            positions[video_start : video_start + video_rows, 1:] = block_grid.repeat(block.latent_frames, 1)
            cursor += block_audio_rows + video_rows
            rotary_time += max(float(block.audio_latents), duration)

    audio_start = cursor
    video_start = audio_start + target_audio_rows
    fill_audio_rope_positions(positions[audio_start:video_start], audio_latents, rotary_time, target_width_grid)
    target_time, _ = video_rope_time_positions(geometry.latent_frames, rotary_time, geometry)
    positions[video_start:, 0] = target_time.repeat_interleave(target_frame_rows)
    positions[video_start:, 1:] = target_grid.repeat(geometry.latent_frames, 1)
    video_blocks.append(torch.arange(video_start, sequence_length, dtype=torch.long))
    audio_blocks.append(torch.arange(audio_start, video_start, dtype=torch.long))
    text_indices = torch.arange(text_rows, dtype=torch.long)
    video_indices = torch.cat(video_blocks)
    audio_indices = torch.cat(audio_blocks)

    tags = torch.empty(sequence_length, dtype=torch.long)
    tags[text_indices] = torch.as_tensor(prompt_tags, dtype=torch.long)
    tags[audio_indices] = 2
    tags[video_indices] = 0
    return PackedLayout(
        positions=positions.to(device=device, dtype=torch.float32),
        tags=tags.to(device),
        video_indices=video_indices.to(device),
        audio_indices=audio_indices.to(device),
        text_indices=text_indices.to(device),
        timestep_indices=None,
        num_condition_video_rows=reference_video_rows,
        num_condition_audio_rows=reference_audio_rows,
        reference_segments=tuple(segments),
    )


def _apply_rotary(states: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dims = cos.size(-1)
    first, second = states[..., :rotary_dims].chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    position = states[..., :rotary_dims] * cos[None, :, None] + rotated * sin[None, :, None]
    return torch.cat((position, states[..., rotary_dims:]), dim=-1)


def _tnd_head_groups(query: torch.Tensor, live_rows: int, sp_size: int) -> int:
    rows, heads, head_dim = query.shape[1:]
    if (
        sp_size != 2
        or heads != 14
        or head_dim != 128
        or query.dtype != torch.bfloat16
        or not 24576 <= live_rows <= rows <= 114688
    ):
        return 1
    # At larger lengths, two heads per document recover some layout and scheduling cost.
    if rows >= 81920:
        return heads // 2
    if rows >= 45056:
        return heads
    return 2


def _project_attention(
    attn: MiniMaxH3Attention,
    states: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    sp: SequenceParallel | None = None,
    live_rows: int | None = None,
    laser: _LaserAttention | None = None,
    *,
    fuse_qk: bool = False,
    token_ffn: _TokenShardedFFN | None = None,
    local_input: bool = False,
    vsa: FastH3VSA | None = None,
    rainfusion: "MinimaxH3RainfusionRequest | None" = None,
) -> torch.Tensor:
    fuse_rotary = fuse_qk and rotary is not None and attn.head_dim == 128 and rotary[0].size(-1) == 96

    def _normalize(projected: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        if fuse_rotary:
            from xllm_kernel.ops.positional_encoding import rms_norm_rotary

            return rms_norm_rotary(projected, norm.weight, norm.eps, rotary)
        projected = norm(projected)
        return _apply_rotary(projected, rotary) if rotary is not None else projected

    if all(isinstance(layer, W8A8ParallelLinear) for layer in (attn.to_q, attn.to_k, attn.to_v)):
        from xllm_kernel.ops.quantization import dynamic_quant

        tokens, scale = dynamic_quant(states.flatten(0, 1).contiguous())
        if local_input and token_ffn is not None:
            tokens = token_ffn.gather_tokens(tokens)
            scale = token_ffn.gather_tokens(scale.view(-1, 1)).flatten()

        def project(layer: W8A8ParallelLinear) -> torch.Tensor:
            return layer.project_quantized(tokens, scale, states.dtype, layer.bias).unflatten(0, (states.size(0), -1))
    else:
        if local_input and token_ffn is not None:
            states = token_ffn.gather_tokens(states.squeeze(0)).unsqueeze(0)

        def project(layer: nn.Module) -> torch.Tensor:
            return layer(states)

    query = _normalize(project(attn.to_q).unflatten(-1, (-1, attn.head_dim)), attn.norm_q)
    local_heads = query.size(2)
    head_padding = (-local_heads) % sp.size if sp is not None else 0
    async_exchange = sp.async_exchange if sp is not None else None

    def _exchange(projected: torch.Tensor) -> Callable[[], torch.Tensor]:
        if head_padding:
            projected = F.pad(projected, (0, 0, 0, head_padding))
        if async_exchange is not None:
            return async_exchange(projected, True)
        if sp is not None:
            return lambda: sp.exchange(projected, True)
        return lambda: projected

    # Post each ready projection before computing the next one, so Ulysses
    # communication can overlap the remaining Q/K/V projection kernels.
    query_work = _exchange(query)
    key_work = _exchange(_normalize(project(attn.to_k).unflatten(-1, (-1, attn.head_dim)), attn.norm_k))
    value_work = _exchange(project(attn.to_v).unflatten(-1, (-1, attn.head_dim)))
    query, key, value = query_work(), key_work(), value_work()
    if vsa is not None:
        gate = _exchange(project(attn.to_gate_compress).unflatten(-1, (-1, attn.head_dim)))()
        attended = vsa.attention(query, key, value, gate)
    else:
        attended = _apply_attention(query, key, value, live_rows, sp.size if sp is not None else 1, laser, rainfusion)
    if sp is not None:
        attended = sp.exchange(attended, False)
        if head_padding:
            attended = attended.narrow(2, 0, local_heads).contiguous()
    attended = attended.flatten(-2)
    if token_ffn is not None:
        return token_ffn.project_shard(attended, attn.to_out[0])
    return attn.to_out[0](attended)


def _apply_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    live_rows: int | None,
    sp_size: int,
    laser: _LaserAttention | None,
    rainfusion: "MinimaxH3RainfusionRequest | None",
) -> torch.Tensor:
    rows, heads, head_dim = query.shape[1:]
    if live_rows is None:
        live_rows = rows
    if rainfusion is not None:
        # This branch consumes the same post-Ulysses packed Q/K/V as dense attention.
        attended = rainfusion.attention(query, key, value, live_rows)
    elif query.device.type == "cpu":
        # Padded rows are a separate attention document on Ascend.
        attended = F.scaled_dot_product_attention(
            *(tensor[:, :live_rows].transpose(1, 2) for tensor in (query, key, value))
        ).transpose(1, 2)
        if live_rows != rows:
            attended = F.pad(attended, (0, 0, 0, 0, 0, rows - live_rows))
    elif laser is not None and live_rows >= 2048 and head_dim <= 128:
        # Exclude sequence-parallel padding from the softmax, then restore the
        # full sequence for the reverse all-to-all.
        attended = laser(
            query[:, :live_rows].transpose(1, 2),
            key[:, :live_rows].transpose(1, 2),
            value[:, :live_rows].transpose(1, 2),
            head_dim**-0.5,
        )
        if live_rows != rows:
            attended = F.pad(attended, (0, 0, 0, rows - live_rows))
        # Reverse Ulysses already packs the transposed view for All-to-All.
        attended = attended.transpose(1, 2)
        if sp_size == 1:
            attended = attended.contiguous()
    else:
        # Each group folds disjoint heads into independent TND documents.
        sequence_ends = [live_rows] if live_rows == rows else [live_rows, rows]
        groups = _tnd_head_groups(query, live_rows, sp_size)
        group_heads = heads // groups
        qkv = (query[0], key[0], value[0])
        if groups > 1:
            qkv = tuple(
                tensor.unflatten(1, (groups, group_heads)).transpose(0, 1).reshape(groups * rows, group_heads, head_dim)
                for tensor in qkv
            )
            sequence_ends = [group * rows + end for group in range(groups) for end in sequence_ends]
        attended = packed_attention(*qkv, sequence_ends)
        if groups > 1:
            attended = attended.unflatten(0, (groups, rows)).transpose(0, 1).reshape(rows, heads, head_dim)
        attended = attended.unsqueeze(0)
    return attended


def supports_h3_tp_collectives(device: torch.device, tp_size: int) -> bool:
    if (
        tp_size not in (2, 4, 8)
        or device.type != "npu"
        or not torch.npu.get_device_name(device).startswith("Ascend910B")
    ):
        return False
    from xllm_kernel.ops.collectives import has_matmul_all_reduce, has_matmul_reduce_scatter

    return has_matmul_all_reduce() and has_matmul_reduce_scatter()


def _supports_fused_block(device: torch.device) -> bool:
    if (
        device.type != "npu"
        or not torch.npu.get_device_name(device).startswith("Ascend910B")
        or find_spec("triton") is None
    ):
        return False
    from triton.backends import backends

    return "ascend" in backends


def batch_block_adaln(
    blocks: Sequence[nn.Module], temb: torch.Tensor, tp: TensorParallel
) -> tuple[tuple[torch.Tensor, ...], ...]:
    # Activate in the timestep embedding's FP32 precision before casting to
    # each BF16 projection, matching diffusers' per-block AdaLN order.
    activated = F.silu(temb).to(blocks[0].adaln_proj.linear.weight.dtype)
    local_outputs = []
    for block in blocks:
        linear = block.adaln_proj.linear
        local_outputs.append(F.linear(activated, linear.weight, linear.bias))
    outputs = tp.gather(torch.stack(local_outputs))
    return tuple(
        output.view(-1, 6 * block.adaln_proj.hidden_size).chunk(6, dim=-1)
        for block, output in zip(blocks, outputs, strict=True)
    )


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
    fuse_block: bool = False,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
    rainfusion: "MinimaxH3RainfusionRequest | None" = None,
    layer_index: int = 0,
    local_outputs: range = range(0),
    vsa: FastH3VSA | None = None,
) -> torch.Tensor:
    if adaln_params is None:
        adaln_params = block.adaln_proj(temb)
    shift_attn, scale_attn, gate_attn, shift_ff, scale_ff, gate_ff = adaln_params
    if rainfusion is not None and not rainfusion.policy.includes_layer(layer_index):
        rainfusion = None
    if (
        fuse_block
        and hidden.device.type == "npu"
        and hidden.dtype == torch.bfloat16
        and hidden.size(0) == 1
        and hidden.size(-1) == 5376
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        from xllm_kernel.ops.activation import swiglu
        from xllm_kernel.ops.normalization import indexed_adaln, indexed_gated_residual

        token_ffn = getattr(block, "_token_sharded_ffn", None)
        # Modulation indices still describe the entire SP slice when hidden is TP-sharded.
        tokens = modulation_indices.numel()
        if token_ffn is not None and (tokens % token_ffn.size or tokens not in token_ffn.sp_local_rows):
            token_ffn = None
        local_input = token_ffn is not None and layer_index - 1 in local_outputs
        if local_input:
            rows = hidden.size(1)
            modulation_indices = modulation_indices.narrow(0, token_ffn.rank * rows, rows)
        hidden, attn_input = indexed_adaln(
            hidden, modulation_indices, shift_attn, scale_attn, block.norm1.weight, block.norm1.eps
        )
        attended = _project_attention(
            block.attn,
            attn_input,
            rotary,
            sp,
            live_rows,
            laser,
            fuse_qk=True,
            rainfusion=rainfusion,
            token_ffn=token_ffn,
            local_input=local_input,
            vsa=vsa,
        )
        if token_ffn is not None and not local_input:
            # Reduce-scatter writes consecutive token ranges in TP rank order.
            shard_rows = attended.size(1)
            start = token_ffn.rank * shard_rows
            hidden = hidden.narrow(1, start, shard_rows)
            modulation_indices = modulation_indices.narrow(0, start, shard_rows)
        hidden, ff_input = indexed_adaln(
            hidden,
            modulation_indices,
            shift_ff,
            scale_ff,
            block.norm2.weight,
            block.norm2.eps,
            gate=gate_attn,
            branch=attended,
        )
        activation, dropout, projection = block.ff.net
        if token_ffn is not None:
            activated = swiglu(token_ffn.gather_and_project(ff_input, activation.proj))
            ff_output = token_ffn.project_shard(dropout(activated), projection)
            local = indexed_gated_residual(hidden, modulation_indices, gate_ff, ff_output)
            if layer_index in local_outputs:
                return local
            # Cache-DiT reads the replicated block output at its normal boundaries.
            return token_ffn.gather_tokens(local.squeeze(0)).unsqueeze(0)
        activated = swiglu(activation.proj(ff_input))
        ff_output = projection(dropout(activated))
        return indexed_gated_residual(hidden, modulation_indices, gate_ff, ff_output)

    attn_scale = scale_attn.index_select(0, modulation_indices)
    attn_shift = shift_attn.index_select(0, modulation_indices)
    attn_input = block.norm1(hidden) * (1 + attn_scale) + attn_shift
    attended = _project_attention(block.attn, attn_input, rotary, sp, live_rows, laser, rainfusion=rainfusion, vsa=vsa)
    hidden = hidden + gate_attn.index_select(0, modulation_indices) * attended
    ff_scale = scale_ff.index_select(0, modulation_indices)
    ff_shift = shift_ff.index_select(0, modulation_indices)
    ff_input = block.norm2(hidden) * (1 + ff_scale) + ff_shift
    hidden = hidden + gate_ff.index_select(0, modulation_indices) * block.ff(ff_input)
    return hidden


def _forward_staged_block(block: nn.Module, hidden: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    # Keep the original CPU storage so eviction never copies weights back from the device.
    host = block.state_dict()
    try:
        block.to(hidden.device)
        return _forward_block(block, hidden, **kwargs)
    finally:
        block.load_state_dict(host, assign=True)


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
        return _project_attention(attn, hidden_states, rotary_emb, laser=self._laser)


class _MiniMaxH3Backbone(nn.Module):
    _model_class = MiniMaxH3Transformer3DModel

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
        rainfusion_enabled: bool = False,
        w8a8_enabled: bool = False,
        serialized_w8a8_tensors: frozenset[str] = frozenset(),
        cpu_offload_blocks: int = 0,
        vsa_tile_size: int | None = None,
    ) -> None:
        super().__init__()
        self._tp = tp
        self._sp = sp
        self._laser: _LaserAttention | None = None
        self._fuse_block = _supports_fused_block(device)
        config = self._model_class.load_config(path)
        self._vsa_tile_size = vsa_tile_size
        self._pdd_steps = None
        if vsa_tile_size is not None:
            config = dict(config)
            self._pdd_steps = config.pop("pdd_steps", None)
            if (vsa_tile_size, self._pdd_steps) not in ((64, None), (128, 32)):
                raise ValueError("FastH3 requires V2 tile 64 or Omni tile 128 with 32 PDD heads")
            if laser_attention_enabled or rainfusion_enabled or w8a8_enabled or serialized_w8a8_tensors:
                raise ValueError("FastH3 VSA cannot be combined with Laser, RainFusion or W8A8")
        elif any(name.endswith(".attn.to_gate_compress.weight") for shard in shards for name in shard.keys()):
            # The generic loader ignores extra tensors, and V2 otherwise looks like dense H3.
            raise ValueError("FastH3 gate weights require fastvideo_inference.json")
        with torch.device("meta"):
            model = self._model_class.from_config(config)
        image = isinstance(model, MiniMaxH3ImageTransformer2DModel)
        if cpu_offload_blocks and (
            image
            or vsa_tile_size is not None
            or not 0 < cpu_offload_blocks <= len(model.transformer_blocks)
            or tp.size != 1
            or sp.size != 1
            or w8a8_enabled
            or serialized_w8a8_tensors
        ):
            raise ValueError("Block offload requires a valid layer count and dense single-device H3 video weights")
        self._cpu_offload_blocks = cpu_offload_blocks
        serialized = {name for name in serialized_w8a8_tensors if name.endswith(".weight")}
        if serialized:
            unsupported = serialized - minimax_h3_w8a8_weight_names(len(model.transformer_blocks))
            if unsupported:
                raise ValueError(f"Unsupported MiniMax-H3 W8A8 projection: {min(unsupported)}")
        operations = []
        deterministic = os.getenv("HCCL_DETERMINISTIC") in {"true", "strict"}
        if w8a8_enabled or serialized:
            from xllm_kernel.ops.collectives import has_w8a8_matmul_collectives

            if deterministic or not self._fuse_block or not has_w8a8_matmul_collectives():
                tp_collectives = None
            operations.extend(("dynamic_quant", "quant_matmul", "pack_fractal_nz"))
        if laser_attention_enabled:
            operations.append("laser_attention")
        if rainfusion_enabled:
            operations.extend(("minimax_h3_rainfusion_selector", "minimax_h3_rainfusion_attention"))
        deterministic_tp4 = tp_collectives is not None and tp.size == 4 and sp.size == 1 and deterministic
        # Without SP exchange, RainFusion preserves the dense path's packed token order.
        sharded_ffn = not deterministic and (not rainfusion_enabled or sp.size == 1)
        local_rows = _TOKEN_SHARDED_FFN_LOCAL_ROWS.get((tp.size, sp.size), ()) if sharded_ffn else ()
        if tp_collectives is not None:
            operations.extend(("matmul_all_reduce", "matmul_reduce_scatter"))
            if deterministic_tp4 or local_rows:
                from xllm_kernel.ops.collectives import has_all_gather_matmul

                if has_all_gather_matmul():
                    operations.append("all_gather_matmul")
        if self._fuse_block:
            operations.extend(("indexed_adaln", "indexed_gated_residual", "rms_norm_rotary", "swiglu"))
        kernel_device = "npu" if device.type == "privateuseone" else device.type
        # Repeated standalone loads must request the same set. A general worker already has dense attention.
        if kernel_device == "npu" and (operations or PACKED_ATTENTION.prepared is None):
            operations.append("packed_attention")
        if operations:
            xllm_kernel.initialize(
                device=kernel_device,
                execution_mode="eager",
                operations=tuple(operations),
            )
        if laser_attention_enabled:
            from xllm_kernel.ops.attention.laser import laser_attention

            self._laser = laser_attention
        cfg = model.config
        head_parallel_size = tp.size * sp.size
        padded_split_heads = (
            cfg.num_attention_heads == 56 and cfg.attention_head_dim == 128 and tp.size == 2 and sp.size == 8
        )
        if (
            (cfg.num_attention_heads % head_parallel_size and not padded_split_heads)
            or cfg.in_channels * cfg.patch_size[1] * cfg.patch_size[2] % tp.size
            or (not image and cfg.audio_in_channels % tp.size)
            or tuple(cfg.patch_size[:1]) != (1,)
            or cfg.text_dim != 5120
        ):
            raise ValueError("MiniMax-H3 checkpoint dimensions are incompatible with the parallel topology")

        attention_matmul = ffn_matmul = None
        token_ffn = None
        if tp_collectives is not None:
            comm_name, gather_tokens = tp_collectives
            # Resolve the name on first use, after normal TP operations have initialized HCCL.
            get_comm_name = cache(comm_name)
            attention_matmul = partial(_fused_tp_matmul, get_comm_name=get_comm_name, tp_size=tp.size)
            # The fused AIV reduce-scatter can reorder BF16 contributions on the TP4/SP1 path.
            if "all_gather_matmul" in operations:
                if deterministic_tp4:
                    token_ffn = _TokenShardedFFN(tp.rank, tp.size, get_comm_name, gather_tokens)
                elif cfg.num_attention_heads == 56:
                    token_ffn = _TokenShardedFFN(
                        tp.rank,
                        tp.size,
                        get_comm_name,
                        gather_tokens,
                        sp_local_rows=local_rows,
                        reduce_scatter_mode="aiv",
                    )
            ffn_matmul = partial(
                _fused_tp_matmul,
                get_comm_name=get_comm_name,
                tp_size=tp.size,
                gather_tokens=gather_tokens,
                prefer_all_reduce=deterministic_tp4,
            )
        for index, block in enumerate([*model.transformer_blocks, *model.token_refiner.refiner_blocks]):
            is_transformer_block = index < len(model.transformer_blocks)
            attn = block.attn
            shard_tokens = (
                is_transformer_block
                and token_ffn is not None
                and (cfg.hidden_size, cfg.ffn_dim, attn.head_dim) == (5376, 14336, 128)
                and all(layer.bias is None for layer in (attn.to_out[0], block.ff.net[0].proj, block.ff.net[2]))
            )
            if shard_tokens:
                block._token_sharded_ffn = token_ffn
            projections = MINIMAX_H3_BLOCK_PROJECTIONS
            if is_transformer_block and vsa_tile_size is not None:
                attn.to_gate_compress = nn.Linear(cfg.hidden_size, attn.to_q.out_features, bias=False, device="meta")
                projections = MINIMAX_H3_VSA_PROJECTIONS
            for projection in projections:
                base = block.get_submodule(projection.path)
                weight_name = f"transformer_blocks.{index}.{projection.path}.weight"
                # Keep attention output in BF16 for its fused matmul/reduce-scatter.
                quantize = w8a8_enabled and not (shard_tokens and projection.path == "attn.to_out.0")
                if is_transformer_block and (quantize or weight_name in serialized):
                    linear = W8A8ParallelLinear(
                        base,
                        tp,
                        row=projection.row,
                        packed=projection.packed,
                        use_transposed_weight=shard_tokens and (projection.row or projection.packed),
                        serialized=weight_name in serialized,
                        requires_weight_offset=f"{weight_name}_offset" in serialized_w8a8_tensors,
                    )
                else:
                    row_matmul = None
                    if is_transformer_block and projection.row:
                        row_matmul = attention_matmul if projection.path.startswith("attn.") else ffn_matmul
                    linear = ParallelLinear(
                        base, tp, row=projection.row, packed=projection.packed, row_matmul=row_matmul
                    )
                block.set_submodule(projection.path, linear)
        for block in model.token_refiner.refiner_blocks:
            block.attn.set_processor(_RefinerAttention(self._laser))
        for block in model.transformer_blocks:
            block.adaln_proj.linear = ParallelLinear(block.adaln_proj.linear, tp, gather=True)

        model.time_embedder.linear_1 = ParallelLinear(model.time_embedder.linear_1, tp)
        model.time_embedder.linear_2 = ParallelLinear(model.time_embedder.linear_2, tp, row=True)
        model.norm_out.linear = ParallelLinear(model.norm_out.linear, tp, gather=True)
        cpu_prefixes = tuple(f"transformer_blocks.{i}." for i in range(cpu_offload_blocks))
        if image:
            model.pdd_proj_out = nn.ModuleList(ParallelLinear(head, tp) for head in model.pdd_proj_out)
            # Pure SP replicates the backbone. Stage the 24 GiB of AdaLN weights
            # one block at a time when preparing the fixed six-step schedule.
            if tp.size == 1:
                cpu_prefixes = tuple(f"transformer_blocks.{i}.adaln_proj." for i in range(cfg.num_layers))
        elif self._pdd_steps is not None:
            model.proj_out = PDDParallelLinear(model.proj_out, tp, self._pdd_steps)
            model.audio_proj_out = PDDParallelLinear(model.audio_proj_out, tp, self._pdd_steps)
        else:
            model.proj_out = ParallelLinear(model.proj_out, tp)
            model.audio_proj_out = ParallelLinear(model.audio_proj_out, tp)

        def weight_dtype(name: str) -> torch.dtype:
            fp32 = ("proj_in", "audio_proj_in", "proj_out", "audio_proj_out", "pdd_proj_out", "time_embedder")
            return torch.float32 if name.split(".", 1)[0] in fp32 else torch.bfloat16

        load_component_weights(model, shards, device, weight_dtype, cpu_weight_prefixes=cpu_prefixes)
        # The non-persistent frequency buffer is initialized on CPU, then moved.
        model.rope = type(model.rope)(cfg.rope_freq_dim, cfg.rope_theta).to(device)
        self.model = model
        self.cache_stack: nn.Module | None = None
        if rainfusion_enabled:
            from xllm_kernel.ops.attention.rainfusion.backend import MinimaxH3RainfusionBackend

            MinimaxH3RainfusionBackend().prepare_specialization(device)

    def _batch_block_adaln(self, temb: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], ...]:
        return batch_block_adaln(self.model.transformer_blocks, temb, self._tp)

    def prepare_conditioning(
        self, prompt_embed: torch.Tensor, layout: PackedLayout, *, video_grid: VideoGrid | None = None
    ) -> PackedConditioning:
        return self.pack_conditioning(self.refine_text(prompt_embed), layout, video_grid=video_grid)

    def refine_text(self, prompt_embed: torch.Tensor) -> torch.Tensor:
        return self.model.token_refiner(self.model.context_embedder(prompt_embed.to(torch.bfloat16)))

    def pack_conditioning(
        self, text: torch.Tensor, layout: PackedLayout, *, video_grid: VideoGrid | None = None
    ) -> PackedConditioning:
        vsa = None
        if self._vsa_tile_size is not None:
            if (
                video_grid is None
                or min(video_grid) <= 0
                or prod(video_grid) != layout.tags.numel() - layout.video_start
            ):
                raise ValueError("FastH3 VSA requires the target video patch grid")
            if self.cache_stack is not None:
                raise ValueError("FastH3 VSA does not support Cache-DiT")
            if self._vsa_tile_size == 64 and layout.reference_segments:
                raise ValueError("Multi-region references require FastH3 Omni")
            refs = layout.reference_segments or (layout.num_condition_video_rows,)
            audio_rows = layout.audio_indices.numel() - layout.num_condition_audio_rows
            segments = (layout.text_indices.numel(), *refs, audio_rows, video_grid)
            vsa = FastH3VSA(segments, self._vsa_tile_size, layout.tags.device)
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
            vsa,
        )

    def _pack_hidden(self, video: torch.Tensor, audio: torch.Tensor, conditioning: PackedConditioning) -> torch.Tensor:
        layout = conditioning.layout
        text = conditioning.text
        start = conditioning.local_start
        rows = conditioning.local_rows
        if not layout.text_audio_video_order:
            hidden = text.new_zeros((1, conditioning.padded_rows, text.size(-1)))
            hidden.index_copy_(1, layout.text_indices, text)
            hidden.index_copy_(1, layout.video_indices, self.model.proj_in(video).to(hidden.dtype))
            hidden.index_copy_(1, layout.audio_indices, self.model.audio_proj_in(audio).to(hidden.dtype))
            return hidden.narrow(1, start, rows)

        # Contiguous modalities can be projected locally before the SP exchange.
        end = start + rows
        audio_offset = text.size(1)
        video_offset = audio_offset + audio.size(1)
        parts = [_local_rows(text, 0, start, end)]
        local_audio = _local_rows(audio, audio_offset, start, end)
        local_video = _local_rows(video, video_offset, start, end)
        if local_audio.size(1):
            parts.append(self.model.audio_proj_in(local_audio).to(text.dtype))
        if local_video.size(1):
            parts.append(self.model.proj_in(local_video).to(text.dtype))
        hidden = torch.cat(parts, dim=1)
        if hidden.size(1) < rows:
            hidden = F.pad(hidden, (0, 0, 0, rows - hidden.size(1)))
        return hidden


class MiniMaxH3Denoiser(_MiniMaxH3Backbone):
    def prepare_rainfusion(
        self,
        layout: PackedLayout,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        steps: int,
        *,
        wide: bool = False,
    ) -> tuple["MinimaxH3RainfusionRequest | None", str]:
        from dataclasses import replace

        from xllm_kernel.ops.attention.rainfusion.backend import (
            SPARSE_MIDDLE_STEPS,
            MinimaxH3RainfusionBackend,
        )

        valid_rows = int(layout.tags.numel())
        video_start = int(layout.video_start)
        if steps != 50:
            return None, "unsupported_native_step_count"
        if video_start + grid_t * grid_h * grid_w != valid_rows:
            return None, "unsupported_native_geometry"
        policy = SPARSE_MIDDLE_STEPS
        if wide:
            policy = replace(policy, name="sparse-wide-steps", step_begin=4, step_end=46)
        return MinimaxH3RainfusionBackend().prepare(
            valid_rows,
            video_start,
            grid_t,
            grid_h,
            grid_w,
            policy,
            self.model.proj_in.weight.device,
        )

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        conditioning: PackedConditioning,
        *,
        rainfusion: "MinimaxH3RainfusionRequest | None" = None,
        pdd_block: _PDDBlock | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (self._pdd_steps is None) != (pdd_block is None):
            raise ValueError("A PDD integration block is required only for Omni")
        model = self.model
        layout = conditioning.layout
        hidden = self._pack_hidden(video, audio, conditioning)
        temb = model.time_embedder(model.time_proj(timestep))

        modulation_indices = conditioning.local_indices(timestep_indices * 3 + layout.tags)
        block_kwargs = dict(
            temb=temb,
            modulation_indices=modulation_indices,
            rotary=conditioning.rotary,
            live_rows=layout.tags.numel(),
            fuse_block=self._fuse_block,
        )
        if self.cache_stack is not None:
            hidden = self.cache_stack(hidden, rainfusion=rainfusion, **block_kwargs)
        else:
            adaln_params = (
                self._batch_block_adaln(temb) if self._tp.size > 1 and not torch.compiler.is_compiling() else None
            )
            for layer_index, block in enumerate(model.transformer_blocks):
                forward_block = _forward_staged_block if layer_index < self._cpu_offload_blocks else _forward_block
                hidden = forward_block(
                    block,
                    hidden,
                    sp=self._sp,
                    laser=self._laser,
                    adaln_params=adaln_params[layer_index] if adaln_params is not None else None,
                    rainfusion=rainfusion,
                    layer_index=layer_index,
                    vsa=conditioning.vsa,
                    **block_kwargs,
                )

        return self._project_output(hidden, temb, timestep_indices, conditioning, pdd_block)

    def _project_output(
        self,
        hidden: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
        conditioning: PackedConditioning,
        pdd_block: _PDDBlock | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.model
        layout = conditioning.layout
        local_timesteps = conditioning.local_indices(timestep_indices)
        hidden = model.norm_out(hidden, temb, local_timesteps).float()
        if pdd_block is None:
            video = model.proj_out(hidden)
            audio = model.audio_proj_out(hidden)
        else:
            start, video_weights, audio_weights = pdd_block
            video = model.proj_out(hidden, start, video_weights)
            audio = model.audio_proj_out(hidden, start, audio_weights)
        # Equal-length SP shards retain packed row order, including text and
        # padding. Gather only TP-local predictions, then discard unused rows
        # before gathering the output columns across TP ranks.
        predictions = self._sp.gather(torch.cat((video, audio), dim=-1))
        video, audio = predictions.split((video.size(-1), audio.size(-1)), dim=-1)
        return (
            self._tp.gather(video.index_select(1, layout.video_indices).contiguous()),
            self._tp.gather(audio.index_select(1, layout.audio_indices).contiguous()),
        )


class MiniMaxH3ImageDenoiser(_MiniMaxH3Backbone):
    """Image PDD uses one prediction head per step and a fixed reference time."""

    _model_class = MiniMaxH3ImageTransformer2DModel

    @torch.no_grad()
    def prepare_timesteps(self, timesteps: torch.Tensor, reference_time: float) -> None:
        model = self.model
        if len(model.pdd_proj_out) != timesteps.numel():
            raise ValueError("MiniMax-H3-Image needs one PDD output head per sampling step")
        times = torch.cat((timesteps, timesteps.new_tensor([reference_time])))
        self._temb = model.time_embedder(model.time_proj(times))
        # Each request uses the same six target times and one edit anchor.
        # Retain only their modulation tables after projecting the weights.
        self._modulations = []
        for block in model.transformer_blocks:
            projection = block.adaln_proj.to(times.device)
            self._modulations.append(projection(self._temb))
            block.adaln_proj = None

    def forward(self, image: torch.Tensor, step: int, conditioning: PackedConditioning) -> torch.Tensor:
        model = self.model
        layout = conditioning.layout
        hidden = self._pack_hidden(image, image[:, :0], conditioning)
        indices = torch.full_like(layout.tags, step)
        indices[layout.text_indices.numel() : layout.video_start] = len(model.pdd_proj_out)
        modulation_indices = conditioning.local_indices(indices * 3 + layout.tags)
        for layer, block in enumerate(model.transformer_blocks):
            hidden = _forward_block(
                block,
                hidden,
                temb=self._temb,
                modulation_indices=modulation_indices,
                rotary=conditioning.rotary,
                sp=self._sp,
                live_rows=layout.tags.numel(),
                laser=self._laser,
                fuse_block=self._fuse_block,
                adaln_params=self._modulations[layer],
                layer_index=layer,
            )
        hidden = model.norm_out(hidden, self._temb, conditioning.local_indices(indices))
        prediction = self._sp.gather(model.pdd_proj_out[step](hidden.float()))
        return self._tp.gather(prediction[:, layout.video_start : layout.tags.numel()].contiguous())
