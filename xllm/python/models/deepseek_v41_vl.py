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

"""Replicated DeepSeek-V4.1 image encoder and projector.

The patch, rotary and projection layouts follow the Apache-2.0 DeepSeek-V4.1
vision implementation in vLLM-Ascend (Copyright contributors to the vLLM project).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import torch
import torch.nn.functional as F
import xllm_kernel
from torch import nn


@dataclass(frozen=True)
class VisionConfig:
    hidden: int
    heads: int
    intermediate: int
    layers: int
    patch: int
    merge: int
    theta: float
    max_image_tokens: int

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> VisionConfig:
        return cls(
            hidden=config["mm_hidden_size"],
            heads=config["mm_num_attention_heads"],
            intermediate=config["mm_intermediate_size"],
            layers=config["mm_num_hidden_layers"],
            patch=config["mm_image_patch_size"],
            merge=config["mm_image_merge_size"],
            theta=config["mm_rope_theta"],
            max_image_tokens=config.get("mm_image_max_tokens", 1024),
        )


def _image_batches(shapes: list[tuple[int, int]], patch_limit: int) -> Iterator[list[tuple[int, int]]]:
    # Bound intermediate activations to one full-size image. Never split an
    # image across batches, since its attention is bidirectional.
    start = 0
    patches = 0
    for i, (h, w) in enumerate(shapes):
        if i > start and patches + h * w > patch_limit:
            yield shapes[start:i]
            start = i
            patches = 0
        patches += h * w
    yield shapes[start:]


def _rotary_table(
    cfg: VisionConfig, shapes: list[tuple[int, int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Restart both spatial axes for every image. Share the FP32 table across layers.
    dim = cfg.hidden // cfg.heads // 2
    frequencies = cfg.theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    axis = torch.arange(max(max(shape) for shape in shapes), device=device, dtype=torch.float32)
    coords = [torch.stack(torch.meshgrid(axis[:h], axis[:w], indexing="ij"), dim=-1).reshape(-1, 2) for h, w in shapes]
    angles = (torch.cat(coords).unsqueeze(-1) * frequencies).reshape(-1, 1, dim)
    cos, sin = angles.cos(), angles.sin()
    if device.type == "npu":
        # The NPU half-rotation kernel expects [1, tokens, 1, head_dim].
        return torch.cat((cos, cos), dim=-1).unsqueeze(0), torch.cat((sin, sin), dim=-1).unsqueeze(0)
    return cos, sin


class _VisionRMSNorm(nn.RMSNorm):
    def __init__(self, hidden: int) -> None:
        super().__init__(hidden, eps=1e-6, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "npu":
            return xllm_kernel.rms_norm(x, self.weight, self.eps)
        return super().forward(x.float()).to(x.dtype)


class VisionAttention(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.hidden // cfg.heads
        self.wqkv = nn.Linear(cfg.hidden, 3 * cfg.hidden, dtype=dtype)
        self.wo = nn.Linear(cfg.hidden, cfg.hidden, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_cu_seq_lens: list[int]) -> torch.Tensor:
        n = x.size(0)
        qkv = self.wqkv(x).reshape(n, 3, self.heads, self.head_dim)
        qk = qkv[:, :2].flatten(1, 2).float()
        v = qkv[:, 2]
        if x.device.type == "npu":
            q, k = xllm_kernel.vision_rotary_mul(qk, cos, sin).to(x.dtype).chunk(2, dim=1)
            out = xllm_kernel.vision_fusion_attention(q, k, v, q_cu_seq_lens=q_cu_seq_lens)
        else:
            left, right = qk.chunk(2, dim=-1)
            q, k = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(x.dtype).chunk(2, dim=1)
            out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            out = out.transpose(0, 1)
        return self.wo(out.reshape(n, -1))


class VisionMLP(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.hidden, 2 * cfg.intermediate, bias=False, dtype=dtype)
        self.w2 = nn.Linear(cfg.intermediate, cfg.hidden, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w1(x)
        if x.device.type == "npu":
            return self.w2(xllm_kernel.silu_and_mul(gate_up))
        gate, up = gate_up.chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class VisionBlock(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.norm1 = _VisionRMSNorm(cfg.hidden)
        self.attn = VisionAttention(cfg, dtype)
        self.norm2 = _VisionRMSNorm(cfg.hidden)
        self.mlp = VisionMLP(cfg, dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_cu_seq_lens: list[int]) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, q_cu_seq_lens)
        return x + self.mlp(self.norm2(x))


class VisionTower(nn.Module):
    def __init__(self, cfg: VisionConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Linear(3 * cfg.patch**2, cfg.hidden, dtype=dtype)
        self.blocks = nn.ModuleList(VisionBlock(cfg, dtype) for _ in range(cfg.layers))
        self.norm = _VisionRMSNorm(cfg.hidden)

    def forward(self, patches: torch.Tensor, shapes: list[tuple[int, int]]) -> tuple[torch.Tensor, ...]:
        x = self.patch_embed.proj(patches.flatten(1).to(self.patch_embed.proj.weight.dtype))
        cos, sin = _rotary_table(self.cfg, shapes, x.device)
        sizes = [h * w for h, w in shapes]
        q_cu_seq_lens = list(accumulate(sizes, initial=0))
        for block in self.blocks:
            x = block(x, cos, sin, q_cu_seq_lens)
        return self.norm(x).split(sizes)


class VisionProjector(nn.Module):
    def __init__(self, cfg: VisionConfig, hidden_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.merge = cfg.merge
        self.w1 = nn.Linear(cfg.hidden * cfg.merge**2, hidden_size, dtype=dtype)
        self.w2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        # The checkpoint packs each merge window in channel, row, column order.
        r = self.merge
        grid = x.reshape(height, width, -1)
        grid = F.pad(grid, (0, 0, 0, -width % r, 0, -height % r))
        rows, cols = grid.size(0) // r, grid.size(1) // r
        merged = grid.reshape(rows, r, cols, r, -1).permute(0, 2, 4, 1, 3).reshape(rows * cols, -1)
        return self.w2(F.gelu(self.w1(merged))).reshape(rows, cols, -1)


class DeepseekV41Vision(nn.Module):
    """Full BF16 checkpoint replica on each target rank, with no collectives."""

    def __init__(self, cfg: VisionConfig, hidden_size: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        # All tensors are loaded from the checkpoint. Avoid initializing a full
        # random copy on the host before placing the replica on this rank.
        with torch.device("meta"):
            self.vision = VisionTower(cfg, dtype)
            self.aligner = VisionProjector(cfg, hidden_size, dtype)
            self.image_start = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
            self.image_end = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
            self.image_newline = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        self.to_empty(device=device)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        shapes = [(h, w) for _, h, w in image_grid_thw.tolist()]
        cfg = self.vision.cfg
        # Only TND attention supports packed, independent image sequences.
        patch_limit = cfg.max_image_tokens * cfg.merge**2 if pixel_values.device.type == "npu" else 0
        batches = list(_image_batches(shapes, patch_limit))
        sizes = [sum(h * w for h, w in batch) for batch in batches]
        spans: list[torch.Tensor] = []
        for patches, batch in zip(pixel_values.split(sizes), batches, strict=True):
            images = self.vision(patches, batch)
            for image, (h, w) in zip(images, batch, strict=True):
                grid = self.aligner(image, h, w)
                newline = self.image_newline.expand(grid.size(0), 1, -1)
                rows = torch.cat((grid, newline), dim=1).flatten(0, 1)
                spans.extend((self.image_start.unsqueeze(0), rows, self.image_end.unsqueeze(0)))
        return torch.cat(spans, dim=0)
