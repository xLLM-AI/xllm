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

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import xllm_kernel

from xllm.python import distributed
from xllm.python.layers import ColumnParallelLinear, RowParallelLinear
from xllm.python.models.base import vision_grid_dimensions

if TYPE_CHECKING:
    from xllm.python.model_loader import ScopedWeightLoader
    from xllm.python.models.kimi_k3 import ParallelConfig


@dataclass
class KimiK3VisionConfig:
    text_hidden_size: int
    patch_size: int = 14
    in_channels: int = 3
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 12
    num_hidden_layers: int = 27
    qkv_hidden_size: int = 1536
    init_pos_emb_height: int = 64
    init_pos_emb_width: int = 64
    init_pos_emb_time: int = 4
    patch_embed_proj_bias: bool = False
    attn_bias: bool = False
    linear_bias: bool = False
    merge_kernel_size: tuple[int, int] = (2, 2)
    projector_ln_eps: float = 1e-5

    @classmethod
    def from_dict(cls, config: dict[str, Any], text_hidden_size: int) -> KimiK3VisionConfig:
        if "vision_config" in config:
            raw = config["vision_config"]
        elif "mm_hidden_size" in config and "vt_hidden_size" not in config:
            aliases = {
                "mm_hidden_size": "vt_hidden_size",
                "mm_intermediate_size": "vt_intermediate_size",
                "mm_num_attention_heads": "vt_num_attention_heads",
                "mm_num_hidden_layers": "vt_num_hidden_layers",
                "mm_num_channels": "in_chans",
                "mm_patch_size": "patch_size",
                "mm_init_pos_emb_height": "init_pos_emb_height",
                "mm_init_pos_emb_width": "init_pos_emb_width",
                "mm_init_pos_emb_time": "init_pos_emb_time",
                "mm_projection_dim": "text_hidden_size",
                "mm_projector_type": "mm_projector_type",
                "mm_projector_hidden_act": "projector_hidden_act",
                "mm_layer_norm_eps": "projector_ln_eps",
            }
            raw = {
                field: config[key]
                for key, field in aliases.items()
                if key in config and config[key] not in (None, 0, "")
            }
            merge_size = config.get("mm_spatial_merge_size") or config.get("mm_km_merge_kernel_size")
            if merge_size:
                raw["merge_kernel_size"] = (merge_size, merge_size)
        else:
            raw = config
        if not isinstance(raw, dict):
            raise TypeError("Kimi K3 vision_config must be a dictionary")

        for key, expected in (
            ("activation_func", "gelu_pytorch_tanh"),
            ("norm_type", "rmsnorm"),
            ("mlp_type", "mlp2"),
            ("pos_emb_type", "divided_fixed"),
            ("merge_type", "sd2_tpool"),
            ("mm_projector_type", "patchmergerv2"),
            ("projector_hidden_act", "gelu"),
        ):
            if raw.get(key, expected) != expected:
                raise ValueError(f"Unsupported Kimi K3 vision {key}: {raw[key]}")

        merge_kernel_size = raw.get("merge_kernel_size", cls.merge_kernel_size)
        if not isinstance(merge_kernel_size, Sequence) or isinstance(merge_kernel_size, str):
            raise TypeError("Kimi K3 merge_kernel_size must be a sequence")
        if len(merge_kernel_size) != 2:
            raise ValueError("Kimi K3 merge_kernel_size must contain two values")
        hidden_size = int(raw.get("vt_hidden_size", raw.get("hidden_size", cls.hidden_size)))
        if int(raw.get("text_hidden_size", text_hidden_size)) != text_hidden_size:
            raise ValueError("Kimi K3 projector output must match text hidden size")
        if (projector_dim := raw.get("mm_hidden_size")) is not None and int(projector_dim) != hidden_size:
            raise ValueError("Kimi K3 projector input must match vision hidden size")
        return cls(
            patch_size=int(raw.get("patch_size", cls.patch_size)),
            in_channels=int(raw.get("in_chans", raw.get("in_channels", cls.in_channels))),
            hidden_size=hidden_size,
            intermediate_size=int(raw.get("vt_intermediate_size", raw.get("intermediate_size", cls.intermediate_size))),
            num_attention_heads=int(
                raw.get("vt_num_attention_heads", raw.get("num_attention_heads", cls.num_attention_heads))
            ),
            num_hidden_layers=int(raw.get("vt_num_hidden_layers", raw.get("num_hidden_layers", cls.num_hidden_layers))),
            qkv_hidden_size=int(raw.get("qkv_hidden_size", cls.qkv_hidden_size)),
            init_pos_emb_height=int(raw.get("init_pos_emb_height", cls.init_pos_emb_height)),
            init_pos_emb_width=int(raw.get("init_pos_emb_width", cls.init_pos_emb_width)),
            init_pos_emb_time=int(raw.get("init_pos_emb_time", cls.init_pos_emb_time)),
            patch_embed_proj_bias=bool(raw.get("patch_embed_proj_bias", cls.patch_embed_proj_bias)),
            attn_bias=bool(raw.get("attn_bias", cls.attn_bias)),
            linear_bias=bool(raw.get("linear_bias", cls.linear_bias)),
            merge_kernel_size=(int(merge_kernel_size[0]), int(merge_kernel_size[1])),
            text_hidden_size=text_hidden_size,
            projector_ln_eps=float(raw.get("projector_ln_eps", cls.projector_ln_eps)),
        )

    def __post_init__(self) -> None:
        if self.patch_size <= 0 or self.in_channels <= 0:
            raise ValueError("Kimi K3 patch size and input channels must be positive")
        if self.hidden_size <= 0 or self.hidden_size % 2 != 0:
            raise ValueError("Kimi K3 vision hidden size must be positive and even")
        if self.intermediate_size <= 0 or self.qkv_hidden_size <= 0:
            raise ValueError("Kimi K3 vision projection sizes must be positive")
        if self.num_hidden_layers <= 0:
            raise ValueError("Kimi K3 vision layer count must be positive")
        if min(self.init_pos_emb_height, self.init_pos_emb_width, self.init_pos_emb_time) <= 0:
            raise ValueError("Kimi K3 initial position dimensions must be positive")
        if self.num_attention_heads <= 0 or self.qkv_hidden_size % (4 * self.num_attention_heads):
            raise ValueError("Kimi K3 vision requires positive heads with head dimension divisible by four")
        if any(size <= 0 for size in self.merge_kernel_size):
            raise ValueError("Kimi K3 merge dimensions must be positive")
        if self.projector_ln_eps <= 0:
            raise ValueError("Kimi K3 projector epsilon must be positive")


class KimiK3VisionPosEmbDivided(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.weight = nn.Parameter(
            torch.empty(config.init_pos_emb_height, config.init_pos_emb_width, hidden_size, dtype=dtype, device=device)
        )

        float_options = {"dtype": torch.float32, "device": device}
        omega = torch.arange(hidden_size // 2, **float_options)
        omega = 1.0 / 10000.0 ** (omega / (hidden_size / 2.0))
        positions = torch.arange(config.init_pos_emb_time, **float_options)
        phases = torch.einsum("m,d->md", positions, omega)
        time_weight = torch.cat([phases.sin(), phases.cos()], dim=1)
        self.register_buffer(
            "time_weight",
            time_weight.unsqueeze(1).to(dtype=dtype),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thws: list[list[int]],
    ) -> torch.Tensor:
        base_height, base_width, hidden_size = self.weight.shape
        position_embeddings: list[torch.Tensor] = []
        for time, height, grid_width in grid_thws:
            if height == base_height and grid_width == base_width:
                spatial = self.weight.flatten(0, 1)
            else:
                spatial = (
                    F.interpolate(
                        self.weight.permute(2, 0, 1).unsqueeze(0),
                        size=(height, grid_width),
                        mode="bicubic",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .permute(1, 2, 0)
                    .flatten(0, 1)
                )
            if time > 1:
                spatial = spatial + self.time_weight[:time]
            position_embeddings.append(spatial.reshape(-1, hidden_size))

        positions = position_embeddings[0] if len(position_embeddings) == 1 else torch.cat(position_embeddings)
        return hidden_states + positions.to(hidden_states)


class KimiK3VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            config.in_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=config.patch_embed_proj_bias,
            dtype=dtype,
            device=device,
        )
        self.pos_emb = KimiK3VisionPosEmbDivided(config, dtype, device)

    def forward(
        self,
        pixels: torch.Tensor,
        grid_thws: list[list[int]],
    ) -> torch.Tensor:
        hidden_states = self.proj(pixels.to(self.proj.weight)).flatten(1)
        return self.pos_emb(hidden_states, grid_thws)


class KimiK3VisionMLP(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.fc0 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            1,
            bias=config.linear_bias,
            dtype=dtype,
            device=device,
        )
        self.fc1 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            1,
            bias=config.linear_bias,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.fc0(hidden_states), approximate="tanh")
        return self.fc1(hidden_states)


class KimiK3VisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.norm0 = nn.RMSNorm(config.hidden_size, dtype=dtype, device=device)
        self.norm1 = nn.RMSNorm(config.hidden_size, dtype=dtype, device=device)
        self.mlp = KimiK3VisionMLP(config, dtype, device)
        self.wqkv = ColumnParallelLinear(
            config.hidden_size,
            3 * config.qkv_hidden_size,
            1,
            bias=config.attn_bias,
            dtype=dtype,
            device=device,
        )
        self.wo = RowParallelLinear(
            config.qkv_hidden_size,
            config.hidden_size,
            1,
            bias=config.attn_bias,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_cu_seq_lens: list[int],
        frequencies: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.wqkv(self.norm0(hidden_states)).reshape(hidden_states.shape[0], 3, self.num_heads, -1)
        qk = torch.view_as_complex(qkv[:, :2].float().unflatten(-1, (-1, 2)))
        query, key = torch.view_as_real(qk * frequencies).flatten(-2).to(qkv.dtype).unbind(1)
        attended = xllm_kernel.vision_fusion_attention(query, key, qkv[:, 2], q_cu_seq_lens=q_cu_seq_lens)
        hidden_states = hidden_states + self.wo(attended.flatten(1))
        return hidden_states + self.mlp(self.norm1(hidden_states))


class KimiK3VisionEncoder(nn.Module):
    _frequencies: torch.Tensor | None

    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.head_dim = config.qkv_hidden_size // config.num_attention_heads
        self.register_buffer("_frequencies", None, persistent=False)
        self.blocks = nn.ModuleList(
            [KimiK3VisionEncoderLayer(config, dtype, device) for _ in range(config.num_hidden_layers)]
        )
        self.final_layernorm = nn.RMSNorm(config.hidden_size, dtype=dtype, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grids: list[list[int]],
    ) -> torch.Tensor:
        q_cu_seq_lens = list(itertools.accumulate(map(math.prod, grids), initial=0))
        height = max(grid[1] for grid in grids)
        grid_width = max(grid[2] for grid in grids)
        cached = self._frequencies
        device = hidden_states.device
        if cached is not None and cached.device != device:
            cached = None
        if cached is None or height > cached.shape[0] or grid_width > cached.shape[1]:
            if cached is not None:
                height = max(height, cached.shape[0])
                grid_width = max(grid_width, cached.shape[1])
            positions = torch.arange(max(height, grid_width), dtype=torch.float32, device=device)
            dimensions = torch.arange(0, self.head_dim, 4, dtype=torch.float32, device=device)
            phases = torch.outer(positions, 1.0 / 10000.0 ** (dimensions / self.head_dim))
            axis = torch.view_as_real(torch.polar(torch.ones_like(phases), phases))
            horizontal = axis[:grid_width].expand(height, -1, -1, -1)
            vertical = axis[:height, None].expand(-1, grid_width, -1, -1)
            cached = torch.view_as_complex(torch.stack((horizontal, vertical), dim=-2).flatten(2, 3))
            self._frequencies = cached

        outputs: list[torch.Tensor] = []
        for time, height, grid_width in grids:
            frequencies = cached[:height, :grid_width].reshape(-1, self.head_dim // 2)
            outputs.extend([frequencies] * time)
        frequencies = (outputs[0] if len(outputs) == 1 else torch.cat(outputs))[:, None, None, :]
        for block in self.blocks:
            hidden_states = block(hidden_states, q_cu_seq_lens, frequencies)
        return self.final_layernorm(hidden_states)


class KimiK3VisionTower(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.merge_kernel_size = config.merge_kernel_size
        self.patch_embed = KimiK3VisionPatchEmbed(config, dtype, device)
        self.encoder = KimiK3VisionEncoder(config, dtype, device)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grids: list[list[int]],
    ) -> torch.Tensor:
        hidden = self.encoder(self.patch_embed(pixel_values, grids), grids)
        mh, mw = self.merge_kernel_size
        outputs = []
        offset = 0
        for t, h, w in grids:
            end = offset + t * h * w
            sequence = hidden[offset:end].reshape(t, h // mh, mh, w // mw, mw, hidden.shape[-1])
            pooled = (sequence[0] if t == 1 else sequence.mean(dim=0)).permute(0, 2, 1, 3, 4)
            outputs.append(pooled.reshape(-1, mh * mw, hidden.shape[-1]))
            offset = end
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


class KimiK3MultiModalProjector(nn.Module):
    def __init__(
        self,
        config: KimiK3VisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        input_size = config.hidden_size * math.prod(config.merge_kernel_size)
        self.linear_1 = nn.Linear(
            input_size,
            input_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.linear_2 = nn.Linear(
            input_size,
            config.text_hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.post_norm = nn.RMSNorm(
            config.text_hidden_size,
            eps=config.projector_ln_eps,
            dtype=dtype,
            device=device,
        )
        self.rot_proj: nn.Linear | None = None

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = image_features.flatten(1)
        hidden_states = F.gelu(self.linear_1(hidden_states))
        hidden_states = self.post_norm(self.linear_2(hidden_states))
        if self.rot_proj is not None:
            hidden_states = self.rot_proj(hidden_states)
        return hidden_states


class KimiK3VisionModel(nn.Module):
    def __init__(
        self, config: KimiK3VisionConfig, parallel: ParallelConfig, dtype: torch.dtype, device: torch.device
    ) -> None:
        super().__init__()
        self.config = config
        self.parallel = parallel
        self.vision_tower = KimiK3VisionTower(config, dtype, device)
        self.mm_projector = KimiK3MultiModalProjector(config, dtype, device)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor | list[list[int]],
    ) -> torch.Tensor:
        cfg = self.config
        expected = (cfg.in_channels, cfg.patch_size, cfg.patch_size)
        if pixel_values.shape[1:] != expected:
            raise ValueError(f"Kimi K3 pixels must be pre-patched [tokens, {expected}], got {pixel_values.shape}")
        grids = vision_grid_dimensions(grid_thws)
        mh, mw = cfg.merge_kernel_size
        for t, h, w in grids:
            if not 0 < t <= cfg.init_pos_emb_time or h <= 0 or w <= 0 or h % mh or w % mw:
                raise ValueError(f"Invalid Kimi K3 vision grid {(t, h, w)} for merge kernel {cfg.merge_kernel_size}")
        patches = list(map(math.prod, grids))
        if sum(patches) != pixel_values.shape[0]:
            raise ValueError("Kimi K3 vision grids must cover all input patches")
        if not grids:
            return self.vision_tower.patch_embed.proj.weight.new_empty((0, cfg.text_hidden_size))
        world_size = self.parallel.tp_size
        if world_size == 1:
            return self.mm_projector(self.vision_tower(pixel_values, grids))

        assignments: list[list[int]] = [[] for _ in range(world_size)]
        loads = [0] * world_size
        for index in sorted(range(len(grids)), key=patches.__getitem__, reverse=True):
            rank = min(range(world_size), key=loads.__getitem__)
            assignments[rank].append(index)
            loads[rank] += patches[index]

        lengths = [h * w // (mh * mw) for _, h, w in grids]
        bucket = max(sum(lengths[i] for i in indices) for indices in assignments)
        local = assignments[self.parallel.tp_rank]
        if local:
            images = torch.split(pixel_values, patches)
            batch = torch.cat([images[i] for i in local]) if len(local) > 1 else images[local[0]]
            embeddings = self.vision_tower(batch, [grids[i] for i in local])
            if embeddings.shape[0] < bucket:
                padding = embeddings.new_empty((bucket - embeddings.shape[0], mh * mw, cfg.hidden_size))
                embeddings = torch.cat((embeddings, padding))
        else:
            embeddings = self.vision_tower.patch_embed.proj.weight.new_empty((bucket, mh * mw, cfg.hidden_size))
        gathered = distributed.tp_all_gather(embeddings.contiguous(), dim=0, world_size=world_size)
        outputs = [gathered] * len(grids)
        for rank, indices in enumerate(assignments):
            offset = rank * bucket
            for index in indices:
                end = offset + lengths[index]
                outputs[index] = gathered[offset:end]
                offset = end
        return self.mm_projector(outputs[0] if len(outputs) == 1 else torch.cat(outputs))

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        if self.mm_projector.rot_proj is None and weights.has("mm_projector.rot_proj.weight"):
            reference = self.mm_projector.post_norm.weight
            size = reference.numel()
            self.mm_projector.rot_proj = nn.Linear(
                size, size, bias=False, dtype=reference.dtype, device=reference.device
            )

        for name, parameter in self.named_parameters():
            weights.load_tensor(parameter, name)
