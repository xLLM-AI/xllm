# Copyright 2025-2026 The xLLM Authors.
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

"""GLM-5.3-Flash-VL multimodal model (Python model executor target).

Architecture: GlmOcr-based ViT + GLM-5.3-Flash LLM + lm_head.

This module contains both the vision tower and the VLM composition logic,
mirroring the qwen3_vl.py structure. The LLM backbone is imported from
``glm5_next.py``.

Vision tower (GlmOcr-based):
  - ``VisionPatchEmbed``: 3D-conv patch projection (no bias).
  - ``VisionRotaryEmbedding``: RoPE inv_freq table (half head_dim).
  - ``VisionAttention``: MHA with QK-RMSNorm + RoPE, varlen via cu_seqlens.
  - ``VisionMLP``: gated MLP (gate_proj / up_proj / down_proj).
  - ``VisionBlock``: pre-norm (RMSNorm) transformer block.
  - ``VisionPatchMerger``: proj + LayerNorm + gated MLP, with
    ``context_dim = projection_intermediate_size`` for GLM-5.3-Flash.
  - ``downsample``: Conv2d spatial merge.
  - ``post_layernorm``: RMSNorm after blocks.

Data flow:
  pixel_values + grid_thw → vision_model → image_embeds
  input_ids → embed_tokens → text_embeds
  text_embeds.masked_scatter(image_mask, image_embeds) → inputs_embeds
  inputs_embeds + positions → language_model → hidden → lm_head
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.layers import ColumnParallelLinear, RowParallelLinear
from xllm.python.model_loader import ModelWeightLoader, StateDictLike
from xllm.python.models.base import MultimodalEmbeddings, vision_grid_dimensions, vision_spatial_position_ids
from xllm.python.models.glm5_next import (
    Glm5NextForCausalLM,
    Glm5NextModel,
)

# ---------------------------------------------------------------------------
# Vision config
# ---------------------------------------------------------------------------


@dataclass
class Glm5NextVisionConfig:
    """Configuration for the GLM-5.3-Flash-VL vision tower (GlmOcr-based).

    Field names match the HuggingFace ``GlmOcrVisionConfig`` plus the
    GLM-5.3-Flash-specific ``projection_intermediate_size`` used by the SGLang
    adaptation to override the merger context dimension.

    ``projection_intermediate_size`` defaults to ``None``: when unset, the
    merger context_dim falls back to ``out_hidden_size * in_channels`` (the
    base GlmOcr behavior used by GLM-OCR). When set (GLM-5.3-Flash SGLang
    adaptation), it overrides the merger context_dim.
    """

    depth: int = 24
    hidden_size: int = 1024
    hidden_act: str = "silu"
    attention_bias: bool = True
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 14
    rms_norm_eps: float = 1e-5
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 1536
    intermediate_size: int = 4096
    # GLM-5.3-Flash override: merger context dim. None = fall back to
    # out_hidden_size * in_channels (base GlmOcr / GLM-OCR behavior).
    projection_intermediate_size: Optional[int] = None
    # GLM-5.3-Flash SwiGLU clamp limit. HF's Glm5NextConfig injects this into the
    # vision config from text_config.swiglu_limit (always 10.0 for this
    # checkpoint). Applied to gate/up projections in VisionMLP + VisionPatchMerger.
    swiglu_limit: float = 10.0
    tp_size: int = 1
    tp_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Glm5NextVisionConfig:
        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                value = d.get(k)
                if value not in (None, -1, ""):
                    return value
            return default

        # The C++ ModelArgs default (``PROPERTY(float, swiglu_limit) = 0.0f``,
        # model_args.h) leaks into the flat config dict because the C++ side
        # does not carry the nested ``vision_config.swiglu_limit``. A picked
        # 0/0.0 is therefore the unset default, not a real limit — and a limit
        # of 0 would zero the SwiGLU gate/up (clamp(max=0) kills all positive
        # values), collapsing the whole ViT output to zeros. Fall back to the
        # HF default 10.0 (config.json vision_config.swiglu_limit).
        swiglu_limit = pick("swiglu_limit", "mm_swiglu_limit", default=10.0)
        if not swiglu_limit:
            swiglu_limit = 10.0

        return cls(
            depth=int(pick("mm_num_hidden_layers", "depth", default=24)),
            hidden_size=int(pick("mm_hidden_size", "hidden_size", default=1024)),
            hidden_act=str(pick("mm_hidden_act", "hidden_act", default="silu")),
            # NOTE: only the ``mm_``-prefixed key is honored. The C++ flat
            # config dict carries the TEXT model's ``attention_bias = false``
            # (ModelArgs default), which would silently disable every vision
            # bias (qkv/proj/mlp) even though the checkpoint ships them —
            # shape checks can't catch a missing bias.
            attention_bias=bool(pick("mm_attention_bias", default=True)),
            num_heads=int(pick("mm_num_attention_heads", "num_heads", default=16)),
            in_channels=int(pick("mm_num_channels", "in_channels", "in_chans", default=3)),
            patch_size=int(pick("mm_patch_size", "patch_size", default=14)),
            rms_norm_eps=float(pick("mm_layer_norm_eps", "rms_norm_eps", default=1e-5)),
            spatial_merge_size=int(pick("mm_spatial_merge_size", "spatial_merge_size", default=2)),
            temporal_patch_size=int(pick("mm_temporal_patch_size", "temporal_patch_size", default=2)),
            out_hidden_size=int(pick("mm_projection_dim", "out_hidden_size", default=1536)),
            intermediate_size=int(pick("mm_intermediate_size", "intermediate_size", default=4096)),
            projection_intermediate_size=pick(
                "projection_intermediate_size",
                "context_size",
                "mm_projection_intermediate_size",
                # GLM-5.3-Flash vision projector (config.json
                # vision_config.projection_intermediate_size = 10240). The C++
                # ModelArgs loader should expose it as mm_projection_intermediate_size;
                # 10240 is the fallback so the merger matches the checkpoint when the
                # C++ side hasn't been extended yet.
                default=10240,
            ),
            swiglu_limit=swiglu_limit,
            tp_size=int(parallel_config.get("tp_size", 1)),
            tp_rank=int(parallel_config.get("tp_rank", 0)),
        )


# ---------------------------------------------------------------------------
# Vision building blocks
# ---------------------------------------------------------------------------


class VisionRMSNorm(nn.Module):
    """RMSNorm matching ``GlmOcrRMSNorm`` (upcast to fp32, weight-only)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class VisionPatchEmbed(nn.Module):
    """3D-conv patch embedding (temporal, height, width), no bias."""

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        super().__init__()
        kernel_size = (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size)
        self.proj = nn.Conv3d(cfg.in_channels, cfg.hidden_size, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(dtype=self.proj.weight.dtype)
        patches = hidden_states.view(-1, self.proj.in_channels, *self.proj.kernel_size)
        return cast("torch.Tensor", self.proj(patches)).view(-1, self.proj.out_channels)


class VisionRotaryEmbedding(nn.Module):
    """inv_freq table for the vision RoPE (half head_dim)."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class VisionAttention(nn.Module):
    """MHA with QK-RMSNorm + RoPE, varlen via ``cu_seqlens`` chunking.

    Q/K/V are projected, Q and K get per-head RMSNorm, RoPE is applied, then
    each ``cu_seqlens`` chunk is attended independently (non-causal) and the
    outputs are concatenated. Matches the HF GlmOcr non-flash path.

    TP sharding (mirrors vLLM ``Qwen2VisionAttention``):
      - ``qkv``: :class:`ColumnParallelLinear` (output dim sharded, per-head).
        Each rank owns ``num_heads // tp_size`` heads of ALL THREE of q/k/v, so
        the per-partition output is ``3 * num_heads_local * head_dim``. The
        varlen SDPA runs over the LOCAL heads only.
      - ``proj``: :class:`RowParallelLinear` (input dim sharded, all-reduced).
        Consumes the local-head attention output (``num_heads_local *
        head_dim``) and produces a partial ``dim`` output summed across ranks
        via all-reduce; the post-reduce output is the full ``dim`` so the
        surrounding residual stays replicated (identical on every rank).

    At ``tp_size==1`` ``num_heads_local == num_heads`` and the parallel layers
    skip their collectives, so the path is byte-identical to plain ``nn.Linear``.
    """

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        super().__init__()
        self.head_dim = cfg.hidden_size // cfg.num_heads
        assert cfg.num_heads % cfg.tp_size == 0, (
            f"vision num_heads {cfg.num_heads} not divisible by tp_size {cfg.tp_size}"
        )
        self.num_heads_local = cfg.num_heads // cfg.tp_size
        qkv_out_local = 3 * self.num_heads_local * self.head_dim
        self.qkv = ColumnParallelLinear(
            cfg.hidden_size,
            qkv_out_local,
            cfg.tp_size,
            gather_output=False,
            bias=cfg.attention_bias,
        )
        self.proj = RowParallelLinear(
            self.num_heads_local * self.head_dim,
            cfg.hidden_size,
            cfg.tp_size,
            bias=cfg.attention_bias,
        )
        self.q_norm = VisionRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = VisionRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        split_sizes: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        # Reshape over the LOCAL heads (num_heads_local); the qkv
        # ColumnParallelLinear emits [seq, 3*num_heads_local*head_dim].
        qkv = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads_local, self.head_dim).permute(1, 0, 2, 3)
        query_states, key_states, value_states = qkv.unbind(0)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        # Varlen attention via per-chunk SDPA loop (matches HF
        # transformers.models.glm_ocr bit-identically; the npu_fusion_attention
        # fused path drifted ~0.998 on the full ViT so it is intentionally not
        # used -- see the standalone precision harness in vit_precision/).
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        q_chunks = torch.split(query_states, split_sizes, dim=2)
        k_chunks = torch.split(key_states, split_sizes, dim=2)
        v_chunks = torch.split(value_states, split_sizes, dim=2)

        attn_outputs: list[torch.Tensor] = []
        for q, k, v in zip(q_chunks, k_chunks, v_chunks):
            attn_outputs.append(F.scaled_dot_product_attention(q, k, v).transpose(1, 2))
        attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class VisionMLP(nn.Module):
    """Gated MLP: down_proj(act_fn(gate_proj(x)) * up_proj(x)).

    TP sharding (mirrors vLLM ``Qwen2VisionMLP``): ``gate_proj``/``up_proj``
    are :class:`ColumnParallelLinear` (intermediate dim sharded, each rank owns
    ``intermediate_size // tp_size`` channels); ``down_proj`` is
    :class:`RowParallelLinear` (input dim sharded, all-reduced to the full
    ``hidden_size``). At ``tp_size==1`` the parallel layers hold full weights
    and skip their collectives, so the path is byte-identical to ``nn.Linear``.
    """

    def __init__(self, cfg: Glm5NextVisionConfig, bias: bool = True) -> None:
        super().__init__()
        assert cfg.intermediate_size % cfg.tp_size == 0, (
            f"vision intermediate_size {cfg.intermediate_size} not divisible by tp_size {cfg.tp_size}"
        )
        inter_local = cfg.intermediate_size // cfg.tp_size
        self.gate_proj = ColumnParallelLinear(
            cfg.hidden_size,
            inter_local,
            cfg.tp_size,
            bias=bias,
        )
        self.up_proj = ColumnParallelLinear(
            cfg.hidden_size,
            inter_local,
            cfg.tp_size,
            bias=bias,
        )
        self.down_proj = RowParallelLinear(
            inter_local,
            cfg.hidden_size,
            cfg.tp_size,
            bias=bias,
        )
        if cfg.hidden_act == "silu":
            self.act_fn = F.silu
        elif cfg.hidden_act == "gelu":
            self.act_fn = F.gelu
        elif cfg.hidden_act == "gelu_pytorch_tanh":
            self.act_fn = lambda x: F.gelu(x, approximate="tanh")
        else:
            raise ValueError(f"Unsupported hidden_act: {cfg.hidden_act}")
        # GLM-5.3-Flash SwiGLU clamp (HF Glm5NextVisionMLP): clamp gate/up before
        # the gated multiply. gate is upper-clamped only; up is +/- clamped.
        self.swiglu_limit = cfg.swiglu_limit

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


class VisionBlock(nn.Module):
    """Pre-norm transformer block with RMSNorm: LN -> attn -> residual, LN -> mlp -> residual."""

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        super().__init__()
        self.norm1 = VisionRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm2 = VisionRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = VisionAttention(cfg)
        self.mlp = VisionMLP(cfg, bias=cfg.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        split_sizes: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            split_sizes=split_sizes,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class VisionPatchMerger(nn.Module):
    """Patch merger matching ``GlmOcrVisionPatchMerger``.

    proj -> GELU(LayerNorm(proj(x))) -> down_proj(act_fn(gate_proj(x)) * up_proj(x))

    For GLM-5.3-Flash: ``dim = out_hidden_size``, ``context_dim =
    projection_intermediate_size``, ``bias = False``.

    TP sharding (mirrors vLLM ``Qwen2VisionPatchMerger``): ``proj`` (dim->dim,
    small) and ``post_projection_norm`` stay REPLICATED; ``gate_proj``/
    ``up_proj`` are :class:`ColumnParallelLinear` (context_dim sharded, each
    rank owns ``context_dim // tp_size`` channels); ``down_proj`` is
    :class:`RowParallelLinear` (input dim sharded, all-reduced to the full
    ``dim``). The all-reduced ``down_proj`` output is full-``dim`` so the merger
    output can scatter into the LLM input embeds exactly as the replicated path.
    At ``tp_size==1`` the parallel layers hold full weights and skip their
    collectives, so the path is byte-identical to ``nn.Linear``.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_act: str,
        bias: bool = False,
        tp_size: int = 1,
        swiglu_limit: float = 10.0,
    ) -> None:
        super().__init__()
        assert context_dim % tp_size == 0, f"merger context_dim {context_dim} not divisible by tp_size {tp_size}"
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.post_projection_norm = nn.LayerNorm(dim)
        context_local = context_dim // tp_size
        self.gate_proj = ColumnParallelLinear(dim, context_local, tp_size, bias=bias)
        self.up_proj = ColumnParallelLinear(dim, context_local, tp_size, bias=bias)
        self.down_proj = RowParallelLinear(context_local, dim, tp_size, bias=bias)
        self.act1 = nn.GELU()
        if hidden_act == "silu":
            self.act_fn = F.silu
        elif hidden_act == "gelu":
            self.act_fn = F.gelu
        else:
            raise ValueError(f"Unsupported hidden_act: {hidden_act}")
        # GLM-5.3-Flash SwiGLU clamp (HF Glm5NextVisionPatchMerger).
        self.swiglu_limit = swiglu_limit

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.proj(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(hidden_state))
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


# ---------------------------------------------------------------------------
# Full vision model
# ---------------------------------------------------------------------------


class Glm5NextVisionModel(nn.Module):
    """GLM-5.3-Flash-VL vision tower (GlmOcr-based), checkpoint-compatible with HF."""

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = VisionPatchEmbed(cfg)

        head_dim = cfg.hidden_size // cfg.num_heads
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([VisionBlock(cfg) for _ in range(cfg.depth)])
        projection_size = cfg.projection_intermediate_size
        self.merger = VisionPatchMerger(
            dim=cfg.out_hidden_size,
            context_dim=int(projection_size) if projection_size is not None else cfg.out_hidden_size * cfg.in_channels,
            hidden_act=cfg.hidden_act,
            bias=False,
            tp_size=cfg.tp_size,
            swiglu_limit=cfg.swiglu_limit,
        )
        self.downsample = nn.Conv2d(
            in_channels=cfg.hidden_size,
            out_channels=cfg.out_hidden_size,
            kernel_size=cfg.spatial_merge_size,
            stride=cfg.spatial_merge_size,
        )
        self.post_layernorm = VisionRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vision tower.

        Args:
            hidden_states: ``pixel_values`` reshaped to
                ``(total_patches, in_channels * temporal_patch_size *
                patch_size * patch_size)``.
            grid_thw: ``(num_images, 3)`` T/H/W per image.
        """
        position_ids: list[torch.Tensor] = []
        split_sizes: list[int] = []
        merge = self.cfg.spatial_merge_size
        for frames, height, width in vision_grid_dimensions(grid_thw):
            ids = vision_spatial_position_ids(height, width, merge, grid_thw.device)
            position_ids.append(ids if frames == 1 else ids.repeat(frames, 1))
            split_sizes.extend([height * width] * frames)

        hidden_states = self.patch_embed(hidden_states)
        rotary_emb = self.rotary_pos_emb(torch.cat(position_ids, dim=0))
        emb = torch.cat((rotary_emb, rotary_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                split_sizes=split_sizes,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.post_layernorm(hidden_states)

        # Spatial merge via Conv2d downsample.
        hidden_states = hidden_states.view(-1, merge, merge, hidden_states.shape[-1])
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.cfg.out_hidden_size)

        return cast("torch.Tensor", self.merger(hidden_states))

    # -- weight loading ----------------------------------------------------

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        """Load vision weights through the shared checkpoint loader."""
        loader = ModelWeightLoader(
            self,
            state_dicts,
            self.cfg.tp_size,
            self.cfg.tp_rank,
            src_prefixes=("model.visual.",),
        )

        for name in (
            "patch_embed.proj.weight",
            "patch_embed.proj.bias",
        ):
            loader.copy_replicated(name)

        def copy_qkv(name: str) -> None:
            tensor = loader.get_tensor(name)
            third = tensor.size(0) // 3
            shards = [loader.shard(tensor.narrow(0, index * third, third), dim=0) for index in range(3)]
            loader.copy_in(name, torch.cat(shards, dim=0))

        for index in range(self.cfg.depth):
            block = f"blocks.{index}."
            for name in (
                "norm1.weight",
                "norm2.weight",
                "attn.q_norm.weight",
                "attn.k_norm.weight",
            ):
                loader.copy_replicated(block + name)
            copy_qkv(block + "attn.qkv.weight")
            loader.copy_shard(block + "attn.proj.weight", dim=1)
            loader.copy_shard(block + "mlp.gate_proj.weight", dim=0)
            loader.copy_shard(block + "mlp.up_proj.weight", dim=0)
            loader.copy_shard(block + "mlp.down_proj.weight", dim=1)
            if self.cfg.attention_bias:
                copy_qkv(block + "attn.qkv.bias")
                loader.copy_replicated(block + "attn.proj.bias")
                loader.copy_shard(block + "mlp.gate_proj.bias", dim=0)
                loader.copy_shard(block + "mlp.up_proj.bias", dim=0)
                loader.copy_replicated(block + "mlp.down_proj.bias")

        for name in (
            "post_layernorm.weight",
            "downsample.weight",
            "downsample.bias",
            "merger.proj.weight",
            "merger.post_projection_norm.weight",
            "merger.post_projection_norm.bias",
        ):
            loader.copy_replicated(name)
        loader.copy_shard("merger.gate_proj.weight", dim=0)
        loader.copy_shard("merger.up_proj.weight", dim=0)
        loader.copy_shard("merger.down_proj.weight", dim=1)


# ---------------------------------------------------------------------------
# Top-level conditional generation model
# ---------------------------------------------------------------------------


class Glm5NextVLModel(Glm5NextForCausalLM):
    """GLM-5.3-Flash-VL composition: ViT + LLM + lm_head.

    Wiring (``forward``):
      pixel_values + grid_thw → vision_model → image_embeds
      input_ids → embed_tokens → text_embeds
      text_embeds.masked_scatter(image_mask, image_embeds) → inputs_embeds
      inputs_embeds + positions → language_model → hidden → lm_head

    The ``self.model`` attribute (required by ``PyModelBase``) is set to the
    language model, so the executor's runner calls
    ``language_model(input_ids, positions, input_embedding)``. Vision encoding
    and embedding preparation happen in ``encode`` / ``get_input_embeddings``
    before the runner executes the decoder.
    """

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        # Fall back to nested vision_config/text_config for standalone tests.
        vision_cfg_dict = config.get("vision_config", config)
        text_cfg_dict = config.get("text_config", config)

        vcfg = Glm5NextVisionConfig.from_dict(vision_cfg_dict, parallel_config)

        text_config = config
        if text_cfg_dict is not config:
            text_config = {
                **text_cfg_dict,
                **{
                    key: config[key]
                    for key in (
                        "enable_mega_moe",
                        "mega_moe_context",
                        "mega_moe_ccl_buffer_size",
                        "mega_moe_num_max_tokens_per_rank",
                        "enable_fused_mc2",
                    )
                    if key in config
                },
                "dtype": (
                    config.get("dtype")
                    or config.get("torch_dtype")
                    or text_cfg_dict.get("dtype")
                    or text_cfg_dict.get("torch_dtype")
                ),
            }
        super().__init__(text_config, parallel_config, device)
        tcfg = self.cfg
        dtype = tcfg.dtype

        # Token IDs (flat or nested)
        self.image_token_id = int(config.get("image_token_id", text_cfg_dict.get("image_token_id", 154854)))
        self.vision_model = Glm5NextVisionModel(vcfg).to(device=device, dtype=dtype)

        # Rotation-quantized checkpoints (QuaRot-style) fold a hidden-space
        # orthogonal transform T into every LLM weight (embed/lm_head/linear
        # matrices; norm weights are invariant), leaving the model functionally
        # identical for TEXT but changing the hidden basis. The ViT is NOT
        # rotated, so its image embeddings must be mapped into the rotated
        # basis (image_embeds @ T) before being scattered into the LLM input —
        # without this the LLM receives basis-mismatched image features and
        # hallucinates. The transform ships with the checkpoint itself
        # (optional/quarot.safetensors, key "global_rotation"): its presence
        # declares the checkpoint rotation-quantized. Unrotated checkpoints
        # (bf16) have no such file and skip this.
        _model_dir = config.get("model_path")
        _rot_path = os.path.join(_model_dir, "optional", "quarot.safetensors") if _model_dir else None
        if _rot_path and os.path.exists(_rot_path):
            from safetensors.torch import load_file as _load_sf

            _sd = _load_sf(_rot_path)
            if "global_rotation" not in _sd:
                raise RuntimeError(f"{_rot_path} has no 'global_rotation' key")
            self.hidden_rotation = _sd["global_rotation"].to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Connection logic: ViT → LLM
    # ------------------------------------------------------------------

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 1: vision encode → image_embeds.

        Args:
            pixel_values: ``(total_patches, C*t*p*p)`` flattened patches.
            grid_thw: ``(num_images, 3)`` T/H/W per image.

        Returns:
            ``image_embeds`` of shape ``(total_image_tokens, out_hidden_size)``
            where ``total_image_tokens = sum(grid_thw.prod(-1) // merge**2)``.
        """
        return cast("torch.Tensor", self.vision_model(pixel_values, grid_thw))

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: Optional[torch.Tensor] = None,
        video_embeds: Optional[torch.Tensor] = None,
    ) -> MultimodalEmbeddings:
        """Stage 2: merge text + multimodal embeddings.

        GLM4V placeholder convention: both still images and video frames use
        ``image_token_id`` as the per-patch placeholder — ``video_token_id``
        is only a prompt marker that ``GLM4VPromptProcessor`` expands away into
        ``image_token_id`` frame batches (bounded by begin/end-of-image
        markers + timestamps). So both modalities scatter at the SAME
        ``image_token_id`` positions, concatenated in prompt order (images
        then videos) to match how the placeholders appear left-to-right in
        ``input_ids``. Both ViT outputs are mapped through the QuaRot hidden
        rotation before scattering so they land in the
        rotation-quantized LLM's hidden basis.
        """
        # The runner owns packed token rows; the decoder adds its batch axis.
        input_ids = input_ids.reshape(-1)
        model = cast("Glm5NextModel", self.model)
        inputs_embeds = cast("torch.Tensor", model.embed_tokens(input_ids))

        combined = image_embeds
        if video_embeds is not None:
            combined = video_embeds if combined is None else torch.cat((combined, video_embeds), dim=0)

        if combined is not None:
            mask = input_ids == self.image_token_id
            n_mm_tokens = mask.sum().item()
            expected = combined.shape[0]
            if n_mm_tokens != expected:
                raise ValueError(
                    f"Multimodal features and tokens do not match: "
                    f"token_id={self.image_token_id}, tokens={n_mm_tokens}, "
                    f"features={expected}"
                )
            if self.hidden_rotation is not None:
                # Map the (unrotated) ViT output into the rotation-quantized
                # LLM's hidden basis — see __init__ for the full rationale.
                combined = combined @ self.hidden_rotation
            inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1), combined.to(inputs_embeds.dtype))

        return MultimodalEmbeddings(inputs_embeds)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        """Load ViT + LLM + lm_head weights from checkpoint.

        Checkpoint key layout (GLM-5.3-Flash-VL):
          - ``model.visual.*``      → vision_model
          - ``model.language_model.*`` → model (aliases
            ``model.`` ↔ ``model.language_model.`` so both prefixes load)
          - ``lm_head.*``           → lm_head (or tied to embed_tokens)
        """
        self.vision_model.load_weights(state_dicts)
        super().load_weights(state_dicts)
