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

"""NEOX-style rotary embedding cache in the layout the fused
``xllm_ops.fused_qk_norm_rope`` kernel expects. Pure table construction — no op
dispatch dependency."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def expand_half_rope_cos_sin(
    cos_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand a compact half-width cache row for partial-rotary kernels."""
    half = cos_sin.size(-1) // 2
    cos = cos_sin[..., :half].repeat_interleave(2, dim=-1).contiguous()
    sin = cos_sin[..., half:].repeat_interleave(2, dim=-1).contiguous()
    return cos, sin


def yarn_ramp(
    head_dim: int,
    rope_theta: float,
    original_max: int,
    beta_fast: float,
    beta_slow: float,
    device: torch.device | str | None,
) -> torch.Tensor:
    def correction(rotations: float) -> float:
        return head_dim * math.log(original_max / (rotations * 2 * math.pi)) / (2 * math.log(rope_theta))

    low = max(math.floor(correction(beta_fast)), 0)
    high = min(math.ceil(correction(beta_slow)), head_dim - 1)
    denominator = high - low if high != low else 0.001
    return ((torch.arange(head_dim // 2, dtype=torch.float32, device=device) - low) / denominator).clamp(0, 1)


class RotaryEmbedding(nn.Module):
    """Holds the NEOX-style RoPE cos/sin cache in the exact layout the fused
    ``xllm_ops.fused_qk_norm_rope`` kernel expects.

    ``cos_sin_cache`` is a single ``[max_position, head_dim]`` tensor whose first
    ``head_dim/2`` columns are ``cos(freqs)`` and last ``head_dim/2`` are
    ``sin(freqs)`` (``freqs = outer(positions, inv_freq)``). This matches C++
    ``MRotaryEmbedding::precomputed_cos_sin_cache()`` so both paths use identical
    rotary tables. Built on ``device`` in the model dtype to match C++ exactly.
    """

    cos_sin_cache: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        rope_theta: float,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        attention_factor = 1.0
        scaling = rope_scaling or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if rope_type == "yarn":
            factor = float(scaling["factor"])
            original_max = int(scaling["original_max_position_embeddings"])
            if factor <= 0 or original_max <= 0:
                raise ValueError("YaRN requires positive scaling and original context length")
            beta_fast = float(scaling.get("beta_fast", 32.0))
            beta_slow = float(scaling.get("beta_slow", 1.0))

            ramp = yarn_ramp(head_dim, rope_theta, original_max, beta_fast, beta_slow, device)
            inv_freq = inv_freq * ((1 - ramp) + ramp / factor)
            attention_factor = float(scaling.get("attention_factor") or (0.1 * math.log(factor) + 1.0))
        elif rope_type != "default":
            raise NotImplementedError(f"unsupported Qwen RoPE type: {rope_type}")
        t = torch.arange(max_position, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # [max_position, head_dim/2]
        cos_half = freqs.cos() * attention_factor  # [max_position, head_dim/2]
        sin_half = freqs.sin() * attention_factor
        if dtype is not None:
            cos_half = cos_half.to(dtype)
            sin_half = sin_half.to(dtype)

        cos_sin_cache = torch.cat([cos_half, sin_half], dim=-1)
        self.register_buffer("cos_sin_cache", cos_sin_cache.contiguous(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index into the cache and return per-token (cos, sin).

        Returns cos/sin as ``[1, num_tokens, 1, head_dim]`` via index + view
        (zero allocation on the hot path).
        """
        num_tokens = positions.size(0)
        cos_half = self.cos_sin_cache[positions]
        cos = cos_half.view(1, num_tokens, 1, self.head_dim)
        sin = cos_half.view(1, num_tokens, 1, self.head_dim)
        return cos, sin


def gather_half_rope_cos_sin(cos_sin_cache: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token ``(cos_half, sin_half)`` rows from a cache built by
    :class:`RotaryEmbedding` (first half cos, second half sin)."""
    cos_sin = cos_sin_cache[positions]
    half = cos_sin.size(-1) // 2
    return cos_sin[..., :half], cos_sin[..., half:]


def apply_rotary_half(x: torch.Tensor, half_cos: torch.Tensor, half_sin: torch.Tensor) -> torch.Tensor:
    """NEOX rotate-half RoPE from half-width cos/sin rows.

    ``x``: [num_tokens, num_heads, head_dim]; ``half_cos``/``half_sin``:
    [num_tokens, head_dim // 2] (as returned by :func:`gather_half_rope_cos_sin`),
    broadcast over heads.
    """
    cos = half_cos.unsqueeze(1)
    sin = half_sin.unsqueeze(1)
    half = half_cos.size(-1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
