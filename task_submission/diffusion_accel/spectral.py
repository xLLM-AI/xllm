"""Spectral gate probe: separable 3-D DCT-II over the video patch grid.

The probe is computed on the generated suffix only.  Condition rows and text
rows never enter the transform.  The result is a small standardised
spatio-temporal spectrum fingerprint; the gate score is the L_p distance
(``power``) between the current fingerprint and the one stored at the last
refresh anchor.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence, Tuple

import torch


@lru_cache(maxsize=32)
def _dct_matrix_cached(n: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix of shape [n, n] (float32, CPU)."""

    if n < 1:
        raise ValueError("DCT size must be >= 1")
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    basis = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    scale = torch.full((n, 1), math.sqrt(2.0 / n), dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / n)
    return (basis * scale).to(torch.float32).contiguous()


def dct_matrix(n: int, device: torch.device | None = None) -> torch.Tensor:
    m = _dct_matrix_cached(int(n))
    return m.to(device) if device is not None else m


def _dct_along(x: torch.Tensor, basis: torch.Tensor, dim: int) -> torch.Tensor:
    """Apply ``basis`` along ``dim`` of a tensor whose batch dim is 0."""

    moved = x.movedim(dim, 1)  # [B, n, rest...]
    shape = moved.shape
    flat = moved.reshape(shape[0], shape[1], -1)
    out = torch.matmul(basis.to(device=flat.device, dtype=flat.dtype), flat)
    return out.reshape(shape).movedim(1, dim)


def spectral_probe(
    generated_video_rows: torch.Tensor,
    target_spatial_grid: Sequence[int],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the standardised spectral fingerprint of generated video rows.

    Args:
        generated_video_rows: tensor ``[B, T*H*W, D]`` holding only generated
            rows (condition rows must already be stripped).
        target_spatial_grid: ``(T, H, W)`` in patch units.
        eps: numerical floor for standardisation.

    Returns:
        Tensor ``[B, T, H, W]`` float32 on the input device.  Raises
        ``ValueError`` if the row count does not match the grid.
    """

    if generated_video_rows.dim() != 3:
        raise ValueError(
            f"generated video rows must be [B, rows, D], got {tuple(generated_video_rows.shape)}"
        )
    grid: Tuple[int, int, int] = tuple(int(v) for v in target_spatial_grid)  # type: ignore[assignment]
    if len(grid) != 3 or any(v < 1 for v in grid):
        raise ValueError(f"target_spatial_grid must be 3 positive ints, got {target_spatial_grid}")
    batch, rows, channels = generated_video_rows.shape
    t, h, w = grid
    if rows != t * h * w:
        raise ValueError(
            f"generated row count {rows} does not match grid {grid} ({t * h * w})"
        )
    if channels < 1:
        raise ValueError("generated rows must have at least one channel")
    x = generated_video_rows.reshape(batch, t, h, w, channels).to(torch.float32)
    bt = dct_matrix(t, x.device)
    bh = dct_matrix(h, x.device)
    bw = dct_matrix(w, x.device)
    f = _dct_along(x, bt, 1)
    f = _dct_along(f, bh, 2)
    f = _dct_along(f, bw, 3)
    # Collapse the latent-channel axis: mean log-magnitude keeps the cache
    # tensor tiny ([B,T,H,W]) while preserving spatio-temporal frequency energy.
    spec = torch.log1p(f.abs()).mean(dim=-1)
    mean = spec.mean(dim=(1, 2, 3), keepdim=True)
    std = spec.std(dim=(1, 2, 3), unbiased=False, keepdim=True)
    return (spec - mean) / (std + eps)


def spectral_distance(current: torch.Tensor, reference: torch.Tensor, power: float) -> float:
    """L_p distance between two standardised fingerprints, in [0, inf)."""

    if current.shape != reference.shape:
        return float("nan")
    diff = (current.to(torch.float32) - reference.to(torch.float32)).abs()
    if diff.numel() == 0:
        return float("nan")
    value = diff.pow(float(power)).mean().pow(1.0 / float(power))
    return float(value.item())
