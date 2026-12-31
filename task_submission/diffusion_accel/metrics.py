"""Acceptance metrics (PSNR / SSIM / LPIPS) and paired statistics.

Definitions follow the task statement:
  * RGB frames normalised to [0, 1], PSNR in FP32; per-video mean then equal
    weight across samples.
  * SSIM: 11x11 Gaussian window, sigma=1.5, data_range=1.
  * LPIPS: AlexNet v0.1, input range [-1, 1].
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# PSNR
# --------------------------------------------------------------------------- #
def psnr_frame(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0, eps: float = 1e-12) -> float:
    """PSNR of one frame pair [H,W,C] or [C,H,W] float in [0,1]."""

    a = a.to(torch.float32)
    b = b.to(torch.float32)
    mse = (a - b).pow(2).mean().item()
    if mse <= eps:
        return 100.0
    return 10.0 * math.log10((data_range ** 2) / mse)


def psnr_frames(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-frame PSNR. Inputs [F, ..., ] float in [0,1]; returns [F] float32."""

    if a.shape != b.shape:
        raise ValueError("PSNR inputs must have the same shape")
    if a.dim() < 3:
        raise ValueError("PSNR inputs must include a frame axis")
    frames = a.reshape(a.shape[0], -1).to(torch.float32)
    refs = b.reshape(b.shape[0], -1).to(torch.float32)
    mse = (frames - refs).pow(2).mean(dim=1)
    out = torch.full((frames.shape[0],), 100.0, dtype=torch.float32)
    valid = mse > 1e-12
    out[valid] = 10.0 * torch.log10((data_range ** 2) / mse[valid])
    return out


# --------------------------------------------------------------------------- #
# SSIM
# --------------------------------------------------------------------------- #
def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float64) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).to(torch.float32)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def ssim_frame(a: torch.Tensor, b: torch.Tensor, window_size: int = 11, sigma: float = 1.5,
               data_range: float = 1.0) -> float:
    """SSIM of one frame pair.

    Accepts [H,W,C] (RGB) or [C,H,W].  Uses a valid Gaussian window and sample
    covariance (``NP/(NP-1)``), matching the common scikit-image convention.
    """

    a = a.to(torch.float32)
    b = b.to(torch.float32)
    if a.dim() == 2:
        a = a.unsqueeze(-1)
        b = b.unsqueeze(-1)
    if a.dim() == 3:
        # assume [H,W,C]
        a = a.permute(2, 0, 1)
        b = b.permute(2, 0, 1)
    if a.dim() != 3:
        raise ValueError("SSIM frame must be [H,W,C] or [C,H,W]")
    channels = a.shape[0]
    if a.shape[1] < window_size or a.shape[2] < window_size:
        raise ValueError("frame smaller than SSIM window")
    win = _gaussian_window(window_size, sigma, channels).to(a.device)
    x = a.unsqueeze(0)
    y = b.unsqueeze(0)
    mu1 = F.conv2d(x, win, groups=channels)
    mu2 = F.conv2d(y, win, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(x * x, win, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(y * y, win, groups=channels) - mu2_sq
    sigma12 = F.conv2d(x * y, win, groups=channels) - mu1_mu2
    np = window_size * window_size
    cov_norm = np / (np - 1.0)
    sigma1_sq = sigma1_sq * cov_norm
    sigma2_sq = sigma2_sq * cov_norm
    sigma12 = sigma12 * cov_norm
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def ssim_frames(a: torch.Tensor, b: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-frame SSIM. Inputs [F, H, W, C] float in [0,1] -> [F].

    Vectorised over frames; same convention as :func:`ssim_frame`.
    """

    if a.shape != b.shape or a.dim() != 4:
        raise ValueError("ssim_frames expects matching [F,H,W,C] tensors")
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    f, h, w, c = a.shape
    if h < window_size or w < window_size:
        raise ValueError("frame smaller than SSIM window")
    x = a.permute(0, 3, 1, 2).reshape(f * c, 1, h, w)
    y = b.permute(0, 3, 1, 2).reshape(f * c, 1, h, w)
    win = _gaussian_window(window_size, sigma, 1).to(a.device)  # [1,1,k,k]
    mu1 = F.conv2d(x, win)
    mu2 = F.conv2d(y, win)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(x * x, win) - mu1_sq
    sigma2_sq = F.conv2d(y * y, win) - mu2_sq
    sigma12 = F.conv2d(x * y, win) - mu1_mu2
    np = window_size * window_size
    cov_norm = np / (np - 1.0)
    sigma1_sq = sigma1_sq * cov_norm
    sigma2_sq = sigma2_sq * cov_norm
    sigma12 = sigma12 * cov_norm
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    per = ssim_map.reshape(f, c, -1).mean(dim=(1, 2))
    return per.to(torch.float32)


# --------------------------------------------------------------------------- #
# LPIPS
# --------------------------------------------------------------------------- #
class LpipsMetric:
    """Thin optional wrapper around ``lpips`` (AlexNet v0.1)."""

    _instance = None

    def __init__(self, net: str = "alex", device: torch.device | str = "cpu") -> None:
        try:
            import lpips  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("lpips package is not installed") from exc
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    @classmethod
    def get(cls, device: torch.device | str = "cpu") -> "LpipsMetric":
        key = str(device)
        if cls._instance is None or str(cls._instance.device) != key:
            cls._instance = cls(device=device)
        return cls._instance

    @torch.no_grad()
    def frame(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """a,b: [H,W,C] in [0,1] -> LPIPS distance."""

        x = (a.to(torch.float32).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)
        y = (b.to(torch.float32).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)
        return float(self.model(x, y).item())

    @torch.no_grad()
    def frames(self, a: torch.Tensor, b: torch.Tensor, max_frames: Optional[int] = None) -> float:
        """Mean LPIPS over frames [F,H,W,C]; optional stride-limited subset."""

        n = a.shape[0]
        idx = list(range(n))
        if max_frames is not None and n > max_frames:
            step = n / float(max_frames)
            idx = [int(i * step) for i in range(max_frames)]
        values = [self.frame(a[i], b[i]) for i in idx]
        return float(sum(values) / len(values))


# --------------------------------------------------------------------------- #
# Paired statistics
# --------------------------------------------------------------------------- #
def paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """95% percentile bootstrap CI for the mean of paired differences."""

    import numpy as np

    arr = np.asarray(list(diffs), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("empty differences")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = arr[rng.integers(0, arr.size, arr.size)]
        means[i] = sample.mean()
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(arr.size),
        "n_boot": int(n_boot),
    }


def per_video_mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("empty values")
    return float(sum(vals) / len(vals))
