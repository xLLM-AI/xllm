#!/usr/bin/env python3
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
# ==============================================================================
"""CPU reference implementations of the task-book video metrics (numpy only).

Covers:
  * PSNR  : RGB normalized to [0, 1], FP32, per-frame, mean over 124 frames.
  * SSIM  : 11x11 Gaussian window, sigma=1.5, per-channel mean, per-frame,
            mean over frames.
LPIPS needs AlexNet v0.1 and torch; it is intentionally left to the on-device
evaluation script (see PLAN.md M2) and is NOT faked here.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def gaussian_window_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    window = np.exp(-(coords**2) / (2.0 * sigma * sigma))
    return (window / window.sum()).astype(np.float32)


def _to_unit_range(x: np.ndarray, name: str) -> np.ndarray:
    """Scale a frame to [0, 1] based on dtype, never on pixel extrema.

    Integer frames are unconditionally divided by 255. A dark uint8 frame
    containing only values {0, 1} would be misread as normalized floats if
    scaling were inferred from the maximum pixel value (PSNR would collapse
    from ~48 dB to 0 dB), so float inputs instead get an explicit range
    check.
    """
    src = np.asarray(x)
    a = src.astype(np.float32)
    if np.issubdtype(src.dtype, np.integer):
        if a.size and (a.max() > 255.0 + 1e-6 or a.min() < -0.5):
            raise ValueError(f"{name}: integer frame out of [0, 255]")
        return a / 255.0
    if a.size and (a.max() > 1.0 + 1e-6 or a.min() < -1e-6):
        raise ValueError(f"{name}: float frame must be in [0, 1]")
    return a


def psnr_frame(ref: np.ndarray, pred: np.ndarray) -> float:
    """PSNR in dB for uint8/float frames in [0, 1]; identical -> +inf."""
    r = _to_unit_range(ref, "ref")
    p = _to_unit_range(pred, "pred")
    mse = float(np.mean((r - p) ** 2))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def _filter_valid(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Separable 'valid' Gaussian filtering over the last two axes."""
    radius = window.shape[0] // 2
    h, w = image.shape[-2], image.shape[-1]
    tmp = np.zeros(image.shape[:-1] + (w - 2 * radius,), dtype=np.float32)
    for i, wgt in enumerate(window):
        tmp += wgt * image[..., :, i : i + w - 2 * radius]
    out = np.zeros(image.shape[:-2] + (h - 2 * radius, w - 2 * radius), dtype=np.float32)
    for j, wgt in enumerate(window):
        out += wgt * tmp[..., j : j + h - 2 * radius, :]
    return out


def ssim_frame(ref: np.ndarray, pred: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> float:
    """Mean SSIM over channels; frames must be larger than window."""
    r = _to_unit_range(ref, "ref")
    p = _to_unit_range(pred, "pred")
    if r.ndim == 2:
        r = r[..., None]
        p = p[..., None]
    if r.shape[0] < window_size or r.shape[1] < window_size:
        # Fall back to global statistics for tiny frames.
        mu_r, mu_p = r.mean(), p.mean()
        var_r, var_p = r.var(), p.var()
        cov = ((r - mu_r) * (p - mu_p)).mean()
        c1, c2 = 0.01**2, 0.03**2
        return float(((2 * mu_r * mu_p + c1) * (2 * cov + c2)) / ((mu_r**2 + mu_p**2 + c1) * (var_r + var_p + c2)))
    window = gaussian_window_1d(window_size, sigma)
    c1, c2 = 0.01**2, 0.03**2
    radius = window_size // 2
    try:
        import cv2

        k1d = cv2.getGaussianKernel(window_size, sigma).astype(np.float32).reshape(-1)

        def filt(x):
            return cv2.sepFilter2D(x, cv2.CV_32F, k1d, k1d, borderType=cv2.BORDER_REFLECT_101)[
                radius:-radius, radius:-radius
            ]

        scores = []
        for c in range(r.shape[-1]):
            rc = np.ascontiguousarray(r[..., c].astype(np.float32))
            pc = np.ascontiguousarray(p[..., c].astype(np.float32))
            mu_r = filt(rc)
            mu_p = filt(pc)
            mu_r2 = mu_r * mu_r
            mu_p2 = mu_p * mu_p
            mu_rp = mu_r * mu_p
            sig_r = filt(rc * rc) - mu_r2
            sig_p = filt(pc * pc) - mu_p2
            sig_rp = filt(rc * pc) - mu_rp
            num = (2 * mu_rp + c1) * (2 * sig_rp + c2)
            den = (mu_r2 + mu_p2 + c1) * (sig_r + sig_p + c2)
            scores.append(float(np.mean(num / den)))
        return float(np.mean(scores))
    except Exception:
        pass
    scores = []
    # channels-first for _filter_valid [..., H, W]
    for c in range(r.shape[-1]):
        rc = np.moveaxis(r[..., c], -1, 0)
        pc = np.moveaxis(p[..., c], -1, 0)
        mu_r = _filter_valid(rc, window)
        mu_p = _filter_valid(pc, window)
        mu_r2 = mu_r * mu_r
        mu_p2 = mu_p * mu_p
        mu_rp = mu_r * mu_p
        sig_r = _filter_valid(rc * rc, window) - mu_r2
        sig_p = _filter_valid(pc * pc, window) - mu_p2
        sig_rp = _filter_valid(rc * pc, window) - mu_rp
        num = (2 * mu_rp + c1) * (2 * sig_rp + c2)
        den = (mu_r2 + mu_p2 + c1) * (sig_r + sig_p + c2)
        scores.append(float(np.mean(num / den)))
    return float(np.mean(scores))


def video_metrics(ref_frames: np.ndarray, pred_frames: np.ndarray) -> tuple[float, float]:
    """Frames: [N, H, W, 3] uint8/float -> (PSNR, SSIM), mean over frames."""
    n = min(len(ref_frames), len(pred_frames))
    if n == 0:
        return 0.0, 0.0
    psnrs = [psnr_frame(ref_frames[i], pred_frames[i]) for i in range(n)]
    ssims = [ssim_frame(ref_frames[i], pred_frames[i]) for i in range(n)]
    psnr = float(np.mean(psnrs)) if any(math.isfinite(x) for x in psnrs) else float("inf")
    return psnr, float(np.mean(ssims))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ref = (rng.random((4, 64, 64, 3)) * 255).astype(np.uint8)
    print("identical:", video_metrics(ref, ref))
    noisy = np.clip(ref.astype(np.float32) + rng.normal(scale=8.0, size=ref.shape), 0, 255).astype(np.uint8)
    print("noisy:", video_metrics(ref, noisy))
