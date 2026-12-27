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
"""Evaluation metrics matching the Diffusion Acceleration specification.

Video metrics (computed on raw uncompressed RGB uint8 frames [T, H, W, 3]):
  - PSNR: normalized to [0, 1], computed in FP32
  - SSIM: 11x11 Gaussian window, sigma = 1.5, data_range = 1.0, FP32
  - LPIPS: AlexNet v0.1, input range [-1, 1] (requires torch + lpips)

Audio checks:
  - Expected duration, sample rate (32000 Hz), channel count (2), sample length
  - Finite check, RMS / peak / clip ratio / silence detection
  - Paired waveform correlation, SNR (dB), and log-spectral distance (LSD)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np


def _to_unit_fp32_rgb(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected RGB frames [T, H, W, 3], got {frames.shape}")
    if frames.dtype == np.uint8:
        return frames.astype(np.float32) / np.float32(255.0)
    if np.issubdtype(frames.dtype, np.floating):
        arr = frames.astype(np.float32)
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError("Floating-point RGB frames must lie in [0, 1]")
        return arr
    raise TypeError(f"Unsupported frame dtype: {frames.dtype}")


def compute_psnr_per_frame(ref_frames: np.ndarray, cand_frames: np.ndarray) -> np.ndarray:
    """Compute per-frame PSNR (dB) in FP32 on [0, 1]-normalized RGB frames."""
    ref = _to_unit_fp32_rgb(ref_frames)
    cand = _to_unit_fp32_rgb(cand_frames)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {cand.shape}")
    mse = np.mean((ref - cand) ** 2, axis=(1, 2, 3), dtype=np.float32)
    out = np.empty_like(mse, dtype=np.float64)
    zero_mask = mse == 0.0
    out[zero_mask] = math.inf
    out[~zero_mask] = -10.0 * np.log10(mse[~zero_mask].astype(np.float64))
    return out


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    half = window_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float32)
    g1d = np.exp(-(coords * coords) / np.float32(2.0 * sigma * sigma))
    g1d = g1d / np.sum(g1d, dtype=np.float32)
    kernel = np.outer(g1d, g1d).astype(np.float32)
    return kernel / np.sum(kernel, dtype=np.float32)


def _convolve2d_reflect_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Separable reflect-padded 2D Gaussian filter on [T, H, W, C] in FP32."""
    ksize = kernel.shape[0]
    pad = ksize // 2
    # Extract normalized 1D weights directly from the outer-product center row.
    k1d = kernel[pad, :].astype(np.float32)
    k1d = k1d / np.sum(k1d, dtype=np.float32)

    # Filter along width then height using vectorized shifted views.
    padded_w = np.pad(img, ((0, 0), (0, 0), (pad, pad), (0, 0)), mode="reflect")
    width = img.shape[2]
    tmp = np.zeros_like(img, dtype=np.float32)
    for i in range(ksize):
        tmp += k1d[i] * padded_w[:, :, i : i + width, :]

    padded_h = np.pad(tmp, ((0, 0), (pad, pad), (0, 0), (0, 0)), mode="reflect")
    height = img.shape[1]
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(ksize):
        out += k1d[i] * padded_h[:, i : i + height, :, :]
    return out


def compute_ssim_per_frame(
    ref_frames: np.ndarray,
    cand_frames: np.ndarray,
    window_size: int = 11,
    sigma: float = 1.5,
) -> np.ndarray:
    """Compute per-frame SSIM (11x11 Gaussian, sigma=1.5, data_range=1.0, FP32)."""
    ref = _to_unit_fp32_rgb(ref_frames)
    cand = _to_unit_fp32_rgb(cand_frames)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {cand.shape}")
    kernel = _gaussian_kernel_2d(window_size=window_size, sigma=sigma)
    c1 = np.float32(0.01**2)
    c2 = np.float32(0.03**2)

    mu_x = _convolve2d_reflect_same(ref, kernel)
    mu_y = _convolve2d_reflect_same(cand, kernel)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(
        _convolve2d_reflect_same(ref * ref, kernel) - mu_x2, np.float32(0.0)
    )
    sigma_y2 = np.maximum(
        _convolve2d_reflect_same(cand * cand, kernel) - mu_y2, np.float32(0.0)
    )
    sigma_xy = _convolve2d_reflect_same(ref * cand, kernel) - mu_xy

    num = (np.float32(2.0) * mu_xy + c1) * (np.float32(2.0) * sigma_xy + c2)
    denom = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / denom
    return np.mean(ssim_map, axis=(1, 2, 3), dtype=np.float32).astype(np.float64)


class LpipsEvaluator:
    """Wrapper enforcing AlexNet v0.1 LPIPS on [-1, 1] RGB frames."""

    def __init__(self, device: str = "cpu") -> None:
        try:
            import torch
            import lpips  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Official LPIPS evaluation requires both 'torch' and 'lpips' "
                "(AlexNet v0.1). Install them in the evaluation environment."
            ) from exc
        self._torch = torch
        self._device = device
        self._model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()

    def score_per_frame(
        self, ref_frames: np.ndarray, cand_frames: np.ndarray, batch_size: int = 8
    ) -> np.ndarray:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        ref = _to_unit_fp32_rgb(ref_frames)
        cand = _to_unit_fp32_rgb(cand_frames)
        if ref.shape != cand.shape:
            raise ValueError(f"Shape mismatch: {ref.shape} vs {cand.shape}")
        torch = self._torch
        scores: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, ref.shape[0], batch_size):
                end = min(start + batch_size, ref.shape[0])
                r = torch.from_numpy(ref[start:end]).permute(0, 3, 1, 2) * 2.0 - 1.0
                c = torch.from_numpy(cand[start:end]).permute(0, 3, 1, 2) * 2.0 - 1.0
                r = r.to(self._device)
                c = c.to(self._device)
                dist = self._model(r, c).reshape(-1).detach().cpu().numpy()
                scores.append(dist.astype(np.float64))
        return np.concatenate(scores, axis=0)


@dataclass
class AudioIntegrityReport:
    ok: bool
    channels: int
    num_samples: int
    sample_rate: int
    duration_seconds: float
    expected_samples: int
    all_finite: bool
    rms: float
    peak_abs: float
    clip_ratio: float
    is_silent: bool
    snr_db: Optional[float] = None
    si_sdr_db: Optional[float] = None
    waveform_corr: Optional[float] = None
    lsd_db: Optional[float] = None
    issues: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.issues is None:
            self.issues = []


def _normalize_audio_shape(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 3 and audio.shape[1] == 1:
        # MiniMax-H3 audio VAE outputs [C, 1, S].
        return audio[:, 0, :].astype(np.float32)
    if audio.ndim == 2:
        return audio.astype(np.float32)
    raise ValueError(f"Expected audio [C, S] or [C, 1, S], got {audio.shape}")


def _log_spectral_distance_db(
    ref: np.ndarray, cand: np.ndarray, n_fft: int = 1024, hop: int = 256
) -> float:
    length = min(ref.shape[1], cand.shape[1])
    if length < n_fft:
        n_fft = max(2, 1 << (length - 1).bit_length())
        hop = max(1, n_fft // 4)
    window = np.hanning(n_fft).astype(np.float32)
    diffs: list[float] = []
    eps = 1e-8
    for ch in range(ref.shape[0]):
        r_ch = ref[ch, :length]
        c_ch = cand[ch, :length]
        for start in range(0, length - n_fft + 1, hop):
            rw = r_ch[start : start + n_fft] * window
            cw = c_ch[start : start + n_fft] * window
            r_mag = np.abs(np.fft.rfft(rw)) + eps
            c_mag = np.abs(np.fft.rfft(cw)) + eps
            log_diff = 20.0 * (np.log10(r_mag) - np.log10(c_mag))
            diffs.append(float(np.sqrt(np.mean(log_diff * log_diff))))
    return float(np.mean(diffs)) if diffs else 0.0


def evaluate_audio(
    cand_audio: np.ndarray,
    ref_audio: Optional[np.ndarray] = None,
    sample_rate: int = 32000,
    expected_channels: int = 2,
    num_frames: int = 124,
    video_fps: float = 24.0,
    silence_rms_threshold: float = 1e-5,
) -> AudioIntegrityReport:
    """Validate audio integrity and optionally compare against reference audio."""
    cand = _normalize_audio_shape(cand_audio)
    expected_samples = int(round((num_frames / video_fps) * sample_rate))
    channels, num_samples = int(cand.shape[0]), int(cand.shape[1])
    duration_s = float(num_samples) / float(sample_rate) if sample_rate > 0 else 0.0
    all_finite = bool(np.all(np.isfinite(cand)))
    issues: list[str] = []

    if channels != expected_channels:
        issues.append(f"channel_mismatch:{channels}!={expected_channels}")
    if abs(num_samples - expected_samples) > 1:
        issues.append(f"sample_count_mismatch:{num_samples}!={expected_samples}")
    if not all_finite:
        issues.append("non_finite_samples")

    safe_cand = np.nan_to_num(cand, nan=0.0, posinf=0.0, neginf=0.0)
    rms = float(np.sqrt(np.mean(safe_cand.astype(np.float64) ** 2)))
    peak_abs = float(np.max(np.abs(safe_cand))) if safe_cand.size else 0.0
    clip_ratio = float(np.mean(np.abs(safe_cand) >= 1.0)) if safe_cand.size else 0.0
    is_silent = rms < silence_rms_threshold
    if is_silent:
        issues.append(f"silent_audio:rms={rms:.3e}")

    snr_db: Optional[float] = None
    si_sdr_db: Optional[float] = None
    waveform_corr: Optional[float] = None
    lsd_db: Optional[float] = None

    if ref_audio is not None:
        ref = _normalize_audio_shape(ref_audio)
        if ref.shape != cand.shape:
            issues.append(f"ref_shape_mismatch:{ref.shape}!={cand.shape}")
        elif all_finite and bool(np.all(np.isfinite(ref))):
            r64 = ref.astype(np.float64).reshape(-1)
            c64 = cand.astype(np.float64).reshape(-1)
            err = c64 - r64
            sig_pow = float(np.sum(r64 * r64))
            err_pow = float(np.sum(err * err))
            snr_db = math.inf if err_pow == 0.0 else 10.0 * math.log10((sig_pow + 1e-12) / err_pow)
            if err_pow == 0.0:
                si_sdr_db = math.inf
            else:
                proj = float(np.dot(c64, r64) / (sig_pow + 1e-12)) * r64
                noise = c64 - proj
                noise_pow = float(np.sum(noise * noise))
                proj_pow = float(np.sum(proj * proj))
                si_sdr_db = (
                    math.inf
                    if noise_pow == 0.0
                    else 10.0 * math.log10((proj_pow + 1e-12) / noise_pow)
                )
            r_std = float(np.std(r64))
            c_std = float(np.std(c64))
            if r_std > 1e-12 and c_std > 1e-12:
                waveform_corr = float(np.corrcoef(r64, c64)[0, 1])
            lsd_db = _log_spectral_distance_db(ref, cand)

    return AudioIntegrityReport(
        ok=len(issues) == 0,
        channels=channels,
        num_samples=num_samples,
        sample_rate=sample_rate,
        duration_seconds=duration_s,
        expected_samples=expected_samples,
        all_finite=all_finite,
        rms=rms,
        peak_abs=peak_abs,
        clip_ratio=clip_ratio,
        is_silent=is_silent,
        snr_db=snr_db,
        si_sdr_db=si_sdr_db,
        waveform_corr=waveform_corr,
        lsd_db=lsd_db,
        issues=issues,
    )


def paired_bootstrap_ci(
    candidate_scores: np.ndarray,
    baseline_scores: np.ndarray,
    num_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired mean difference (candidate - baseline) and bootstrap CI."""
    cand = np.asarray(candidate_scores, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64)
    if cand.shape != base.shape or cand.ndim != 1 or cand.size == 0:
        raise ValueError("candidate_scores and baseline_scores must be non-empty 1D arrays of equal length")
    diffs = cand - base
    n = diffs.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = np.mean(diffs[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": lo,
        "ci_high": hi,
        "alpha": alpha,
        "num_resamples": float(num_resamples),
    }
