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
"""Reference NumPy implementation of MiniMax-H3 Diffusion Acceleration.

Mirrors xllm/core/framework/dit_cache/diffusion_accel_policy.{h,cpp} exactly:
  1. SeaCache spectral-evolution-aware 3D FFT gating on generated video suffix
  2. SGVE (State-Guided Velocity Extrapolation) per modality
  3. RAIC (Refresh-Anchored Integral Correction) per modality

Enforced step order:
  before_step -> after_step -> scheduler_step -> apply_correction -> verify_step
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Callable, Optional, Sequence

import numpy as np


class Branch(str, Enum):
    REFRESH = "refresh"
    REUSE = "reuse"


class RefreshReason(str, Enum):
    NONE = "none"
    DISABLED = "disabled"
    WARMUP_INITIAL = "warmup_initial"
    FORCE_LAST_STEP = "force_last_step"
    SPECTRAL_GATE = "spectral_gate"
    MAX_CONSECUTIVE_REUSE = "max_consecutive_reuse"
    CACHE_NOT_READY = "cache_not_ready"
    INVALID_CONFIG = "invalid_config"
    INVALID_STATE = "invalid_state"
    INVALID_TIMESTEP = "invalid_timestep"
    INVALID_ESTIMATE = "invalid_estimate"
    PEER_FALLBACK = "peer_fallback"


class StepPhase(str, Enum):
    IDLE = "idle"
    BEFORE_DONE = "before_done"
    AFTER_DONE = "after_done"
    SCHEDULER_DONE = "scheduler_done"
    CORRECTION_DONE = "correction_done"


@dataclass(frozen=True)
class DiffusionAccelConfig:
    enabled: bool = False
    threshold: float = 0.3
    power: float = 3.0
    raic_gain: float = 1.0
    raic_gain_audio: float = -1.0
    max_consecutive_reuse: int = 0
    force_last_step_refresh: bool = True
    warmup_full_steps: int = 1
    tail_full_steps: int = 1
    sgve_beta_video: float = 1.0
    sgve_beta_audio: float = 1.0
    use_denoised_x0_extrap: bool = False
    audio_gate_weight: float = 0.0
    alpha_max: float = 4.0
    min_secant_norm_sq: float = 1e-12
    eps: float = 1e-6
    log_steps: bool = False
    use_3d_fft: bool = True


@dataclass
class BeforeStepResult:
    branch: Branch
    reason: RefreshReason
    video_velocity: Optional[np.ndarray] = None
    audio_velocity: Optional[np.ndarray] = None
    gate_score: float = 0.0
    accumulated_gate_score: float = 0.0
    gate_ms: float = 0.0
    sync_ms: float = 0.0
    forward_ms: float = 0.0


@dataclass
class AfterStepResult:
    video_velocity: np.ndarray
    audio_velocity: np.ndarray
    has_video_correction: bool = False
    has_audio_correction: bool = False
    estimate_ms: float = 0.0
    video_alpha: float = 0.0
    audio_alpha: float = 0.0


@dataclass
class ApplyCorrectionResult:
    applied_video: bool = False
    applied_audio: bool = False
    correction_ms: float = 0.0


@dataclass
class StepLogEntry:
    step: int
    branch: str
    reason: str
    video_t: float
    audio_t: float
    gate_score: float
    accumulated_gate_score: float
    video_alpha: float
    audio_alpha: float
    correction_applied_video: bool
    correction_applied_audio: bool
    gate_ms: float
    sync_ms: float
    forward_ms: float
    estimate_ms: float
    scheduler_ms: float
    correction_ms: float
    active_cache_bytes: int


@dataclass
class _ModalityHistory:
    has_prev: bool = False
    has_curr: bool = False
    prev_t: float = 0.0
    curr_t: float = 0.0
    prev_x: Optional[np.ndarray] = None
    prev_v: Optional[np.ndarray] = None
    curr_x: Optional[np.ndarray] = None
    curr_v: Optional[np.ndarray] = None
    trajectory_step: int = 0
    reuse_count_since_refresh: int = 0
    last_anchor_t: float = 0.0
    weighted_dt_sum: float = 0.0
    pending_correction: Optional[np.ndarray] = None
    pending_alpha: Optional[float] = None
    pending_extrap: Optional[np.ndarray] = None

    def clear_temp(self) -> None:
        self.pending_correction = None
        self.pending_alpha = None
        self.pending_extrap = None

    def clear(self) -> None:
        self.has_prev = False
        self.has_curr = False
        self.prev_t = 0.0
        self.curr_t = 0.0
        self.prev_x = None
        self.prev_v = None
        self.curr_x = None
        self.curr_v = None
        self.trajectory_step = 0
        self.reuse_count_since_refresh = 0
        self.last_anchor_t = 0.0
        self.weighted_dt_sum = 0.0
        self.clear_temp()


def build_h3_solver_grids(
    num_steps: int = 49,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build length-(num_steps + 1) t = 1 - sigma grids matching H3Scheduler."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    if video_shift <= 0.0 or audio_shift <= 0.0:
        raise ValueError("shifts must be positive")
    base = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)
    video_sigmas = video_shift * base / (1.0 + (video_shift - 1.0) * base)
    audio_sigmas = audio_shift * base / (1.0 + (audio_shift - 1.0) * base)
    return (1.0 - video_sigmas).astype(np.float64), (1.0 - audio_sigmas).astype(
        np.float64
    )


class MiniMaxH3ReferenceScheduler:
    """Exact NumPy mirror of xllm::MiniMaxH3Scheduler."""

    def __init__(self, shift: float = 12.0) -> None:
        if shift <= 0.0:
            raise ValueError("shift must be positive")
        self._shift = shift
        self._sigmas: Optional[np.ndarray] = None
        self._timesteps: Optional[np.ndarray] = None
        self._step_index: int = -1

    @property
    def sigmas(self) -> np.ndarray:
        if self._sigmas is None:
            raise RuntimeError("timesteps are not initialized")
        return self._sigmas

    @property
    def timesteps(self) -> np.ndarray:
        if self._timesteps is None:
            raise RuntimeError("timesteps are not initialized")
        return self._timesteps

    @property
    def step_index(self) -> int:
        return self._step_index

    def set_timesteps(self, num_inference_steps: int) -> None:
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be >= 1")
        base = np.linspace(1.0, 0.0, num_inference_steps + 1, dtype=np.float32)
        self._sigmas = (
            self._shift * base / (1.0 + (self._shift - 1.0) * base)
        ).astype(np.float32)
        self._timesteps = (1.0 - self._sigmas[:-1]).astype(np.float32)
        self._step_index = -1

    def step(
        self, model_output: np.ndarray, timestep: float, sample: np.ndarray
    ) -> np.ndarray:
        if self._sigmas is None or self._timesteps is None:
            raise RuntimeError("timesteps are not initialized")
        if self._step_index < 0:
            matches = np.nonzero(np.isclose(self._timesteps, timestep, rtol=0, atol=1e-7))[0]
            if matches.size == 0:
                raise ValueError(f"timestep {timestep} not in schedule")
            self._step_index = int(matches[0])
        if self._step_index + 1 >= self._sigmas.shape[0]:
            raise IndexError("scheduler step out of range")
        sigma_from_t = np.float32(1.0 - timestep)
        denoised = sample + sigma_from_t * model_output
        compute_dtype = (
            np.float32 if sample.dtype in (np.float16,) else sample.dtype
        )
        sigma = np.float32(self._sigmas[self._step_index]).astype(compute_dtype)
        sigma_next = np.float32(self._sigmas[self._step_index + 1]).astype(compute_dtype)
        ratio = sigma_next / sigma
        prev = ratio * sample.astype(compute_dtype) + (
            np.float64(1.0) - ratio
        ).astype(compute_dtype) * denoised.astype(compute_dtype)
        self._step_index += 1
        return prev.astype(sample.dtype)


def _is_valid_config(cfg: DiffusionAccelConfig) -> bool:
    return (
        math.isfinite(cfg.threshold)
        and cfg.threshold >= 0.0
        and math.isfinite(cfg.power)
        and cfg.power >= 0.0
        and math.isfinite(cfg.raic_gain)
        and cfg.raic_gain >= 0.0
        and math.isfinite(cfg.raic_gain_audio)
        and cfg.max_consecutive_reuse >= 0
        and cfg.warmup_full_steps >= 1
        and cfg.tail_full_steps >= 0
        and math.isfinite(cfg.sgve_beta_video)
        and cfg.sgve_beta_video >= 0.0
        and math.isfinite(cfg.sgve_beta_audio)
        and cfg.sgve_beta_audio >= 0.0
        and math.isfinite(cfg.audio_gate_weight)
        and cfg.audio_gate_weight >= 0.0
        and math.isfinite(cfg.alpha_max)
        and cfg.alpha_max > 0.0
        and math.isfinite(cfg.min_secant_norm_sq)
        and cfg.min_secant_norm_sq > 0.0
        and math.isfinite(cfg.eps)
        and cfg.eps > 0.0
    )


def _is_valid_schedule(schedule: np.ndarray) -> bool:
    if schedule.ndim != 1 or schedule.shape[0] < 2:
        return False
    if not np.all(np.isfinite(schedule)):
        return False
    return bool(np.all(np.diff(schedule) > 0.0))


def _is_finite_array(arr: Optional[np.ndarray]) -> bool:
    return arr is not None and arr.size > 0 and bool(np.all(np.isfinite(arr)))


def _array_bytes(arr: Optional[np.ndarray]) -> int:
    return 0 if arr is None else int(arr.nbytes)


def _slice_suffix(rows: np.ndarray, condition_rows: int) -> np.ndarray:
    if rows.ndim != 3:
        raise ValueError("rows must have shape [B, S, D]")
    if condition_rows < 0 or condition_rows >= rows.shape[1]:
        raise ValueError("condition_rows must leave at least one generated row")
    return rows[:, condition_rows:, :] if condition_rows > 0 else rows


class DiffusionAccelPolicyRef:
    """Reference per-request policy matching C++ DiffusionAccelPolicy."""

    def __init__(self) -> None:
        self._initialized: bool = False
        self._config_valid: bool = True
        self._request_id: str = ""
        self._config: DiffusionAccelConfig = DiffusionAccelConfig()
        self._t_video: np.ndarray = np.empty(0, dtype=np.float64)
        self._t_audio: np.ndarray = np.empty(0, dtype=np.float64)
        self._num_steps: int = 0
        self._cond_video: int = 0
        self._cond_audio: int = 0
        self._grid: tuple[int, int, int] = (0, 0, 0)
        self._sync_fn: Optional[Callable[[int, int], tuple[int, int]]] = None
        self._phase: StepPhase = StepPhase.IDLE
        self._active_step: int = -1
        self._active_branch: Branch = Branch.REFRESH
        self._active_reason: RefreshReason = RefreshReason.NONE
        self._active_gate_score: float = 0.0
        self._accumulated_gate_score: float = 0.0
        self._reuse_count_since_refresh: int = 0
        self._gate_prev_video: Optional[np.ndarray] = None
        self._gate_prev_audio: Optional[np.ndarray] = None
        self._freq_radius_pow: Optional[np.ndarray] = None
        self._video: _ModalityHistory = _ModalityHistory()
        self._audio: _ModalityHistory = _ModalityHistory()
        self._total_steps: int = 0
        self._full_dit_steps: int = 0
        self._reuse_steps: int = 0
        self._correction_count: int = 0
        self._peer_fallback_count: int = 0
        self._peak_cache_bytes: int = 0
        self._step_logs: list[StepLogEntry] = []
        self._current_log: Optional[StepLogEntry] = None
        self._totals_ms: dict[str, float] = {
            "gate_ms": 0.0,
            "sync_ms": 0.0,
            "forward_ms": 0.0,
            "estimate_ms": 0.0,
            "scheduler_ms": 0.0,
            "correction_ms": 0.0,
        }

    def initialize(
        self,
        request_id: str,
        config: DiffusionAccelConfig,
        t_video: Sequence[float],
        t_audio: Sequence[float],
        condition_rows_video: int,
        condition_rows_audio: int,
        target_spatial_grid: tuple[int, int, int],
        sync_fn: Optional[Callable[[int, int], tuple[int, int]]] = None,
    ) -> dict[str, object]:
        self.reset()
        tv = np.asarray(t_video, dtype=np.float64)
        ta = np.asarray(t_audio, dtype=np.float64)
        if tv.shape != ta.shape or tv.ndim != 1 or tv.shape[0] < 2:
            raise ValueError("t_video and t_audio must be 1D with matching length >= 2")
        if condition_rows_video < 0 or condition_rows_audio < 0:
            raise ValueError("condition row counts must be non-negative")
        self._request_id = request_id
        self._config = config
        self._t_video = tv
        self._t_audio = ta
        self._num_steps = int(tv.shape[0] - 1)
        self._cond_video = condition_rows_video
        self._cond_audio = condition_rows_audio
        self._grid = target_spatial_grid
        self._sync_fn = sync_fn
        self._initialized = True
        if not config.enabled:
            self._config_valid = True
            return {"request_id": request_id, "enabled": False, "cache_bytes": 0}
        grid_valid = all(dim > 0 for dim in target_spatial_grid)
        self._config_valid = (
            _is_valid_config(config)
            and _is_valid_schedule(tv)
            and _is_valid_schedule(ta)
            and grid_valid
        )
        return {
            "request_id": request_id,
            "enabled": True,
            "config_valid": self._config_valid,
            "num_steps": self._num_steps,
            "target_spatial_grid": target_spatial_grid,
        }

    def _ensure_freq_grid(self) -> None:
        if self._freq_radius_pow is not None:
            return
        gt, gh, gw = self._grid
        ft = np.fft.fftfreq(gt, d=1.0).astype(np.float32).reshape(gt, 1, 1)
        fh = np.fft.fftfreq(gh, d=1.0).astype(np.float32).reshape(1, gh, 1)
        fw = np.fft.rfftfreq(gw, d=1.0).astype(np.float32).reshape(1, 1, gw // 2 + 1)
        radius = np.sqrt(np.maximum(ft * ft + fh * fh + fw * fw, 0.0))
        self._freq_radius_pow = np.power(radius, self._config.power).astype(np.float32)[
            ..., None
        ]
        self._update_peak_bytes()

    def _compute_spectral_rel_l1(
        self,
        curr_suffix: np.ndarray,
        t_value: float,
        audio_suffix: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        if self._gate_prev_video is None or curr_suffix.shape != self._gate_prev_video.shape:
            return None
        gt, gh, gw = self._grid
        if curr_suffix.shape[0] != 1 or curr_suffix.shape[1] != gt * gh * gw:
            return None
        a_k = float(t_value)
        b_k = 1.0 - a_k
        if not (math.isfinite(a_k) and math.isfinite(b_k)) or a_k <= self._config.eps or b_k < 0.0:
            return None
        self._ensure_freq_grid()
        assert self._freq_radius_pow is not None
        filt = a_k / (a_k * a_k + (b_k * b_k) * self._freq_radius_pow)
        filt_norm = filt / (float(np.mean(filt)) + self._config.eps)
        channels = curr_suffix.shape[2]
        curr_grid = curr_suffix.astype(np.float32).reshape(gt, gh, gw, channels)
        prev_grid = self._gate_prev_video.astype(np.float32).reshape(gt, gh, gw, channels)
        if self._config.use_3d_fft:
            fft_size = (gt, gh, gw)
            prev_filt = np.fft.irfftn(
                np.fft.rfftn(prev_grid, s=fft_size, axes=(0, 1, 2)) * filt_norm,
                s=fft_size,
                axes=(0, 1, 2),
            )
            diff_filt = np.fft.irfftn(
                np.fft.rfftn(curr_grid - prev_grid, s=fft_size, axes=(0, 1, 2))
                * filt_norm,
                s=fft_size,
                axes=(0, 1, 2),
            )
            num = float(np.abs(diff_filt).sum())
            denom = float(np.abs(prev_filt).sum()) + self._config.eps
        else:
            num = float(np.abs(curr_grid - prev_grid).sum())
            denom = float(np.abs(prev_grid).sum()) + self._config.eps
        rel_l1 = num / denom
        if not math.isfinite(rel_l1) or rel_l1 < 0.0:
            return None
        if (
            self._config.audio_gate_weight > 0.0
            and audio_suffix is not None
            and self._gate_prev_audio is not None
        ):
            if audio_suffix.shape != self._gate_prev_audio.shape:
                return None
            curr_a = audio_suffix.astype(np.float32)
            prev_a = self._gate_prev_audio.astype(np.float32)
            num_a = float(np.abs(curr_a - prev_a).sum())
            denom_a = float(np.abs(prev_a).sum()) + self._config.eps
            rel_l1_a = num_a / denom_a
            if not math.isfinite(rel_l1_a) or rel_l1_a < 0.0:
                return None
            rel_l1 += self._config.audio_gate_weight * rel_l1_a
        return rel_l1

    def _compute_sgve_alpha(
        self, history: _ModalityHistory, curr_suffix: np.ndarray, curr_t: float
    ) -> tuple[Optional[float], RefreshReason]:
        if not (history.has_prev and history.has_curr):
            return None, RefreshReason.CACHE_NOT_READY
        assert history.prev_x is not None and history.curr_x is not None
        assert history.prev_v is not None and history.curr_v is not None
        dt_secant = history.curr_t - history.prev_t
        dt_curr = curr_t - history.curr_t
        if (
            not math.isfinite(dt_secant)
            or not math.isfinite(dt_curr)
            or dt_secant <= self._config.eps
            or dt_curr < 0.0
        ):
            return None, RefreshReason.INVALID_TIMESTEP
        if (
            curr_suffix.shape != history.curr_x.shape
            or history.curr_x.shape != history.prev_x.shape
            or history.curr_v.shape != history.prev_v.shape
        ):
            return None, RefreshReason.INVALID_STATE
        dx_secant = history.curr_x - history.prev_x
        dx_curr = curr_suffix.astype(np.float32) - history.curr_x
        norm_sq = float(np.sum(dx_secant.astype(np.float64) ** 2))
        if not math.isfinite(norm_sq) or norm_sq <= self._config.min_secant_norm_sq:
            return None, RefreshReason.INVALID_ESTIMATE
        dot_val = float(
            np.sum(dx_curr.astype(np.float64) * dx_secant.astype(np.float64))
        )
        alpha = dot_val / norm_sq
        if not math.isfinite(alpha):
            return None, RefreshReason.INVALID_ESTIMATE
        time_ratio = dt_curr / dt_secant
        max_allowed = self._config.alpha_max * max(1.0, abs(time_ratio))
        if abs(alpha) > max_allowed:
            return None, RefreshReason.INVALID_ESTIMATE
        return alpha, RefreshReason.NONE

    def _compute_sgve_velocity(
        self,
        history: _ModalityHistory,
        curr_suffix: np.ndarray,
        curr_t: float,
        alpha: float,
        beta: float,
    ) -> Optional[np.ndarray]:
        assert history.curr_v is not None and history.prev_v is not None
        assert history.curr_x is not None and history.prev_x is not None
        if self._config.use_denoised_x0_extrap:
            sigma_curr = 1.0 - curr_t
            sigma_prev_a = 1.0 - history.prev_t
            sigma_curr_a = 1.0 - history.curr_t
            if (
                not (
                    math.isfinite(sigma_curr)
                    and math.isfinite(sigma_prev_a)
                    and math.isfinite(sigma_curr_a)
                )
                or sigma_curr <= self._config.eps
            ):
                return None
            x1_curr = history.curr_x + np.float32(sigma_curr_a) * history.curr_v
            if beta == 0.0:
                x1_est = x1_curr
            else:
                x1_prev = history.prev_x + np.float32(sigma_prev_a) * history.prev_v
                x1_est = x1_curr + np.float32(beta * alpha) * (x1_curr - x1_prev)
            est = (x1_est - curr_suffix.astype(np.float32)) / np.float32(sigma_curr)
            return est.astype(np.float32) if _is_finite_array(est) else None
        if beta == 0.0:
            est = history.curr_v.astype(np.float32)
        else:
            est = (
                history.curr_v
                + np.float32(beta * alpha) * (history.curr_v - history.prev_v)
            ).astype(np.float32)
        return est if _is_finite_array(est) else None

    def before_step(
        self,
        step: int,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        dit_forward_fn: Callable[[], tuple[np.ndarray, np.ndarray]],
    ) -> BeforeStepResult:
        if not self._initialized:
            raise RuntimeError("initialize must be called first")
        if self._phase != StepPhase.IDLE:
            raise RuntimeError("before_step called out of order")
        if not (0 <= step < self._num_steps):
            raise IndexError("step out of range")
        self._active_step = step
        self._active_gate_score = 0.0
        self._video.clear_temp()
        self._audio.clear_temp()
        self._current_log = StepLogEntry(
            step=step,
            branch=Branch.REFRESH.value,
            reason=RefreshReason.NONE.value,
            video_t=float(self._t_video[step]),
            audio_t=float(self._t_audio[step]),
            gate_score=0.0,
            accumulated_gate_score=self._accumulated_gate_score,
            video_alpha=0.0,
            audio_alpha=0.0,
            correction_applied_video=False,
            correction_applied_audio=False,
            gate_ms=0.0,
            sync_ms=0.0,
            forward_ms=0.0,
            estimate_ms=0.0,
            scheduler_ms=0.0,
            correction_ms=0.0,
            active_cache_bytes=0,
        )

        if not self._config.enabled:
            self._active_branch = Branch.REFRESH
            self._active_reason = RefreshReason.DISABLED
            t0 = time.perf_counter()
            vv, va = dit_forward_fn()
            fwd_ms = (time.perf_counter() - t0) * 1000.0
            self._phase = StepPhase.BEFORE_DONE
            self._current_log.reason = RefreshReason.DISABLED.value
            self._current_log.forward_ms = fwd_ms
            return BeforeStepResult(
                branch=Branch.REFRESH,
                reason=RefreshReason.DISABLED,
                video_velocity=vv,
                audio_velocity=va,
                forward_ms=fwd_ms,
            )

        video_suffix = _slice_suffix(video_rows, self._cond_video)
        audio_suffix = _slice_suffix(audio_rows, self._cond_audio)
        gate_t0 = time.perf_counter()
        local_force = 0
        local_want = 0
        local_reason = RefreshReason.NONE
        dt_v = float(self._t_video[step + 1] - self._t_video[step])
        dt_a = float(self._t_audio[step + 1] - self._t_audio[step])

        if not self._config_valid:
            local_force = 1
            local_reason = RefreshReason.INVALID_CONFIG
        elif step < self._config.warmup_full_steps:
            local_force = 1
            local_reason = RefreshReason.WARMUP_INITIAL
        elif (
            self._config.force_last_step_refresh
            and step >= self._num_steps - max(1, self._config.tail_full_steps)
        ):
            local_force = 1
            local_reason = RefreshReason.FORCE_LAST_STEP
        elif not (math.isfinite(dt_v) and math.isfinite(dt_a) and dt_v > 0.0 and dt_a > 0.0):
            local_force = 1
            local_reason = RefreshReason.INVALID_TIMESTEP
        elif not (_is_finite_array(video_suffix) and _is_finite_array(audio_suffix)):
            local_force = 1
            local_reason = RefreshReason.INVALID_STATE
        elif not (
            self._video.has_prev
            and self._video.has_curr
            and self._audio.has_prev
            and self._audio.has_curr
        ):
            local_force = 1
            local_reason = RefreshReason.CACHE_NOT_READY
        elif (
            self._config.max_consecutive_reuse > 0
            and self._reuse_count_since_refresh >= self._config.max_consecutive_reuse
        ):
            local_want = 1
            local_reason = RefreshReason.MAX_CONSECUTIVE_REUSE
        else:
            rel_l1 = self._compute_spectral_rel_l1(
                video_suffix, float(self._t_video[step]), audio_suffix=audio_suffix
            )
            if rel_l1 is None:
                local_force = 1
                local_reason = RefreshReason.INVALID_STATE
            else:
                self._active_gate_score = rel_l1
                if self._accumulated_gate_score + rel_l1 >= self._config.threshold:
                    local_want = 1
                    local_reason = RefreshReason.SPECTRAL_GATE
                else:
                    alpha_v, r_v = self._compute_sgve_alpha(
                        self._video, video_suffix, float(self._t_video[step])
                    )
                    if alpha_v is None:
                        local_force = 1
                        local_reason = r_v
                    else:
                        alpha_a, r_a = self._compute_sgve_alpha(
                            self._audio, audio_suffix, float(self._t_audio[step])
                        )
                        if alpha_a is None:
                            local_force = 1
                            local_reason = r_a
                        else:
                            est_v = self._compute_sgve_velocity(
                                self._video,
                                video_suffix,
                                float(self._t_video[step]),
                                alpha_v,
                                self._config.sgve_beta_video,
                            )
                            est_a = self._compute_sgve_velocity(
                                self._audio,
                                audio_suffix,
                                float(self._t_audio[step]),
                                alpha_a,
                                self._config.sgve_beta_audio,
                            )
                            if est_v is None or est_a is None:
                                local_force = 1
                                local_reason = RefreshReason.INVALID_ESTIMATE
                            else:
                                self._video.pending_alpha = alpha_v
                                self._video.pending_extrap = est_v
                                self._audio.pending_alpha = alpha_a
                                self._audio.pending_extrap = est_a
        gate_ms = (time.perf_counter() - gate_t0) * 1000.0

        sync_t0 = time.perf_counter()
        if self._sync_fn is not None:
            g_force, g_want = self._sync_fn(local_force, local_want)
        else:
            g_force, g_want = local_force, local_want
        sync_ms = (time.perf_counter() - sync_t0) * 1000.0

        fwd_ms = 0.0
        vv_out: Optional[np.ndarray] = None
        va_out: Optional[np.ndarray] = None
        if g_force != 0 or g_want != 0:
            self._active_branch = Branch.REFRESH
            if local_force != 0 or local_want != 0:
                self._active_reason = local_reason
            else:
                self._active_reason = RefreshReason.PEER_FALLBACK
                self._peer_fallback_count += 1
            self._video.clear_temp()
            self._audio.clear_temp()
            f_t0 = time.perf_counter()
            vv_out, va_out = dit_forward_fn()
            fwd_ms = (time.perf_counter() - f_t0) * 1000.0
        else:
            self._active_branch = Branch.REUSE
            self._active_reason = RefreshReason.NONE
            self._accumulated_gate_score += self._active_gate_score

        self._totals_ms["gate_ms"] += gate_ms
        self._totals_ms["sync_ms"] += sync_ms
        self._totals_ms["forward_ms"] += fwd_ms
        self._current_log.branch = self._active_branch.value
        self._current_log.reason = self._active_reason.value
        self._current_log.gate_score = self._active_gate_score
        self._current_log.accumulated_gate_score = self._accumulated_gate_score
        self._current_log.gate_ms = gate_ms
        self._current_log.sync_ms = sync_ms
        self._current_log.forward_ms = fwd_ms
        self._phase = StepPhase.BEFORE_DONE
        self._update_peak_bytes()
        return BeforeStepResult(
            branch=self._active_branch,
            reason=self._active_reason,
            video_velocity=vv_out,
            audio_velocity=va_out,
            gate_score=self._active_gate_score,
            accumulated_gate_score=self._accumulated_gate_score,
            gate_ms=gate_ms,
            sync_ms=sync_ms,
            forward_ms=fwd_ms,
        )

    def after_step(
        self,
        step: int,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        v_video_true: Optional[np.ndarray],
        v_audio_true: Optional[np.ndarray],
    ) -> AfterStepResult:
        if self._phase != StepPhase.BEFORE_DONE or step != self._active_step:
            raise RuntimeError("after_step called out of order")
        if not self._config.enabled:
            assert v_video_true is not None and v_audio_true is not None
            self._phase = StepPhase.AFTER_DONE
            return AfterStepResult(video_velocity=v_video_true, audio_velocity=v_audio_true)

        est_t0 = time.perf_counter()
        video_suffix = _slice_suffix(video_rows, self._cond_video)
        audio_suffix = _slice_suffix(audio_rows, self._cond_audio)
        tv = float(self._t_video[step])
        ta = float(self._t_audio[step])
        dt_v = float(self._t_video[step + 1] - tv)
        dt_a = float(self._t_audio[step + 1] - ta)

        has_corr_v = False
        has_corr_a = False
        alpha_v = 0.0
        alpha_a = 0.0

        if self._active_branch == Branch.REFRESH:
            if v_video_true is None or v_audio_true is None:
                raise ValueError("REFRESH branch requires true velocities")
            vv_suffix = _slice_suffix(v_video_true, self._cond_video).astype(np.float32)
            va_suffix = _slice_suffix(v_audio_true, self._cond_audio).astype(np.float32)
            if not (_is_finite_array(vv_suffix) and _is_finite_array(va_suffix)):
                raise ValueError("true DiT velocities must be finite")

            def _prepare_raic(
                history: _ModalityHistory,
                curr_x_suffix: np.ndarray,
                v_true_suffix: np.ndarray,
                curr_t: float,
                sgve_beta: float,
                raic_gain: float,
            ) -> tuple[bool, float]:
                history.pending_correction = None
                if (
                    raic_gain == 0.0
                    or history.reuse_count_since_refresh <= 0
                    or not history.has_prev
                    or not history.has_curr
                ):
                    return False, 0.0
                dt_span = curr_t - history.last_anchor_t
                if (
                    not math.isfinite(dt_span)
                    or dt_span <= self._config.eps
                    or history.weighted_dt_sum <= 0.0
                ):
                    return False, 0.0
                alpha, _ = self._compute_sgve_alpha(history, curr_x_suffix, curr_t)
                if alpha is None:
                    return False, 0.0
                v_extrap = self._compute_sgve_velocity(
                    history, curr_x_suffix, curr_t, alpha, sgve_beta
                )
                if v_extrap is None or not _is_finite_array(v_extrap):
                    return False, 0.0
                integral_weight = history.weighted_dt_sum / dt_span
                corr = (
                    np.float32(-raic_gain * integral_weight)
                    * (v_extrap - v_true_suffix)
                ).astype(np.float32)
                if not _is_finite_array(corr):
                    return False, 0.0
                history.pending_correction = corr.copy()
                return True, alpha

            eff_raic_audio = (
                self._config.raic_gain_audio
                if self._config.raic_gain_audio >= 0.0
                else self._config.raic_gain
            )
            has_corr_v, alpha_v = _prepare_raic(
                self._video,
                video_suffix,
                vv_suffix,
                tv,
                self._config.sgve_beta_video,
                self._config.raic_gain,
            )
            has_corr_a, alpha_a = _prepare_raic(
                self._audio,
                audio_suffix,
                va_suffix,
                ta,
                self._config.sgve_beta_audio,
                eff_raic_audio,
            )

            def _commit_anchor(
                history: _ModalityHistory,
                curr_x_suffix: np.ndarray,
                v_true_suffix: np.ndarray,
                curr_t: float,
            ) -> None:
                if history.has_curr:
                    history.prev_x = history.curr_x
                    history.prev_v = history.curr_v
                    history.prev_t = history.curr_t
                    history.has_prev = True
                history.curr_x = curr_x_suffix.astype(np.float32).copy()
                history.curr_v = v_true_suffix.astype(np.float32).copy()
                history.curr_t = curr_t
                history.has_curr = True
                history.last_anchor_t = curr_t
                history.weighted_dt_sum = 0.0
                history.reuse_count_since_refresh = 0

            _commit_anchor(self._video, video_suffix, vv_suffix, tv)
            _commit_anchor(self._audio, audio_suffix, va_suffix, ta)
            self._accumulated_gate_score = 0.0
            self._reuse_count_since_refresh = 0
            self._full_dit_steps += 1
            vv_out = v_video_true
            va_out = v_audio_true
        else:
            assert (
                self._video.pending_extrap is not None
                and self._audio.pending_extrap is not None
                and self._video.pending_alpha is not None
                and self._audio.pending_alpha is not None
            )
            alpha_v = self._video.pending_alpha
            alpha_a = self._audio.pending_alpha
            vv_out = self._video.pending_extrap.astype(video_suffix.dtype, copy=False)
            va_out = self._audio.pending_extrap.astype(audio_suffix.dtype, copy=False)
            self._video.weighted_dt_sum += dt_v * (tv - self._video.last_anchor_t)
            self._audio.weighted_dt_sum += dt_a * (ta - self._audio.last_anchor_t)
            self._video.reuse_count_since_refresh += 1
            self._audio.reuse_count_since_refresh += 1
            self._reuse_count_since_refresh += 1
            self._reuse_steps += 1
            self._video.pending_extrap = None
            self._video.pending_alpha = None
            self._audio.pending_extrap = None
            self._audio.pending_alpha = None

        self._gate_prev_video = video_suffix.astype(np.float32).copy()
        if self._config.audio_gate_weight > 0.0:
            self._gate_prev_audio = audio_suffix.astype(np.float32).copy()
        self._video.trajectory_step += 1
        self._audio.trajectory_step += 1
        self._total_steps += 1
        est_ms = (time.perf_counter() - est_t0) * 1000.0
        self._totals_ms["estimate_ms"] += est_ms
        assert self._current_log is not None
        self._current_log.video_alpha = alpha_v
        self._current_log.audio_alpha = alpha_a
        self._current_log.estimate_ms = est_ms
        self._phase = StepPhase.AFTER_DONE
        self._update_peak_bytes()
        return AfterStepResult(
            video_velocity=vv_out,
            audio_velocity=va_out,
            has_video_correction=has_corr_v,
            has_audio_correction=has_corr_a,
            estimate_ms=est_ms,
            video_alpha=alpha_v,
            audio_alpha=alpha_a,
        )

    def scheduler_step(
        self,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        v_video: np.ndarray,
        v_audio: np.ndarray,
        video_timestep: float,
        audio_timestep: float,
        video_scheduler_fn: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
        audio_scheduler_fn: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._phase != StepPhase.AFTER_DONE:
            raise RuntimeError("scheduler_step called out of order")
        t0 = time.perf_counter()
        v_suffix = _slice_suffix(video_rows, self._cond_video)
        a_suffix = _slice_suffix(audio_rows, self._cond_audio)
        vv_gen = v_video if v_video.shape[1] == v_suffix.shape[1] else _slice_suffix(v_video, self._cond_video)
        va_gen = v_audio if v_audio.shape[1] == a_suffix.shape[1] else _slice_suffix(v_audio, self._cond_audio)
        next_v = video_scheduler_fn(vv_gen, video_timestep, v_suffix)
        next_a = audio_scheduler_fn(va_gen, audio_timestep, a_suffix)
        if self._cond_video > 0:
            video_rows = video_rows.copy()
            video_rows[:, self._cond_video :, :] = next_v
        else:
            video_rows = next_v
        if self._cond_audio > 0:
            audio_rows = audio_rows.copy()
            audio_rows[:, self._cond_audio :, :] = next_a
        else:
            audio_rows = next_a
        sched_ms = (time.perf_counter() - t0) * 1000.0
        self._totals_ms["scheduler_ms"] += sched_ms
        assert self._current_log is not None
        self._current_log.scheduler_ms = sched_ms
        self._phase = StepPhase.SCHEDULER_DONE
        return video_rows, audio_rows

    def apply_correction(
        self, video_rows: np.ndarray, audio_rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, ApplyCorrectionResult]:
        if self._phase != StepPhase.SCHEDULER_DONE:
            raise RuntimeError("apply_correction called out of order")
        if not self._config.enabled:
            self._phase = StepPhase.CORRECTION_DONE
            return video_rows, audio_rows, ApplyCorrectionResult()
        t0 = time.perf_counter()
        applied_v = False
        applied_a = False
        if self._video.pending_correction is not None:
            video_rows = video_rows.copy()
            v_suffix = _slice_suffix(video_rows, self._cond_video)
            v_suffix[...] = v_suffix + self._video.pending_correction.astype(v_suffix.dtype)
            self._video.pending_correction = None
            applied_v = True
        if self._audio.pending_correction is not None:
            audio_rows = audio_rows.copy()
            a_suffix = _slice_suffix(audio_rows, self._cond_audio)
            a_suffix[...] = a_suffix + self._audio.pending_correction.astype(a_suffix.dtype)
            self._audio.pending_correction = None
            applied_a = True
        if applied_v or applied_a:
            self._correction_count += 1
        corr_ms = (time.perf_counter() - t0) * 1000.0
        self._totals_ms["correction_ms"] += corr_ms
        assert self._current_log is not None
        self._current_log.correction_applied_video = applied_v
        self._current_log.correction_applied_audio = applied_a
        self._current_log.correction_ms = corr_ms
        self._phase = StepPhase.CORRECTION_DONE
        return video_rows, audio_rows, ApplyCorrectionResult(applied_v, applied_a, corr_ms)

    def verify_step(
        self,
        step: int,
        video_scheduler_step_index: int,
        audio_scheduler_step_index: int,
    ) -> None:
        if self._phase != StepPhase.CORRECTION_DONE or step != self._active_step:
            raise RuntimeError("verify_step called out of order")
        expected = step + 1
        if video_scheduler_step_index != expected:
            raise AssertionError(
                f"video scheduler step mismatch: {video_scheduler_step_index} != {expected}"
            )
        if audio_scheduler_step_index != expected:
            raise AssertionError(
                f"audio scheduler step mismatch: {audio_scheduler_step_index} != {expected}"
            )
        if self._config.enabled:
            if self._video.trajectory_step != expected:
                raise AssertionError(
                    f"video trajectory mismatch: {self._video.trajectory_step} != {expected}"
                )
            if self._audio.trajectory_step != expected:
                raise AssertionError(
                    f"audio trajectory mismatch: {self._audio.trajectory_step} != {expected}"
                )
        assert self._current_log is not None
        self._current_log.active_cache_bytes = self.active_cache_bytes()
        if self._config.log_steps:
            self._step_logs.append(self._current_log)
        self._phase = StepPhase.IDLE
        self._active_step = -1

    def reset(self) -> None:
        self._initialized = False
        self._config_valid = True
        self._request_id = ""
        self._config = DiffusionAccelConfig()
        self._t_video = np.empty(0, dtype=np.float64)
        self._t_audio = np.empty(0, dtype=np.float64)
        self._num_steps = 0
        self._cond_video = 0
        self._cond_audio = 0
        self._grid = (0, 0, 0)
        self._sync_fn = None
        self._phase = StepPhase.IDLE
        self._active_step = -1
        self._active_branch = Branch.REFRESH
        self._active_reason = RefreshReason.NONE
        self._active_gate_score = 0.0
        self._accumulated_gate_score = 0.0
        self._reuse_count_since_refresh = 0
        self._gate_prev_video = None
        self._gate_prev_audio = None
        self._freq_radius_pow = None
        self._video.clear()
        self._audio.clear()
        self._total_steps = 0
        self._full_dit_steps = 0
        self._reuse_steps = 0
        self._correction_count = 0
        self._peer_fallback_count = 0
        self._peak_cache_bytes = 0
        self._step_logs.clear()
        self._current_log = None
        for key in self._totals_ms:
            self._totals_ms[key] = 0.0

    def active_cache_bytes(self) -> int:
        return sum(
            _array_bytes(x)
            for x in (
                self._gate_prev_video,
                self._gate_prev_audio,
                self._freq_radius_pow,
                self._video.prev_x,
                self._video.prev_v,
                self._video.curr_x,
                self._video.curr_v,
                self._video.pending_correction,
                self._video.pending_extrap,
                self._audio.prev_x,
                self._audio.prev_v,
                self._audio.curr_x,
                self._audio.curr_v,
                self._audio.pending_correction,
                self._audio.pending_extrap,
            )
        )

    def _update_peak_bytes(self) -> None:
        self._peak_cache_bytes = max(self._peak_cache_bytes, self.active_cache_bytes())

    @property
    def step_logs(self) -> list[StepLogEntry]:
        return list(self._step_logs)

    @property
    def summary(self) -> dict[str, object]:
        return {
            "request_id": self._request_id,
            "enabled": self._config.enabled,
            "total_steps": self._total_steps,
            "full_dit_steps": self._full_dit_steps,
            "reuse_steps": self._reuse_steps,
            "correction_count": self._correction_count,
            "peer_fallback_count": self._peer_fallback_count,
            "peak_cache_bytes": self._peak_cache_bytes,
            "active_cache_bytes": self.active_cache_bytes(),
            **self._totals_ms,
        }
