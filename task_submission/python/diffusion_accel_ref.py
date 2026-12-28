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
"""Independent NumPy reference for the xLLM MiniMax-H3 acceleration strategy.

This mirrors xllm/core/framework/diffusion_accel/diffusion_accel_strategy.{h,cpp}
for offline verification on a machine without Ascend NPU or LibTorch. It is a
mathematical reference, not a performance model.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Callable, Optional, Sequence

import numpy as np

MIN_SECANT_NORM_SQ = 1e-12
SECANT_SCALE_LIMIT = 4.0


class Branch(str, Enum):
    REFRESH = "refresh"
    REUSE = "reuse"


class Reason(str, Enum):
    NONE = "none"
    DISABLED = "disabled"
    WARMUP = "warmup"
    TAIL = "tail"
    SPECTRAL_GATE = "spectral_gate"
    MAX_REUSE = "max_reuse"
    CACHE_NOT_READY = "cache_not_ready"
    INVALID_OPTIONS = "invalid_options"
    INVALID_TIMESTEP = "invalid_timestep"
    INVALID_STATE = "invalid_state"
    INVALID_ESTIMATE = "invalid_estimate"
    PEER_REFRESH = "peer_refresh"
    ERROR_BUDGET = "error_budget"


class Stage(str, Enum):
    IDLE = "idle"
    BEFORE_DONE = "before_done"
    AFTER_DONE = "after_done"
    SCHEDULER_DONE = "scheduler_done"
    CORRECTION_DONE = "correction_done"


@dataclass
class Options:
    enabled: bool = False
    threshold: float = 0.3
    power: float = 3.0
    raic_gain: float = 1.0
    velocity_gain: float = 0.5
    error_budget: float = 0.0
    warmup_steps: int = 1
    tail_steps: int = 1
    max_reuse_steps: int = 0
    log_steps: bool = False
    eps: float = 1e-6


@dataclass
class BeforeResult:
    branch: Branch
    reason: Reason
    video_velocity: Optional[np.ndarray] = None
    audio_velocity: Optional[np.ndarray] = None
    spectral_score: float = 0.0
    accumulated_score: float = 0.0


@dataclass
class AfterResult:
    video_velocity: np.ndarray
    audio_velocity: np.ndarray
    has_video_correction: bool = False
    has_audio_correction: bool = False
    video_scale: float = 0.0
    audio_scale: float = 0.0


@dataclass
class ApplyResult:
    applied_video: bool = False
    applied_audio: bool = False


@dataclass
class StepLog:
    step: int
    branch: str
    reason: str
    video_t: float
    audio_t: float
    spectral_score: float
    accumulated_score: float
    corrected_video: bool
    corrected_audio: bool


@dataclass
class _Track:
    has_previous: bool = False
    has_latest: bool = False
    previous_t: float = 0.0
    latest_t: float = 0.0
    previous_x: Optional[np.ndarray] = None
    previous_v: Optional[np.ndarray] = None
    latest_x: Optional[np.ndarray] = None
    latest_v: Optional[np.ndarray] = None
    reuse_in_segment: int = 0
    reuse_time_sum: float = 0.0
    pending_delta: Optional[np.ndarray] = None
    trajectory_step: int = 0

    def clear_pending(self) -> None:
        self.pending_delta = None

    def clear(self) -> None:
        self.has_previous = False
        self.has_latest = False
        self.previous_t = 0.0
        self.latest_t = 0.0
        self.previous_x = None
        self.previous_v = None
        self.latest_x = None
        self.latest_v = None
        self.reuse_in_segment = 0
        self.reuse_time_sum = 0.0
        self.trajectory_step = 0
        self.clear_pending()


def build_time_grid(num_steps: int, shift: float) -> np.ndarray:
    """Build the solver time grid t = 1 - sigma of length num_steps + 1."""
    if num_steps < 1 or shift <= 0.0:
        raise ValueError("num_steps must be >= 1 and shift must be positive")
    base = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)
    sigma = (shift * base / (1.0 + (shift - 1.0) * base)).astype(np.float32)
    return (1.0 - sigma).astype(np.float64)


class ReferenceScheduler:
    """Euler scheduler matching the native MiniMax-H3 scheduler update."""

    def __init__(self, shift: float = 12.0) -> None:
        self.shift = float(shift)
        self._sigmas: Optional[np.ndarray] = None
        self._timesteps: Optional[np.ndarray] = None
        self.step_index = -1

    def set_timesteps(self, num_steps: int) -> None:
        base = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)
        self._sigmas = (
            self.shift * base / (1.0 + (self.shift - 1.0) * base)
        ).astype(np.float32)
        self._timesteps = (1.0 - self._sigmas[:-1]).astype(np.float32)
        self.step_index = -1

    @property
    def timesteps(self) -> np.ndarray:
        if self._timesteps is None:
            raise RuntimeError("timesteps not initialized")
        return self._timesteps

    def step(
        self, velocity: np.ndarray, timestep: float, sample: np.ndarray
    ) -> np.ndarray:
        if self._sigmas is None or self._timesteps is None:
            raise RuntimeError("scheduler not initialized")
        if self.step_index < 0:
            matches = np.nonzero(np.isclose(self._timesteps, timestep, rtol=0, atol=1e-7))[0]
            if matches.size == 0:
                raise ValueError("timestep not in schedule")
            self.step_index = int(matches[0])
        if self.step_index + 1 >= self._sigmas.shape[0]:
            raise IndexError("scheduler step out of range")
        sigma = self._sigmas[self.step_index]
        sigma_next = self._sigmas[self.step_index + 1]
        ratio = np.float32(sigma_next / sigma)
        denoised = sample + np.float32(1.0 - timestep) * velocity
        out = ratio * sample + (np.float32(1.0) - ratio) * denoised
        self.step_index += 1
        return out.astype(sample.dtype)


def _finite(array: Optional[np.ndarray]) -> bool:
    return array is not None and array.size > 0 and bool(np.isfinite(array).all())


def _suffix(rows: np.ndarray, condition_rows: int) -> np.ndarray:
    if rows.ndim != 3:
        raise ValueError("rows must have shape [B, S, D]")
    if condition_rows < 0 or condition_rows >= rows.shape[1]:
        raise ValueError("condition_rows must leave generated rows")
    return rows[:, condition_rows:, :] if condition_rows > 0 else rows


def _nbytes(array: Optional[np.ndarray]) -> int:
    return 0 if array is None else int(array.nbytes)


def _options_valid(options: Options) -> bool:
    if not math.isfinite(options.threshold) or options.threshold < 0.0:
        return False
    if not math.isfinite(options.power) or options.power < 0.0:
        return False
    if not math.isfinite(options.raic_gain) or options.raic_gain < 0.0:
        return False
    if not math.isfinite(options.velocity_gain) or options.velocity_gain < 0.0:
        return False
    if not math.isfinite(options.error_budget) or options.error_budget < 0.0:
        return False
    if not math.isfinite(options.eps) or options.eps <= 0.0:
        return False
    return (
        options.warmup_steps >= 0
        and options.tail_steps >= 0
        and options.max_reuse_steps >= 0
    )


def _schedule_valid(times: Sequence[float]) -> bool:
    values = [float(v) for v in times]
    if len(values) < 2:
        return False
    for index, value in enumerate(values):
        if not math.isfinite(value):
            return False
        if index > 0 and value <= values[index - 1]:
            return False
    return True


class DiffusionAccelReference:
    """Per-request reference strategy with the same five-stage order as C++."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.options_valid = True
        self.request_id = ""
        self.options = Options()
        self.video_t = np.empty(0, dtype=np.float64)
        self.audio_t = np.empty(0, dtype=np.float64)
        self.num_steps = 0
        self.video_condition_rows = 0
        self.audio_condition_rows = 0
        self.grid = (0, 0, 0)
        self.stage = Stage.IDLE
        self.active_step = -1
        self.branch = Branch.REFRESH
        self.reason = Reason.NONE
        self.spectral_score = 0.0
        self.accumulated_score = 0.0
        self.consecutive_reuse = 0
        self.residual_ema = 0.0
        self.has_residual_ema = False
        self.gate_reference_video: Optional[np.ndarray] = None
        self.spectral_weight: Optional[np.ndarray] = None
        self.video_track = _Track()
        self.audio_track = _Track()
        self._sync_fn = None
        self.total_steps = 0
        self.full_steps = 0
        self.reuse_steps = 0
        self.correction_steps = 0
        self.peer_refresh_steps = 0
        self.peak_cache_bytes = 0
        self._step_logs: list[StepLog] = []

    def initialize(
        self,
        request_id: str,
        options: Options,
        video_t: Sequence[float],
        audio_t: Sequence[float],
        video_condition_rows: int,
        audio_condition_rows: int,
        grid: tuple[int, int, int],
        sync_fn: Optional[Callable[[int, int], tuple[int, int]]] = None,
    ) -> None:
        self.reset()
        self.request_id = request_id
        self.options = options
        self.video_t = np.asarray(video_t, dtype=np.float64)
        self.audio_t = np.asarray(audio_t, dtype=np.float64)
        if self.video_t.shape != self.audio_t.shape or self.video_t.ndim != 1:
            raise ValueError("video_t and audio_t must be 1D with equal length")
        if self.video_t.size < 2:
            raise ValueError("time grid must contain at least two points")
        if video_condition_rows < 0 or audio_condition_rows < 0:
            raise ValueError("condition rows must be non-negative")
        self.video_condition_rows = int(video_condition_rows)
        self.audio_condition_rows = int(audio_condition_rows)
        self.grid = tuple(int(v) for v in grid)
        self._sync_fn = sync_fn
        self.num_steps = int(self.video_t.size - 1)
        self.initialized = True
        if not options.enabled:
            self.options_valid = True
            return
        self.options_valid = (
            _options_valid(options)
            and _schedule_valid(self.video_t)
            and _schedule_valid(self.audio_t)
            and all(dim > 0 for dim in self.grid)
        )

    # -- cache accounting -------------------------------------------------
    def active_cache_bytes(self) -> int:
        total = _nbytes(self.gate_reference_video) + _nbytes(self.spectral_weight)
        for track in (self.video_track, self.audio_track):
            total += sum(
                _nbytes(tensor)
                for tensor in (
                    track.previous_x,
                    track.previous_v,
                    track.latest_x,
                    track.latest_v,
                    track.pending_delta,
                )
            )
        return total

    def _refresh_peak(self) -> None:
        self.peak_cache_bytes = max(self.peak_cache_bytes, self.active_cache_bytes())

    def summary(self) -> dict[str, int]:
        return {
            "total_steps": self.total_steps,
            "full_steps": self.full_steps,
            "reuse_steps": self.reuse_steps,
            "corrections": self.correction_steps,
            "peer_refresh": self.peer_refresh_steps,
            "peak_cache_bytes": self.peak_cache_bytes,
            "active_cache_bytes": self.active_cache_bytes(),
        }

    @property
    def step_logs(self) -> list[StepLog]:
        return list(self._step_logs)

    # -- spectral gate ----------------------------------------------------
    def _build_spectral_weight(self) -> np.ndarray:
        if self.spectral_weight is not None:
            return self.spectral_weight
        frames, height, width = self.grid
        # Spatial Nyquist frequency is scaled to radius 1.0.
        ft = (2.0 * np.fft.fftfreq(frames, d=1.0)).reshape(frames, 1, 1)
        fh = (2.0 * np.fft.fftfreq(height, d=1.0)).reshape(1, height, 1)
        fw = (2.0 * np.fft.rfftfreq(width, d=1.0)).reshape(1, 1, width // 2 + 1)
        radius = np.sqrt(ft**2 + fh**2 + fw**2)
        weight = (1.0 / (1.0 + radius**self.options.power)).astype(np.float32)
        weight = weight / (weight.mean() + np.float32(self.options.eps))
        self.spectral_weight = weight[..., None]
        self._refresh_peak()
        return self.spectral_weight

    def _spectral_change(
        self, video_suffix: np.ndarray, solver_t: float
    ) -> tuple[bool, float]:
        if self.gate_reference_video is None or video_suffix is None:
            return False, 0.0
        if video_suffix.shape != self.gate_reference_video.shape:
            return False, 0.0
        if not math.isfinite(solver_t):
            return False, 0.0
        frames, height, width = self.grid
        channels = video_suffix.shape[2]
        expected_rows = frames * height * width
        if video_suffix.shape[0] != 1 or video_suffix.shape[1] != expected_rows:
            return False, 0.0
        current = video_suffix.astype(np.float32).reshape(
            frames, height, width, channels
        )
        reference = self.gate_reference_video.astype(np.float32).reshape(
            frames, height, width, channels
        )
        if not _finite(current) or not _finite(reference):
            return False, 0.0
        weight = self._build_spectral_weight()
        axes = (0, 1, 2)
        shape = (frames, height, width)
        delta_freq = np.fft.rfftn(current, axes=axes) - np.fft.rfftn(
            reference, axes=axes
        )
        reference_freq = np.fft.rfftn(reference, axes=axes)
        delta_space = np.fft.irfftn(delta_freq * weight, s=shape, axes=axes)
        reference_space = np.fft.irfftn(
            reference_freq * weight, s=shape, axes=axes
        )
        numerator = float(np.abs(delta_space).sum())
        denominator = float(np.abs(reference_space).sum()) + self.options.eps
        if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0.0:
            return False, 0.0
        score = numerator / denominator
        if not math.isfinite(score) or score < 0.0:
            return False, 0.0
        return True, score

    # -- velocity estimation ----------------------------------------------
    def _secant_scale(
        self, track: _Track, current_suffix: np.ndarray, current_t: float
    ) -> tuple[Optional[float], Reason]:
        if not (track.has_previous and track.has_latest):
            return None, Reason.CACHE_NOT_READY
        assert track.previous_t is not None and track.latest_t is not None
        dt_secant = track.latest_t - track.previous_t
        dt_current = current_t - track.latest_t
        if (
            not math.isfinite(dt_secant)
            or not math.isfinite(dt_current)
            or dt_secant <= self.options.eps
            or dt_current < 0.0
        ):
            return None, Reason.INVALID_TIMESTEP
        if (
            track.previous_x is None
            or track.latest_x is None
            or track.previous_v is None
            or track.latest_v is None
        ):
            return None, Reason.INVALID_STATE
        if (
            current_suffix.shape != track.latest_x.shape
            or track.latest_x.shape != track.previous_x.shape
            or track.latest_v.shape != track.previous_v.shape
        ):
            return None, Reason.INVALID_STATE
        dx_secant = track.latest_x - track.previous_x
        dx_current = current_suffix.astype(np.float32) - track.latest_x
        norm_sq = float(np.sum(dx_secant.astype(np.float64) ** 2))
        if not math.isfinite(norm_sq) or norm_sq <= MIN_SECANT_NORM_SQ:
            return None, Reason.INVALID_ESTIMATE
        dot = float(
            np.sum(dx_current.astype(np.float64) * dx_secant.astype(np.float64))
        )
        scale = dot / norm_sq
        if not math.isfinite(scale):
            return None, Reason.INVALID_ESTIMATE
        time_ratio = dt_current / dt_secant
        limit = SECANT_SCALE_LIMIT * max(1.0, abs(time_ratio))
        if abs(scale) > limit:
            return None, Reason.INVALID_ESTIMATE
        return scale, Reason.NONE

    def _extrapolate_velocity(
        self, track: _Track, scale: float, dtype: np.dtype
    ) -> Optional[np.ndarray]:
        if not (track.has_previous and track.has_latest):
            return None
        assert track.latest_v is not None and track.previous_v is not None
        estimate = track.latest_v + np.float32(
            self.options.velocity_gain * scale
        ) * (track.latest_v - track.previous_v)
        estimate = estimate.astype(np.float32)
        if not _finite(estimate):
            return None
        converted = estimate.astype(dtype)
        if not _finite(converted):
            return None
        return converted

    def _compute_residual(
        self,
        track: _Track,
        current_suffix: np.ndarray,
        true_velocity_suffix: np.ndarray,
        current_t: float,
    ) -> Optional[float]:
        scale, _ = self._secant_scale(track, current_suffix, current_t)
        if scale is None:
            return None
        estimated = self._extrapolate_velocity(track, scale, np.float32)
        if estimated is None:
            return None
        truth = true_velocity_suffix.astype(np.float32)
        relative = float(
            np.linalg.norm((estimated - truth).astype(np.float64))
            / (np.linalg.norm(truth.astype(np.float64)) + self.options.eps)
        )
        if not math.isfinite(relative) or relative < 0.0:
            return None
        return relative

    def _prepare_correction(
        self,
        track: _Track,
        current_suffix: np.ndarray,
        true_velocity_suffix: np.ndarray,
        current_t: float,
    ) -> bool:
        track.clear_pending()
        if self.options.raic_gain <= 0.0 or track.reuse_in_segment <= 0:
            return False
        dt_span = current_t - track.latest_t
        if not math.isfinite(dt_span) or dt_span <= self.options.eps or track.reuse_time_sum <= 0.0:
            return False
        scale, _ = self._secant_scale(track, current_suffix, current_t)
        if scale is None:
            return False
        estimated = self._extrapolate_velocity(track, scale, np.float32)
        if estimated is None:
            return False
        integral_weight = track.reuse_time_sum / dt_span
        delta = (
            -self.options.raic_gain
            * integral_weight
            * (estimated - true_velocity_suffix.astype(np.float32))
        ).astype(np.float32)
        if not _finite(delta):
            return False
        track.pending_delta = delta.copy()
        return True

    # -- five-stage interface --------------------------------------------
    def before_step(
        self,
        step: int,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        full_forward: Callable[[], tuple[np.ndarray, np.ndarray]],
        sync_fn: Optional[Callable[[int, int], tuple[int, int]]] = None,
    ) -> BeforeResult:
        if not self.initialized:
            raise RuntimeError("initialize must be called first")
        if self.stage != Stage.IDLE:
            raise RuntimeError("before_step called out of order")
        if step < 0 or step >= self.num_steps:
            raise IndexError("step out of range")
        self.active_step = step
        self.video_track.clear_pending()
        self.audio_track.clear_pending()
        self.spectral_score = 0.0
        self.current_log = StepLog(
            step=step,
            branch=Branch.REFRESH.value,
            reason=Reason.NONE.value,
            video_t=float(self.video_t[step]),
            audio_t=float(self.audio_t[step]),
            spectral_score=0.0,
            accumulated_score=0.0,
            corrected_video=False,
            corrected_audio=False,
        )
        if not self.options.enabled:
            self.branch = Branch.REFRESH
            self.reason = Reason.DISABLED
            video_velocity, audio_velocity = full_forward()
            self.current_log.branch = self.branch.value
            self.current_log.reason = self.reason.value
            self.stage = Stage.BEFORE_DONE
            return BeforeResult(
                branch=self.branch,
                reason=self.reason,
                video_velocity=video_velocity,
                audio_velocity=audio_velocity,
            )

        video_suffix = _suffix(video_rows, self.video_condition_rows)
        audio_suffix = _suffix(audio_rows, self.audio_condition_rows)
        local_force = 0
        local_want = 0
        local_reason = Reason.NONE
        spectral_score = 0.0
        dt_video = float(self.video_t[step + 1] - self.video_t[step])
        dt_audio = float(self.audio_t[step + 1] - self.audio_t[step])

        if not self.options_valid:
            local_force, local_reason = 1, Reason.INVALID_OPTIONS
        elif step < self.options.warmup_steps:
            local_force, local_reason = 1, Reason.WARMUP
        elif self.options.tail_steps > 0 and step >= self.num_steps - self.options.tail_steps:
            local_force, local_reason = 1, Reason.TAIL
        elif (
            not math.isfinite(dt_video)
            or not math.isfinite(dt_audio)
            or dt_video <= self.options.eps
            or dt_audio <= self.options.eps
        ):
            local_force, local_reason = 1, Reason.INVALID_TIMESTEP
        elif not _finite(video_suffix) or not _finite(audio_suffix):
            local_force, local_reason = 1, Reason.INVALID_STATE
        elif not (
            self.video_track.has_previous
            and self.video_track.has_latest
            and self.audio_track.has_previous
            and self.audio_track.has_latest
        ):
            local_force, local_reason = 1, Reason.CACHE_NOT_READY
        elif (
            self.options.max_reuse_steps > 0
            and self.consecutive_reuse >= self.options.max_reuse_steps
        ):
            local_want, local_reason = 1, Reason.MAX_REUSE
        elif (
            self.options.error_budget > 0.0
            and self.consecutive_reuse > 0
            and self.residual_ema * (self.consecutive_reuse + 1)
            >= self.options.error_budget
        ):
            local_want, local_reason = 1, Reason.ERROR_BUDGET
        else:
            gate_ok, score = self._spectral_change(
                video_suffix, float(self.video_t[step])
            )
            if not gate_ok:
                local_force, local_reason = 1, Reason.INVALID_STATE
            else:
                spectral_score = score
                if self.accumulated_score + score >= self.options.threshold:
                    local_want, local_reason = 1, Reason.SPECTRAL_GATE
                else:
                    video_scale, video_reason = self._secant_scale(
                        self.video_track, video_suffix, float(self.video_t[step])
                    )
                    audio_scale, audio_reason = (
                        self._secant_scale(
                            self.audio_track, audio_suffix, float(self.audio_t[step])
                        )
                        if video_scale is not None
                        else (None, video_reason)
                    )
                    if video_scale is None or audio_scale is None:
                        local_force = 1
                        local_reason = video_reason if video_scale is None else audio_reason
                    else:
                        video_est = self._extrapolate_velocity(
                            self.video_track, video_scale, video_suffix.dtype
                        )
                        audio_est = (
                            self._extrapolate_velocity(
                                self.audio_track, audio_scale, audio_suffix.dtype
                            )
                            if video_est is not None
                            else None
                        )
                        if video_est is None or audio_est is None:
                            local_force, local_reason = 1, Reason.INVALID_ESTIMATE

        sync = sync_fn or getattr(self, "_sync_fn", None)
        if sync is not None:
            global_force, global_want = sync(local_force, local_want)
        else:
            global_force, global_want = local_force, local_want

        video_velocity = None
        audio_velocity = None
        if global_force or global_want:
            self.branch = Branch.REFRESH
            if local_force or local_want:
                self.reason = local_reason
            else:
                self.reason = Reason.PEER_REFRESH
                self.peer_refresh_steps += 1
            self.video_track.clear_pending()
            self.audio_track.clear_pending()
            video_velocity, audio_velocity = full_forward()
        else:
            self.branch = Branch.REUSE
            self.reason = Reason.NONE
            self.accumulated_score += spectral_score

        self.spectral_score = spectral_score
        self.current_log.branch = self.branch.value
        self.current_log.reason = self.reason.value
        self.current_log.spectral_score = spectral_score
        self.current_log.accumulated_score = self.accumulated_score
        self.stage = Stage.BEFORE_DONE
        self._refresh_peak()
        return BeforeResult(
            branch=self.branch,
            reason=self.reason,
            video_velocity=video_velocity,
            audio_velocity=audio_velocity,
            spectral_score=spectral_score,
            accumulated_score=self.accumulated_score,
        )

    def after_step(
        self,
        step: int,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        video_true_velocity: Optional[np.ndarray],
        audio_true_velocity: Optional[np.ndarray],
    ) -> AfterResult:
        if self.stage != Stage.BEFORE_DONE or step != self.active_step:
            raise RuntimeError("after_step called out of order")
        if not self.options.enabled:
            self.stage = Stage.AFTER_DONE
            return AfterResult(
                video_velocity=video_true_velocity, audio_velocity=audio_true_velocity
            )
        video_suffix = _suffix(video_rows, self.video_condition_rows)
        audio_suffix = _suffix(audio_rows, self.audio_condition_rows)
        video_t = float(self.video_t[step])
        audio_t = float(self.audio_t[step])
        dt_video = float(self.video_t[step + 1] - self.video_t[step])
        dt_audio = float(self.audio_t[step + 1] - self.audio_t[step])

        if self.branch == Branch.REFRESH:
            if video_true_velocity is None or audio_true_velocity is None:
                raise ValueError("REFRESH requires true velocities")
            video_v = _suffix(video_true_velocity, self.video_condition_rows).astype(np.float32)
            audio_v = _suffix(audio_true_velocity, self.audio_condition_rows).astype(np.float32)
            cache_finite = (
                _finite(video_suffix)
                and _finite(audio_suffix)
                and _finite(video_v)
                and _finite(audio_v)
            )
            if cache_finite:
                residuals: list[float] = []
                if self.video_track.reuse_in_segment > 0:
                    residual = self._compute_residual(
                        self.video_track, video_suffix, video_v, video_t
                    )
                    if residual is not None:
                        residuals.append(residual)
                if self.audio_track.reuse_in_segment > 0:
                    residual = self._compute_residual(
                        self.audio_track, audio_suffix, audio_v, audio_t
                    )
                    if residual is not None:
                        residuals.append(residual)
                if residuals:
                    batch_residual = float(np.mean(residuals))
                    self.residual_ema = (
                        0.5 * self.residual_ema + 0.5 * batch_residual
                        if self.has_residual_ema
                        else batch_residual
                    )
                    self.has_residual_ema = True
                has_video = self._prepare_correction(
                    self.video_track, video_suffix, video_v, video_t
                )
                has_audio = self._prepare_correction(
                    self.audio_track, audio_suffix, audio_v, audio_t
                )
                self._commit_anchor(self.video_track, video_suffix, video_v, video_t)
                self._commit_anchor(self.audio_track, audio_suffix, audio_v, audio_t)
            else:
                has_video = False
                has_audio = False
                video_trajectory = self.video_track.trajectory_step
                audio_trajectory = self.audio_track.trajectory_step
                self.video_track.clear()
                self.audio_track.clear()
                self.video_track.trajectory_step = video_trajectory
                self.audio_track.trajectory_step = audio_trajectory
                self.residual_ema = 0.0
                self.has_residual_ema = False
            self.accumulated_score = 0.0
            self.consecutive_reuse = 0
            self.full_steps += 1
            result = AfterResult(
                video_velocity=video_true_velocity,
                audio_velocity=audio_true_velocity,
                has_video_correction=has_video,
                has_audio_correction=has_audio,
            )
        else:
            video_scale, video_reason = self._secant_scale(
                self.video_track, video_suffix, video_t
            )
            audio_scale, audio_reason = self._secant_scale(
                self.audio_track, audio_suffix, audio_t
            )
            if video_scale is None or audio_scale is None:
                raise RuntimeError(
                    f"REUSE feasibility failed at step {step}: "
                    f"{video_reason.value if video_scale is None else audio_reason.value}"
                )
            video_velocity = self._extrapolate_velocity(
                self.video_track, video_scale, video_suffix.dtype
            )
            audio_velocity = self._extrapolate_velocity(
                self.audio_track, audio_scale, audio_suffix.dtype
            )
            if video_velocity is None or audio_velocity is None:
                raise RuntimeError(f"REUSE velocity estimate failed at step {step}")
            self.video_track.reuse_time_sum += dt_video * (
                video_t - self.video_track.latest_t
            )
            self.audio_track.reuse_time_sum += dt_audio * (
                audio_t - self.audio_track.latest_t
            )
            self.video_track.reuse_in_segment += 1
            self.audio_track.reuse_in_segment += 1
            self.consecutive_reuse += 1
            self.reuse_steps += 1
            result = AfterResult(
                video_velocity=video_velocity,
                audio_velocity=audio_velocity,
                video_scale=video_scale,
                audio_scale=audio_scale,
            )

        self.gate_reference_video = video_suffix.astype(np.float32).copy()
        self.video_track.trajectory_step += 1
        self.audio_track.trajectory_step += 1
        self.total_steps += 1
        self.stage = Stage.AFTER_DONE
        self._refresh_peak()
        return result

    def _commit_anchor(
        self, track: _Track, suffix: np.ndarray, velocity: np.ndarray, time: float
    ) -> None:
        if track.has_latest:
            track.previous_x = track.latest_x
            track.previous_v = track.latest_v
            track.previous_t = track.latest_t
            track.has_previous = True
        track.latest_x = suffix.astype(np.float32).copy()
        track.latest_v = velocity.astype(np.float32).copy()
        track.latest_t = time
        track.has_latest = True
        track.reuse_in_segment = 0
        track.reuse_time_sum = 0.0

    def scheduler_step(
        self,
        video_rows: np.ndarray,
        audio_rows: np.ndarray,
        video_velocity: np.ndarray,
        audio_velocity: np.ndarray,
        video_scheduler: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
        audio_scheduler: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.stage != Stage.AFTER_DONE:
            raise RuntimeError("scheduler_step called out of order")
        step = self.active_step
        video_t = float(self.video_t[step])
        audio_t = float(self.audio_t[step])
        video_suffix = _suffix(video_rows, self.video_condition_rows)
        audio_suffix = _suffix(audio_rows, self.audio_condition_rows)
        vv_gen = (
            video_velocity
            if video_velocity.shape[1] == video_suffix.shape[1]
            else _suffix(video_velocity, self.video_condition_rows)
        )
        va_gen = (
            audio_velocity
            if audio_velocity.shape[1] == audio_suffix.shape[1]
            else _suffix(audio_velocity, self.audio_condition_rows)
        )
        next_video = video_scheduler(vv_gen, video_t, video_suffix)
        next_audio = audio_scheduler(va_gen, audio_t, audio_suffix)
        if self.video_condition_rows > 0:
            new_video = video_rows.copy()
            new_video[:, self.video_condition_rows :, :] = next_video
        else:
            new_video = next_video.copy()
        if self.audio_condition_rows > 0:
            new_audio = audio_rows.copy()
            new_audio[:, self.audio_condition_rows :, :] = next_audio
        else:
            new_audio = next_audio.copy()
        self.stage = Stage.SCHEDULER_DONE
        return new_video, new_audio

    def apply_correction(
        self, video_rows: np.ndarray, audio_rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, ApplyResult]:
        if self.stage != Stage.SCHEDULER_DONE:
            raise RuntimeError("apply_correction called out of order")
        if not self.options.enabled:
            self.stage = Stage.CORRECTION_DONE
            return video_rows, audio_rows, ApplyResult()
        result = ApplyResult()
        new_video = video_rows
        new_audio = audio_rows
        if self.video_track.pending_delta is not None:
            new_video = video_rows.copy()
            suffix = new_video[:, self.video_condition_rows :, :] if self.video_condition_rows > 0 else new_video
            suffix[...] = suffix + self.video_track.pending_delta.astype(suffix.dtype)
            if self.video_condition_rows == 0:
                new_video = suffix
            result.applied_video = True
        if self.audio_track.pending_delta is not None:
            new_audio = audio_rows.copy()
            suffix = new_audio[:, self.audio_condition_rows :, :] if self.audio_condition_rows > 0 else new_audio
            suffix[...] = suffix + self.audio_track.pending_delta.astype(suffix.dtype)
            if self.audio_condition_rows == 0:
                new_audio = suffix
            result.applied_audio = True
        if result.applied_video or result.applied_audio:
            self.correction_steps += 1
        self.video_track.clear_pending()
        self.audio_track.clear_pending()
        self.current_log.corrected_video = result.applied_video
        self.current_log.corrected_audio = result.applied_audio
        self.stage = Stage.CORRECTION_DONE
        return new_video, new_audio, result

    def verify_step(
        self,
        step: int,
        video_scheduler_step_index: int,
        audio_scheduler_step_index: int,
    ) -> None:
        if self.stage != Stage.CORRECTION_DONE or step != self.active_step:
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
        if self.options.enabled:
            if self.video_track.trajectory_step != expected:
                raise AssertionError("video trajectory step mismatch")
            if self.audio_track.trajectory_step != expected:
                raise AssertionError("audio trajectory step mismatch")
        if self.options.log_steps:
            self._step_logs.append(
                StepLog(**vars(self.current_log))
            )
        self.stage = Stage.IDLE
        self.active_step = -1
