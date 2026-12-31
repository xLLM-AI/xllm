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
"""Offline unit tests for the independent NumPy reference strategy."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

SUBMISSION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBMISSION_DIR / "python"))

from diffusion_accel_ref import (  # noqa: E402
    Branch,
    DiffusionAccelReference,
    Options,
    Reason,
    ReferenceScheduler,
    Stage,
    build_time_grid,
)


def run_episode(
    policy: DiffusionAccelReference,
    options: Options,
    video_init: np.ndarray,
    audio_init: np.ndarray,
    cond_video: int,
    cond_audio: int,
    grid: tuple[int, int, int],
    steps: int,
    velocity_fn,
    sync_fn=None,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
):
    scheduler_v = ReferenceScheduler(shift=video_shift)
    scheduler_a = ReferenceScheduler(shift=audio_shift)
    scheduler_v.set_timesteps(steps)
    scheduler_a.set_timesteps(steps)
    t_video = build_time_grid(steps, video_shift)
    t_audio = build_time_grid(steps, audio_shift)
    policy.initialize(
        request_id="reference_test",
        options=options,
        video_t=t_video,
        audio_t=t_audio,
        video_condition_rows=cond_video,
        audio_condition_rows=cond_audio,
        grid=grid,
        sync_fn=sync_fn,
    )
    video_rows = video_init.copy()
    audio_rows = audio_init.copy()
    branches: list[Branch] = []
    reasons: list[Reason] = []
    correction_steps: list[int] = []
    forward_calls = 0

    for step in range(steps):
        video_t = float(scheduler_v.timesteps[step])
        audio_t = float(scheduler_a.timesteps[step])

        def full_forward():
            nonlocal forward_calls
            forward_calls += 1
            return velocity_fn(video_rows, audio_rows, video_t, audio_t)

        before = policy.before_step(
            step, video_rows, audio_rows, full_forward, sync_fn=sync_fn
        )
        after = policy.after_step(
            step,
            video_rows,
            audio_rows,
            before.video_velocity,
            before.audio_velocity,
        )
        video_rows, audio_rows = policy.scheduler_step(
            video_rows,
            audio_rows,
            after.video_velocity,
            after.audio_velocity,
            scheduler_v.step,
            scheduler_a.step,
        )
        video_rows, audio_rows, applied = policy.apply_correction(
            video_rows, audio_rows
        )
        if applied.applied_video or applied.applied_audio:
            correction_steps.append(step)
        policy.verify_step(step, scheduler_v.step_index, scheduler_a.step_index)
        branches.append(before.branch)
        reasons.append(before.reason)
    return (
        video_rows,
        audio_rows,
        branches,
        reasons,
        correction_steps,
        forward_calls,
        policy.summary(),
    )


def test_disabled_zero_cache_and_native_equivalence() -> None:
    rng = np.random.default_rng(7)
    grid = (2, 2, 3)
    gen_video = math.prod(grid)
    video_init = rng.standard_normal((1, 2 + gen_video, 4), dtype=np.float32)
    audio_init = rng.standard_normal((1, 1 + 6, 3), dtype=np.float32)

    def velocity_fn(video, audio, tv, ta):
        vv = (0.2 * np.sin(np.float32(tv)) - 0.1 * video).astype(np.float32)
        va = (0.3 * np.cos(np.float32(ta)) - 0.05 * audio).astype(np.float32)
        return vv, va

    policy = DiffusionAccelReference()
    options = Options(enabled=False)
    video_out, audio_out, branches, reasons, corrections, forwards, summary = run_episode(
        policy, options, video_init, audio_init, 2, 1, grid, 7, velocity_fn
    )
    assert all(branch == Branch.REFRESH for branch in branches)
    assert all(reason == Reason.DISABLED for reason in reasons)
    assert forwards == 7
    assert corrections == []
    assert policy.active_cache_bytes() == 0
    assert summary["peak_cache_bytes"] == 0

    # Plain native loop with the same Euler schedulers must match exactly.
    scheduler_v = ReferenceScheduler(shift=12.0)
    scheduler_a = ReferenceScheduler(shift=3.0)
    scheduler_v.set_timesteps(7)
    scheduler_a.set_timesteps(7)
    video_rows = video_init.copy()
    audio_rows = audio_init.copy()
    for step in range(7):
        tv = float(scheduler_v.timesteps[step])
        ta = float(scheduler_a.timesteps[step])
        v_video, v_audio = velocity_fn(video_rows, audio_rows, tv, ta)
        video_suffix = scheduler_v.step(
            v_video[:, 2:, :], tv, video_rows[:, 2:, :]
        )
        audio_suffix = scheduler_a.step(
            v_audio[:, 1:, :], ta, audio_rows[:, 1:, :]
        )
        video_rows[:, 2:, :] = video_suffix
        audio_rows[:, 1:, :] = audio_suffix
    assert np.array_equal(video_out, video_rows)
    assert np.array_equal(audio_out, audio_rows)


def test_refresh_reuse_and_single_correction() -> None:
    rng = np.random.default_rng(11)
    grid = (2, 2, 3)
    gen_video = math.prod(grid)
    video_init = rng.standard_normal((1, 2 + gen_video, 4), dtype=np.float32)
    audio_init = rng.standard_normal((1, 1 + 6, 3), dtype=np.float32)
    options = Options(
        enabled=True,
        threshold=1000.0,
        warmup_steps=1,
        tail_steps=2,
        raic_gain=0.5,
        velocity_gain=0.5,
        log_steps=True,
    )

    def velocity_fn(video, audio, tv, ta):
        vv = (0.3 + 0.2 * math.sin(tv * 3.0) - 0.1 * video).astype(np.float32)
        va = (-0.2 + 0.1 * math.cos(ta * 2.0) - 0.05 * audio).astype(np.float32)
        return vv, va

    policy = DiffusionAccelReference()
    video_out, audio_out, branches, reasons, corrections, forwards, summary = run_episode(
        policy, Options(
            enabled=True,
            threshold=1000.0,
            warmup_steps=1,
            tail_steps=2,
            raic_gain=0.5,
            velocity_gain=0.5,
            log_steps=True,
        ), video_init, audio_init, 2, 1, grid, 10, velocity_fn
    )
    # Steps 0, 1 are warmup/cache fills; steps 2..7 reuse; steps 8, 9 tail refresh.
    assert forwards == 4
    assert summary["full_steps"] == 4
    assert summary["reuse_steps"] == 6
    assert corrections == [8]
    assert branches[0] == Branch.REFRESH and reasons[0] == Reason.WARMUP
    assert branches[1] == Branch.REFRESH and reasons[1] == Reason.CACHE_NOT_READY
    assert all(branch == Branch.REUSE for branch in branches[2:8])
    assert branches[8] == Branch.REFRESH and reasons[8] == Reason.TAIL
    assert branches[9] == Branch.REFRESH and reasons[9] == Reason.TAIL
    assert corrections.count(9) == 0
    assert np.array_equal(video_out[:, :2, :], video_init[:, :2, :])
    assert np.array_equal(audio_out[:, :1, :], audio_init[:, :1, :])
    assert len(policy.step_logs) == 10
    assert policy.active_cache_bytes() > 0
    policy.reset()
    policy.reset()
    assert policy.active_cache_bytes() == 0


def test_strict_stage_order_and_verify_mismatch() -> None:
    grid = (2, 2, 2)
    video = np.ones((1, 2 + 8, 4), dtype=np.float32)
    audio = np.ones((1, 1 + 4, 2), dtype=np.float32)
    policy = DiffusionAccelReference()
    options = Options(enabled=True, warmup_steps=1, tail_steps=1)
    policy.initialize(
        "order_test",
        options,
        build_time_grid(4, 12.0),
        build_time_grid(4, 3.0),
        2,
        1,
        grid,
    )
    with pytest.raises(RuntimeError):
        policy.after_step(0, video, audio, video, audio)
    with pytest.raises(RuntimeError):
        policy.scheduler_step(
            video, audio, video, audio, lambda v, t, s: s, lambda v, t, s: s
        )
    with pytest.raises(RuntimeError):
        policy.apply_correction(video, audio)
    before = policy.before_step(0, video, audio, lambda: (video, audio))
    with pytest.raises(RuntimeError):
        policy.scheduler_step(
            video, audio, video, audio, lambda v, t, s: s, lambda v, t, s: s
        )
    after = policy.after_step(
        0, video, audio, before.video_velocity, before.audio_velocity
    )
    scheduler_v = ReferenceScheduler(12.0)
    scheduler_a = ReferenceScheduler(3.0)
    scheduler_v.set_timesteps(4)
    scheduler_a.set_timesteps(4)
    video, audio = policy.scheduler_step(
        video,
        audio,
        after.video_velocity,
        after.audio_velocity,
        scheduler_v.step,
        scheduler_a.step,
    )
    video, audio, _ = policy.apply_correction(video, audio)
    with pytest.raises(AssertionError):
        policy.verify_step(0, 2, 1)
    policy.verify_step(0, 1, 1)
    assert policy.stage == Stage.IDLE


def test_peer_refresh_and_request_isolation() -> None:
    grid = (2, 2, 2)
    video = np.full((1, 2 + 8, 4), 0.4, dtype=np.float32)
    audio = np.full((1, 1 + 4, 2), -0.2, dtype=np.float32)

    def velocity_fn(v, a, tv, ta):
        return np.full_like(v, 0.5), np.full_like(a, -0.25)

    sync_step = {"step": 2}

    def sync_fn(local_force: int, local_want: int):
        peer_force = 1 if sync_step["step"] == 2 else 0
        return (
            (1 if local_force > 0 or peer_force else 0),
            local_want,
        )

    policy = DiffusionAccelReference()
    options = Options(
        enabled=True, threshold=1000.0, warmup_steps=0, tail_steps=1, log_steps=True
    )
    # Emulate a step-by-step loop with a mutable step cursor for the peer.
    scheduler_v = ReferenceScheduler(12.0)
    scheduler_a = ReferenceScheduler(3.0)
    scheduler_v.set_timesteps(6)
    scheduler_a.set_timesteps(6)
    policy.initialize(
        "peer_req",
        options,
        build_time_grid(6, 12.0),
        build_time_grid(6, 3.0),
        2,
        1,
        grid,
        sync_fn=sync_fn,
    )
    peer_reasons = []
    for step in range(6):
        sync_step["step"] = step
        before = policy.before_step(step, video, audio, lambda: velocity_fn(video, audio, 0, 0))
        if step == 2:
            assert before.branch == Branch.REFRESH
            assert before.reason == Reason.PEER_REFRESH
            peer_reasons.append(before.reason)
        after = policy.after_step(
            step, video, audio, before.video_velocity, before.audio_velocity
        )
        video, audio = policy.scheduler_step(
            video, audio, after.video_velocity, after.audio_velocity,
            scheduler_v.step, scheduler_a.step
        )
        video, audio, _ = policy.apply_correction(video, audio)
        policy.verify_step(step, scheduler_v.step_index, scheduler_a.step_index)
    assert peer_reasons == [Reason.PEER_REFRESH]
    assert policy.summary()["peer_refresh"] == 1

    # Re-initializing for a new request starts from empty state.
    policy.initialize(
        "second_req",
        Options(enabled=False),
        build_time_grid(3, 12.0),
        build_time_grid(3, 3.0),
        2,
        1,
        grid,
    )
    assert policy.request_id == "second_req"
    assert policy.summary()["total_steps"] == 0
    assert policy.active_cache_bytes() == 0


def test_nonfinite_and_invalid_options_fallbacks() -> None:
    grid = (2, 2, 2)
    video = np.full((1, 2 + 8, 4), 0.3, dtype=np.float32)
    audio = np.full((1, 1 + 4, 2), 0.1, dtype=np.float32)

    def velocity_fn(v, a, tv, ta):
        return np.full_like(v, 0.1), np.full_like(a, 0.2)

    bad_options = Options(enabled=True, threshold=float("nan"))
    policy = DiffusionAccelReference()
    _, _, branches, reasons, _, forwards, _ = run_episode(
        policy, bad_options, video, audio, 2, 1, grid, 4, velocity_fn
    )
    assert all(branch == Branch.REFRESH for branch in branches)
    assert all(reason == Reason.INVALID_OPTIONS for reason in reasons)
    assert forwards == 4

    # Naive reuse with non-finite state forces refresh, clears anchors, and
    # the following step falls back with CACHE_NOT_READY once state is clean.
    options = Options(enabled=True, threshold=1000.0, warmup_steps=1, tail_steps=0)
    scheduler_v = ReferenceScheduler(12.0)
    scheduler_a = ReferenceScheduler(3.0)
    scheduler_v.set_timesteps(5)
    scheduler_a.set_timesteps(5)
    policy = DiffusionAccelReference()
    policy.initialize(
        "nan_req",
        options,
        build_time_grid(5, 12.0),
        build_time_grid(5, 3.0),
        2,
        1,
        grid,
    )
    video_rows = video.copy()
    seen_reasons = []
    for step in range(5):
        if step == 2:
            video_rows[0, 3, 0] = np.nan
        if step == 3:
            video_rows[0, 3, 0] = 0.3
        before = policy.before_step(
            step, video_rows, audio, lambda: velocity_fn(video_rows, audio, 0, 0)
        )
        seen_reasons.append(before.reason)
        after = policy.after_step(
            step, video_rows, audio, before.video_velocity, before.audio_velocity
        )
        video_rows, audio = policy.scheduler_step(
            video_rows, audio, after.video_velocity, after.audio_velocity,
            scheduler_v.step, scheduler_a.step
        )
        video_rows, audio, _ = policy.apply_correction(video_rows, audio)
        policy.verify_step(step, scheduler_v.step_index, scheduler_a.step_index)
    assert seen_reasons[2] == Reason.INVALID_STATE
    assert seen_reasons[3] == Reason.CACHE_NOT_READY

    # Constant state with zero velocities gives a degenerate secant; the reuse
    # candidate must fall back to a full refresh with INVALID_ESTIMATE.
    constant_video = np.ones((1, 2 + 8, 4), dtype=np.float32)
    constant_audio = np.ones((1, 1 + 4, 2), dtype=np.float32)
    zero_velocity = lambda v, a, tv, ta: (np.zeros_like(v), np.zeros_like(a))
    policy = DiffusionAccelReference()
    _, _, branches, reasons, _, forwards, _ = run_episode(
        policy,
        Options(enabled=True, threshold=1000.0, warmup_steps=1, tail_steps=0),
        constant_video,
        constant_audio,
        2,
        1,
        grid,
        5,
        zero_velocity,
    )
    assert reasons[2] == Reason.INVALID_ESTIMATE
    assert branches[2] == Branch.REFRESH


def test_spectral_gate_rejects_high_frequency_noise() -> None:
    grid = (4, 4, 4)
    rows = 64
    channels = 2
    policy = DiffusionAccelReference()
    policy.initialize(
        "spectral_test",
        Options(enabled=True, power=8.0),
        build_time_grid(4, 12.0),
        build_time_grid(4, 3.0),
        0,
        0,
        grid,
    )
    base = np.full((1, rows, channels), 0.5, dtype=np.float32)
    policy.gate_reference_video = base.copy()
    # Low-frequency temporal ramp.
    ramp = np.linspace(-0.1, 0.1, grid[0], dtype=np.float32).reshape(4, 1, 1, 1)
    low_change = base.reshape(4, 4, 4, channels) + ramp
    # Nyquist checkerboard with the same per-element amplitude.
    checker = ((np.indices((4, 4, 4)).sum(axis=0) % 2) * 2 - 1).astype(np.float32)
    high_change = base.reshape(4, 4, 4, channels) + 0.1 * checker[..., None]
    ok_low, low_score = policy._spectral_change(
        low_change.reshape(1, rows, channels), 0.5
    )
    ok_high, high_score = policy._spectral_change(
        high_change.reshape(1, rows, channels), 0.5
    )
    assert ok_low and ok_high
    assert low_score > high_score * 1.5
    assert policy.active_cache_bytes() > 0


def test_max_reuse_cap_forces_periodic_refresh() -> None:
    rng = np.random.default_rng(5)
    grid = (2, 2, 2)
    video_init = rng.standard_normal((1, 2 + 8, 4), dtype=np.float32) * 0.4
    audio_init = rng.standard_normal((1, 1 + 4, 2), dtype=np.float32) * 0.4

    def velocity_fn(video, audio, tv, ta):
        return (
            (0.2 + 0.1 * math.sin(tv) - 0.1 * video).astype(np.float32),
            (-0.1 + 0.05 * math.cos(ta) - 0.05 * audio).astype(np.float32),
        )

    options = Options(
        enabled=True,
        threshold=1000.0,
        warmup_steps=1,
        tail_steps=0,
        max_reuse_steps=2,
        log_steps=True,
    )
    policy = DiffusionAccelReference()
    _, _, branches, reasons, corrections, forwards, summary = run_episode(
        policy, options, video_init, audio_init, 2, 1, grid, 8, velocity_fn
    )
    # Refresh steps: 0 (warmup), 1 (cache fill), 4 and 7 (max reuse cap).
    assert forwards == 4
    assert [i for i, reason in enumerate(reasons) if reason == Reason.MAX_REUSE] == [4, 7]
    assert summary["reuse_steps"] == 4
    assert summary["full_steps"] == 4
    assert corrections == [4, 7]


def test_reference_selfcheck_script() -> None:
    sys.path.insert(0, str(SUBMISSION_DIR / "eval"))
    from run_reference_selfcheck import build_report  # noqa: E402

    report = build_report(seed=123, steps=20)
    assert report["scope"] == "synthetic_reference_only_not_model_metrics"
    assert report["ok"] is True
    assert report["checks"]["baseline_all_refresh"] is True
    assert report["checks"]["condition_rows_untouched"] is True
    assert report["runs"]["native_baseline"]["summary"]["peak_cache_bytes"] == 0


def test_raic_reduces_error_and_error_budget_adds_refresh() -> None:
    rng = np.random.default_rng(123)
    grid = (4, 4, 4)
    gen_video = math.prod(grid)
    cond_video, cond_audio = 2, 1
    video_init = rng.standard_normal((1, cond_video + gen_video, 4), dtype=np.float32) * 0.5
    audio_init = rng.standard_normal((1, cond_audio + 8, 3), dtype=np.float32) * 0.5
    bias_v = rng.standard_normal((1, cond_video + gen_video, 4), dtype=np.float32) * 0.3
    bias_a = rng.standard_normal((1, cond_audio + 8, 3), dtype=np.float32) * 0.3

    def velocity_fn(video, audio, tv, ta):
        vv = (bias_v + 0.3 * math.sin(2.0 * tv) - 0.15 * video).astype(np.float32)
        va = (bias_a + 0.25 * math.cos(1.5 * ta) - 0.10 * audio).astype(np.float32)
        return vv, va

    base_video, base_audio, *_ = run_episode(
        DiffusionAccelReference(),
        Options(enabled=False),
        video_init,
        audio_init,
        cond_video,
        cond_audio,
        grid,
        49,
        velocity_fn,
    )
    options = Options(
        enabled=True,
        threshold=0.35,
        power=3.0,
        raic_gain=1.0,
        velocity_gain=0.5,
        warmup_steps=1,
        tail_steps=1,
    )
    policy = DiffusionAccelReference()
    video, audio, branches, _, _, forwards, summary = run_episode(
        policy, options, video_init, audio_init, cond_video, cond_audio, grid, 49, velocity_fn
    )
    assert forwards < 49
    assert summary["reuse_steps"] > 0
    assert summary["reuse_steps"] + summary["full_steps"] == 49
    accelerated_error = float(
        np.mean(np.abs(video[:, cond_video:, :] - base_video[:, cond_video:, :]))
    )
    # Naive zero-order hold on the exact same refresh schedule for comparison.
    naive_video = video_init.copy()
    naive_audio = audio_init.copy()
    scheduler_v = ReferenceScheduler(12.0)
    scheduler_a = ReferenceScheduler(3.0)
    scheduler_v.set_timesteps(49)
    scheduler_a.set_timesteps(49)
    last_v = None
    last_a = None
    for step in range(49):
        tv = float(scheduler_v.timesteps[step])
        ta = float(scheduler_a.timesteps[step])
        if branches[step] == Branch.REFRESH:
            last_v, last_a = velocity_fn(naive_video, naive_audio, tv, ta)
        naive_video = scheduler_v.step(last_v, tv, naive_video)
        naive_audio = scheduler_a.step(last_a, ta, naive_audio)
    naive_error = float(
        np.mean(np.abs(naive_video[:, cond_video:, :] - base_video[:, cond_video:, :]))
    )
    assert accelerated_error < naive_error

    # The optional residual-feedback guard must cause at least one additional
    # full refresh when a finite budget is enabled.
    budget_policy = DiffusionAccelReference()
    budget_options = Options(
        enabled=True,
        threshold=0.35,
        power=3.0,
        raic_gain=1.0,
        velocity_gain=0.5,
        error_budget=0.01,
        warmup_steps=1,
        tail_steps=1,
        max_reuse_steps=2,
        log_steps=True,
    )
    _, _, _, budget_reasons, _, budget_forwards, budget_summary = run_episode(
        budget_policy,
        budget_options,
        video_init,
        audio_init,
        cond_video,
        cond_audio,
        grid,
        49,
        velocity_fn,
    )
    assert Reason.ERROR_BUDGET in budget_reasons
    assert budget_summary["full_steps"] >= 2
    assert budget_forwards >= 2
