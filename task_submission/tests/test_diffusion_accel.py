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
"""Offline unit tests for the MiniMax-H3 Diffusion Acceleration policy."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

SUBMISSION_PYTHON = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(SUBMISSION_PYTHON))

from diffusion_accel_ref import (  # noqa: E402
    Branch,
    DiffusionAccelConfig,
    DiffusionAccelPolicyRef,
    MiniMaxH3ReferenceScheduler,
    RefreshReason,
    build_h3_solver_grids,
)


def _run_episode(
    policy: DiffusionAccelPolicyRef,
    cfg: DiffusionAccelConfig,
    video_init: np.ndarray,
    audio_init: np.ndarray,
    cond_v: int,
    cond_a: int,
    grid: tuple[int, int, int],
    num_steps: int,
    velocity_fn,
    sync_fn=None,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
):
    sched_v = MiniMaxH3ReferenceScheduler(shift=video_shift)
    sched_a = MiniMaxH3ReferenceScheduler(shift=audio_shift)
    sched_v.set_timesteps(num_steps)
    sched_a.set_timesteps(num_steps)
    t_video = (1.0 - sched_v.sigmas).astype(np.float64)
    t_audio = (1.0 - sched_a.sigmas).astype(np.float64)
    policy.initialize(
        request_id="req_test",
        config=cfg,
        t_video=t_video,
        t_audio=t_audio,
        condition_rows_video=cond_v,
        condition_rows_audio=cond_a,
        target_spatial_grid=grid,
        sync_fn=sync_fn,
    )
    video_rows = video_init.copy()
    audio_rows = audio_init.copy()
    branches: list[Branch] = []
    reasons: list[RefreshReason] = []
    correction_steps: list[int] = []
    fwd_calls = 0

    for step in range(num_steps):
        tv = float(sched_v.timesteps[step])
        ta = float(sched_a.timesteps[step])

        def _fwd():
            nonlocal fwd_calls
            fwd_calls += 1
            return velocity_fn(video_rows, audio_rows, tv, ta)

        before = policy.before_step(step, video_rows, audio_rows, _fwd)
        branches.append(before.branch)
        reasons.append(before.reason)
        after = policy.after_step(
            step, video_rows, audio_rows, before.video_velocity, before.audio_velocity
        )
        video_rows, audio_rows = policy.scheduler_step(
            video_rows,
            audio_rows,
            after.video_velocity,
            after.audio_velocity,
            tv,
            ta,
            sched_v.step,
            sched_a.step,
        )
        video_rows, audio_rows, corr = policy.apply_correction(video_rows, audio_rows)
        if corr.applied_video or corr.applied_audio:
            correction_steps.append(step)
        policy.verify_step(step, sched_v.step_index, sched_a.step_index)

    summary = policy.summary
    return video_rows, audio_rows, branches, reasons, correction_steps, fwd_calls, summary


def test_disabled_zero_cache_and_bitwise_baseline_equivalence() -> None:
    rng = np.random.default_rng(7)
    grid = (2, 3, 4)
    gen_v = math.prod(grid)
    cond_v, cond_a = 3, 2
    v0 = rng.standard_normal((1, cond_v + gen_v, 6), dtype=np.float32)
    a0 = rng.standard_normal((1, cond_a + 8, 4), dtype=np.float32)

    def vel_fn(v, a, tv, ta):
        return (0.2 * v + np.float32(tv)).astype(np.float32), (
            -0.1 * a + np.float32(ta)
        ).astype(np.float32)

    # Native reference loop.
    sv = MiniMaxH3ReferenceScheduler(shift=12.0)
    sa = MiniMaxH3ReferenceScheduler(shift=3.0)
    sv.set_timesteps(10)
    sa.set_timesteps(10)
    v_ref, a_ref = v0.copy(), a0.copy()
    for step in range(10):
        tv, ta = float(sv.timesteps[step]), float(sa.timesteps[step])
        vv, va = vel_fn(v_ref, a_ref, tv, ta)
        v_ref[:, cond_v:, :] = sv.step(vv[:, cond_v:, :], tv, v_ref[:, cond_v:, :])
        a_ref[:, cond_a:, :] = sa.step(va[:, cond_a:, :], ta, a_ref[:, cond_a:, :])

    policy = DiffusionAccelPolicyRef()
    cfg = DiffusionAccelConfig(enabled=False)
    v_out, a_out, branches, reasons, corrs, fwd_calls, summary = _run_episode(
        policy, cfg, v0, a0, cond_v, cond_a, grid, 10, vel_fn
    )
    assert np.array_equal(v_out, v_ref)
    assert np.array_equal(a_out, a_ref)
    assert np.array_equal(v_out[:, :cond_v, :], v0[:, :cond_v, :])
    assert np.array_equal(a_out[:, :cond_a, :], a0[:, :cond_a, :])
    assert fwd_calls == 10
    assert all(b == Branch.REFRESH for b in branches)
    assert all(r == RefreshReason.DISABLED for r in reasons)
    assert corrs == []
    assert summary["peak_cache_bytes"] == 0
    assert summary["active_cache_bytes"] == 0


def test_sgve_exact_on_linear_velocity_field() -> None:
    rng = np.random.default_rng(11)
    grid = (2, 2, 3)
    gen_v = math.prod(grid)
    v0 = rng.standard_normal((1, gen_v, 4), dtype=np.float32)
    a0 = rng.standard_normal((1, 6, 4), dtype=np.float32)
    dir_v = rng.standard_normal((1, gen_v, 4), dtype=np.float32)
    dir_a = rng.standard_normal((1, 6, 4), dtype=np.float32)

    # Constant acceleration in latent state: v(x) = v_base + slope * (x - x0)
    # Wait: along a straight trajectory x(t), v(t) = c0 + c1 * x(t) makes
    # v_k = v_a + alpha_k * (v_a - v_p) mathematically EXACT.
    def vel_fn(v, a, _tv, _ta):
        return (dir_v + 0.15 * (v - v0)).astype(np.float32), (
            dir_a - 0.12 * (a - a0)
        ).astype(np.float32)

    base_policy = DiffusionAccelPolicyRef()
    v_base, a_base, *_ = _run_episode(
        base_policy,
        DiffusionAccelConfig(enabled=False),
        v0,
        a0,
        0,
        0,
        grid,
        20,
        vel_fn,
    )
    accel_policy = DiffusionAccelPolicyRef()
    cfg = DiffusionAccelConfig(enabled=True, threshold=1e6, force_last_step_refresh=True)
    v_acc, a_acc, branches, _, corrs, fwd_calls, _ = _run_episode(
        accel_policy, cfg, v0, a0, 0, 0, grid, 20, vel_fn
    )
    assert fwd_calls == 3  # steps 0, 1, 19
    assert branches.count(Branch.REUSE) == 17
    assert corrs == [19]
    assert np.max(np.abs(v_acc - v_base)) < 1e-4
    assert np.max(np.abs(a_acc - a_base)) < 1e-4


def test_sgve_raic_beats_naive_reuse_on_nonlinear_49_step_ode() -> None:
    """Compare full 49-step (50 sigma points) trajectory error against baseline."""
    rng = np.random.default_rng(123)
    grid = (4, 4, 4)
    gen_v = math.prod(grid)
    cond_v, cond_a = 4, 2
    v0 = rng.standard_normal((1, cond_v + gen_v, 8), dtype=np.float32) * 0.5
    a0 = rng.standard_normal((1, cond_a + 12, 6), dtype=np.float32) * 0.5
    base_v = rng.standard_normal((1, cond_v + gen_v, 8), dtype=np.float32) * 0.3
    base_a = rng.standard_normal((1, cond_a + 12, 6), dtype=np.float32) * 0.3

    def vel_fn(v, a, tv, ta):
        # Smooth nonlinear rectified-flow-like velocity field.
        vv = (base_v + 0.35 * np.sin(np.float32(2.5 * tv)) - 0.15 * v).astype(np.float32)
        va = (base_a + 0.30 * np.cos(np.float32(2.0 * ta)) - 0.10 * a).astype(np.float32)
        return vv, va

    num_steps = 49  # 50 sigma points
    v_base, a_base, *_ = _run_episode(
        DiffusionAccelPolicyRef(),
        DiffusionAccelConfig(enabled=False),
        v0,
        a0,
        cond_v,
        cond_a,
        grid,
        num_steps,
        vel_fn,
    )

    # Naive last-velocity reuse on the exact same refresh indices.
    cfg = DiffusionAccelConfig(
        enabled=True,
        threshold=0.35,
        power=3.0,
        raic_gain=1.0,
        force_last_step_refresh=True,
        log_steps=True,
    )
    accel_policy = DiffusionAccelPolicyRef()
    v_acc, a_acc, branches, _, corrs, fwd_calls, summary = _run_episode(
        accel_policy, cfg, v0, a0, cond_v, cond_a, grid, num_steps, vel_fn
    )
    # Run naive reuse using the exact same refresh schedule.
    sv = MiniMaxH3ReferenceScheduler(shift=12.0)
    sa = MiniMaxH3ReferenceScheduler(shift=3.0)
    sv.set_timesteps(num_steps)
    sa.set_timesteps(num_steps)
    v_naive, a_naive = v0.copy(), a0.copy()
    last_vv, last_va = None, None
    for step in range(num_steps):
        tv, ta = float(sv.timesteps[step]), float(sa.timesteps[step])
        if branches[step] == Branch.REFRESH:
            last_vv, last_va = vel_fn(v_naive, a_naive, tv, ta)
        assert last_vv is not None and last_va is not None
        v_naive[:, cond_v:, :] = sv.step(last_vv[:, cond_v:, :], tv, v_naive[:, cond_v:, :])
        a_naive[:, cond_a:, :] = sa.step(last_va[:, cond_a:, :], ta, a_naive[:, cond_a:, :])

    err_naive = float(np.sqrt(np.mean((v_naive[:, cond_v:, :] - v_base[:, cond_v:, :]) ** 2)))
    err_accel = float(np.sqrt(np.mean((v_acc[:, cond_v:, :] - v_base[:, cond_v:, :]) ** 2)))
    audio_err_naive = float(
        np.sqrt(np.mean((a_naive[:, cond_a:, :] - a_base[:, cond_a:, :]) ** 2))
    )
    audio_err_accel = float(
        np.sqrt(np.mean((a_acc[:, cond_a:, :] - a_base[:, cond_a:, :]) ** 2))
    )
    assert fwd_calls < 25
    assert summary["reuse_steps"] > 24
    assert len(corrs) >= 1
    assert np.array_equal(v_acc[:, :cond_v, :], v0[:, :cond_v, :])
    assert np.array_equal(a_acc[:, :cond_a, :], a0[:, :cond_a, :])
    assert err_accel < err_naive
    assert audio_err_accel < audio_err_naive
    assert len(accel_policy.step_logs) == num_steps
    accel_policy.reset()
    assert accel_policy.summary["active_cache_bytes"] == 0


def test_consecutive_refreshes_do_not_double_correct() -> None:
    grid = (2, 2, 2)
    v0 = np.ones((1, 8, 2), dtype=np.float32)
    a0 = np.ones((1, 4, 2), dtype=np.float32)

    def vel_fn(_v, _a, tv, ta):
        return (
            np.full_like(v0, 1.0 + tv * tv),
            np.full_like(a0, 0.5 - ta * ta),
        )

    cfg = DiffusionAccelConfig(enabled=True, threshold=0.0, force_last_step_refresh=True)
    _, _, branches, _, corrs, fwd_calls, _ = _run_episode(
        DiffusionAccelPolicyRef(), cfg, v0, a0, 0, 0, grid, 8, vel_fn
    )
    assert fwd_calls == 8
    assert all(b == Branch.REFRESH for b in branches)
    assert corrs == []


def test_strict_step_order_enforced() -> None:
    tv, ta = build_h3_solver_grids(4)
    p = DiffusionAccelPolicyRef()
    p.initialize("req_order", DiffusionAccelConfig(enabled=True), tv, ta, 0, 0, (2, 2, 2))
    v = np.ones((1, 8, 2), dtype=np.float32)
    a = np.ones((1, 4, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="out of order"):
        p.after_step(0, v, a, v, a)
    with pytest.raises(RuntimeError, match="out of order"):
        p.apply_correction(v, a)
    with pytest.raises(RuntimeError, match="out of order"):
        p.verify_step(0, 1, 1)


def test_verify_step_detects_scheduler_mismatch() -> None:
    tv, ta = build_h3_solver_grids(4)
    p = DiffusionAccelPolicyRef()
    p.initialize("req_mismatch", DiffusionAccelConfig(enabled=True), tv, ta, 0, 0, (2, 2, 2))
    v = np.ones((1, 8, 2), dtype=np.float32)
    a = np.ones((1, 4, 2), dtype=np.float32)
    b = p.before_step(0, v, a, lambda: (v.copy(), a.copy()))
    af = p.after_step(0, v, a, b.video_velocity, b.audio_velocity)
    v, a = p.scheduler_step(
        v, a, af.video_velocity, af.audio_velocity, tv[0], ta[0], lambda x, _, s: s + 0.1 * x, lambda x, _, s: s + 0.1 * x
    )
    v, a, _ = p.apply_correction(v, a)
    with pytest.raises(AssertionError, match="audio scheduler step mismatch"):
        p.verify_step(0, video_scheduler_step_index=1, audio_scheduler_step_index=2)


def test_multi_rank_single_rank_invalidation_forces_all_ranks_refresh() -> None:
    """Simulate 8 ranks where only rank 5 sees a NaN cache/state on step 3."""
    num_ranks = 8
    num_steps = 6
    tv, ta = build_h3_solver_grids(num_steps, video_shift=2.0, audio_shift=1.5)
    policies = [DiffusionAccelPolicyRef() for _ in range(num_ranks)]
    cfg = DiffusionAccelConfig(enabled=True, threshold=1e6, force_last_step_refresh=False)
    for r, pol in enumerate(policies):
        pol.initialize(f"req_r{r}", cfg, tv, ta, 0, 0, (2, 2, 2))

    # Manual synchronous barrier across 8 rank policies.
    states_v = [np.ones((1, 8, 2), dtype=np.float32) for _ in range(num_ranks)]
    states_a = [np.ones((1, 4, 2), dtype=np.float32) for _ in range(num_ranks)]
    scheds_v = [MiniMaxH3ReferenceScheduler(shift=2.0) for _ in range(num_ranks)]
    scheds_a = [MiniMaxH3ReferenceScheduler(shift=1.5) for _ in range(num_ranks)]
    for sv, sa in zip(scheds_v, scheds_a):
        sv.set_timesteps(num_steps)
        sa.set_timesteps(num_steps)

    # First run steps 0..2 normally (0,1 refresh; 2 reuse).
    for step in range(num_steps):
        captured: dict[int, tuple[int, int]] = {}
        # Pre-check each rank with a mock sync recording local flags, then unify.
        # Use custom sync via collective reduction simulation.
        def make_sync(rank_idx: int, shared_flags: list[tuple[int, int]]):
            def _sync(lf: int, lw: int) -> tuple[int, int]:
                shared_flags[rank_idx] = (lf, lw)
                return 0, 0
            return _sync

        # Probe each rank's real local decision (without advancing state);
        # inject NaN only on rank 5 at step 3 to test cross-rank fallback.
        local_flags: list[tuple[int, int]] = []
        for r in range(num_ranks):
            probe_v = states_v[r].copy()
            if step == 3 and r == 5:
                probe_v[0, 0, 0] = np.nan
            probe_pol = DiffusionAccelPolicyRef()
            probe_pol.initialize(f"probe_r{r}", cfg, tv, ta, 0, 0, (2, 2, 2))
            probe_pol._video = policies[r]._video
            probe_pol._audio = policies[r]._audio
            probe_pol._gate_prev_video = policies[r]._gate_prev_video
            probe_pol._accumulated_gate_score = policies[r]._accumulated_gate_score
            probe_pol._reuse_count_since_refresh = policies[r]._reuse_count_since_refresh
            captured_flag: list[tuple[int, int]] = []
            probe_pol._sync_fn = lambda lf, lw, _cf=captured_flag: (
                _cf.append((lf, lw)) or (lf, lw)
            )
            probe_pol.before_step(
                step,
                probe_v,
                states_a[r],
                lambda r=r: (
                    np.full_like(states_v[r], 0.5),
                    np.full_like(states_a[r], 0.25),
                ),
            )
            local_flags.append(captured_flag[0])
            if step == 3 and r == 5:
                assert captured_flag[0] == (1, 0)
        gf = int(any(f for f, _ in local_flags))
        gw = int(any(w for _, w in local_flags))

        step_branches: list[Branch] = []
        step_reasons: list[RefreshReason] = []
        for r in range(num_ranks):
            policies[r]._sync_fn = lambda lf, lw, _gf=gf, _gw=gw: (
                int(lf or _gf),
                int(lw or _gw),
            )
            step_v = states_v[r].copy()
            if step == 3 and r == 5:
                step_v[0, 0, 0] = np.nan
            before = policies[r].before_step(
                step,
                step_v,
                states_a[r],
                lambda r=r: (
                    np.full_like(states_v[r], 0.5),
                    np.full_like(states_a[r], 0.25),
                ),
            )
            step_branches.append(before.branch)
            step_reasons.append(before.reason)
            after = policies[r].after_step(
                step, states_v[r], states_a[r], before.video_velocity, before.audio_velocity
            )
            states_v[r], states_a[r] = policies[r].scheduler_step(
                states_v[r],
                states_a[r],
                after.video_velocity,
                after.audio_velocity,
                float(scheds_v[r].timesteps[step]),
                float(scheds_a[r].timesteps[step]),
                scheds_v[r].step,
                scheds_a[r].step,
            )
            states_v[r], states_a[r], _ = policies[r].apply_correction(states_v[r], states_a[r])
            policies[r].verify_step(step, scheds_v[r].step_index, scheds_a[r].step_index)

        assert len(set(step_branches)) == 1
        if step == 3:
            assert step_branches[0] == Branch.REFRESH
            assert step_reasons[5] == RefreshReason.INVALID_STATE
            assert all(
                step_reasons[r] == RefreshReason.PEER_FALLBACK
                for r in range(num_ranks)
                if r != 5
            )


def test_request_isolation_invalid_config_and_idempotent_reset() -> None:
    tv, ta = build_h3_solver_grids(4)
    req_a = DiffusionAccelPolicyRef()
    req_b = DiffusionAccelPolicyRef()
    req_a.initialize(
        "bad_cfg",
        DiffusionAccelConfig(enabled=True, threshold=float("nan")),
        tv,
        ta,
        0,
        0,
        (2, 2, 2),
    )
    req_b.initialize(
        "good_cfg",
        DiffusionAccelConfig(enabled=True, threshold=0.3),
        tv,
        ta,
        0,
        0,
        (2, 2, 2),
    )
    x = np.ones((1, 8, 2), dtype=np.float32)
    a = np.ones((1, 4, 2), dtype=np.float32)
    ba = req_a.before_step(0, x, a, lambda: (x.copy(), a.copy()))
    assert ba.branch == Branch.REFRESH
    assert ba.reason == RefreshReason.INVALID_CONFIG

    bb = req_b.before_step(0, x, a, lambda: (x.copy(), a.copy()))
    assert bb.branch == Branch.REFRESH
    assert bb.reason == RefreshReason.WARMUP_INITIAL

    req_a.reset()
    req_a.reset()
    assert req_a.summary["active_cache_bytes"] == 0
    assert req_b.summary["request_id"] == "good_cfg"
    req_b.reset()
    assert req_b.summary["active_cache_bytes"] == 0


def test_non_finite_state_and_degenerate_secant_fallback() -> None:
    tv, ta = build_h3_solver_grids(5, video_shift=2.0, audio_shift=1.5)
    p = DiffusionAccelPolicyRef()
    p.initialize(
        "req_nan",
        DiffusionAccelConfig(enabled=True, threshold=1e6, force_last_step_refresh=False),
        tv,
        ta,
        0,
        0,
        (2, 2, 2),
    )
    v = np.ones((1, 8, 2), dtype=np.float32)
    a = np.ones((1, 4, 2), dtype=np.float32)
    sv = MiniMaxH3ReferenceScheduler(shift=2.0)
    sa = MiniMaxH3ReferenceScheduler(shift=1.5)
    sv.set_timesteps(5)
    sa.set_timesteps(5)

    # Zero velocity produces identical anchor states -> zero secant norm -> fallback.
    for step in range(3):
        b = p.before_step(
            step, v, a, lambda: (np.zeros_like(v), np.zeros_like(a))
        )
        assert b.branch == Branch.REFRESH
        if step == 2:
            assert b.reason == RefreshReason.INVALID_ESTIMATE
        af = p.after_step(step, v, a, b.video_velocity, b.audio_velocity)
        v, a = p.scheduler_step(
            v, a, af.video_velocity, af.audio_velocity, float(sv.timesteps[step]), float(sa.timesteps[step]), sv.step, sa.step
        )
        v, a, _ = p.apply_correction(v, a)
        p.verify_step(step, sv.step_index, sa.step_index)

    # Step 3 injects NaN into video latent -> INVALID_STATE refresh.
    v_bad = v.copy()
    v_bad[0, 0, 0] = np.nan
    b_bad = p.before_step(3, v_bad, a, lambda: (np.ones_like(v), np.ones_like(a)))
    assert b_bad.branch == Branch.REFRESH
    assert b_bad.reason == RefreshReason.INVALID_STATE
    p.reset()


def test_spectral_gate_prefers_low_freq_structural_change_over_high_freq_noise() -> None:
    """At early noisy timestep (small t), SEA filter downweights high-freq jitter."""
    grid = (8, 8, 8)
    gt, gh, gw = grid
    rng = np.random.default_rng(99)
    base = np.ones((gt, gh, gw, 4), dtype=np.float32)
    # Construct unit-norm high-freq checkerboard vs low-freq smooth wave.
    idx_t, idx_h, idx_w = np.meshgrid(
        np.arange(gt), np.arange(gh), np.arange(gw), indexing="ij"
    )
    high_freq = (((idx_t + idx_h + idx_w) % 2) * 2.0 - 1.0).astype(np.float32)[..., None]
    low_freq = np.sin(2.0 * np.pi * idx_w / gw).astype(np.float32)[..., None]
    high_freq = high_freq / np.linalg.norm(high_freq) * 10.0
    low_freq = low_freq / np.linalg.norm(low_freq) * 10.0

    tv, ta = build_h3_solver_grids(49)
    p = DiffusionAccelPolicyRef()
    p.initialize("req_fft", DiffusionAccelConfig(enabled=True, power=3.0), tv, ta, 0, 0, grid)
    p._gate_prev_video = base.reshape(1, gt * gh * gw, 4).copy()

    score_high = p._compute_spectral_rel_l1(
        (base + np.repeat(high_freq, 4, axis=-1)).reshape(1, gt * gh * gw, 4), t_value=0.1
    )
    score_low = p._compute_spectral_rel_l1(
        (base + np.repeat(low_freq, 4, axis=-1)).reshape(1, gt * gh * gw, 4), t_value=0.1
    )
    assert score_high is not None and score_low is not None
    assert score_low > score_high * 5.0


def test_warmup_tail_per_modality_beta_and_raic_gain_audio() -> None:
    steps = 8
    tv, ta = build_h3_solver_grids(steps, video_shift=2.0, audio_shift=1.5)
    v0 = np.ones((1, 8, 2), dtype=np.float32)
    a0 = np.ones((1, 4, 2), dtype=np.float32)

    def vel_fn(_v, _a, t_v, t_a):
        return (
            np.full_like(v0, 1.0 + t_v),
            np.full_like(a0, 0.5 + 0.4 * t_a),
        )

    cfg = DiffusionAccelConfig(
        enabled=True,
        threshold=100.0,
        warmup_full_steps=3,
        tail_full_steps=2,
        sgve_beta_video=0.0,
        sgve_beta_audio=1.0,
        raic_gain=0.4,
        raic_gain_audio=0.0,
        log_steps=True,
    )
    pol = DiffusionAccelPolicyRef()
    _, _, branches, reasons, _, fwd_calls, _ = _run_episode(
        pol, cfg, v0, a0, 0, 0, (2, 2, 2), steps, vel_fn, video_shift=2.0, audio_shift=1.5
    )
    assert fwd_calls == 5  # steps 0,1,2,6,7
    assert all(reasons[i] == RefreshReason.WARMUP_INITIAL for i in range(3))
    assert all(reasons[i] == RefreshReason.FORCE_LAST_STEP for i in (6, 7))
    assert all(branches[i] == Branch.REUSE for i in (3, 4, 5))
    assert pol.step_logs[6].correction_applied_video is True
    assert pol.step_logs[6].correction_applied_audio is False
    pol.reset()
    assert pol.summary["active_cache_bytes"] == 0


def test_denoised_x0_extrapolation_exact_on_constant_clean_target() -> None:
    steps = 6
    sv = MiniMaxH3ReferenceScheduler(shift=1.5)
    sa = MiniMaxH3ReferenceScheduler(shift=1.5)
    sv.set_timesteps(steps)
    sa.set_timesteps(steps)
    tv = (1.0 - sv.sigmas).astype(np.float64)
    ta = (1.0 - sa.sigmas).astype(np.float64)
    x1_target = np.float32(3.0)
    v_rows = np.zeros((1, 8, 2), dtype=np.float32)
    a_rows = np.full((1, 4, 2), -1.0, dtype=np.float32)
    cfg = DiffusionAccelConfig(
        enabled=True,
        threshold=100.0,
        warmup_full_steps=2,
        tail_full_steps=1,
        sgve_beta_video=0.0,
        sgve_beta_audio=0.0,
        use_denoised_x0_extrap=True,
    )
    pol = DiffusionAccelPolicyRef()
    pol.initialize("req_x0", cfg, tv, ta, 0, 0, (2, 2, 2))
    fwd_calls = 0
    for step in range(steps):
        t_v = float(sv.timesteps[step])
        t_a = float(sa.timesteps[step])
        sigma_v = np.float32(1.0 - t_v)
        sigma_a = np.float32(1.0 - t_a)

        def _fwd():
            nonlocal fwd_calls
            fwd_calls += 1
            return (x1_target - v_rows) / sigma_v, (x1_target - a_rows) / sigma_a

        b = pol.before_step(step, v_rows, a_rows, _fwd)
        af = pol.after_step(step, v_rows, a_rows, b.video_velocity, b.audio_velocity)
        v_rows, a_rows = pol.scheduler_step(
            v_rows, a_rows, af.video_velocity, af.audio_velocity, t_v, t_a, sv.step, sa.step
        )
        v_rows, a_rows, _ = pol.apply_correction(v_rows, a_rows)
        pol.verify_step(step, sv.step_index, sa.step_index)
    assert fwd_calls == 3
    assert np.allclose(v_rows, x1_target, atol=1e-4)
    assert np.allclose(a_rows, x1_target, atol=1e-4)
    pol.reset()
    assert pol.summary["active_cache_bytes"] == 0


def test_audio_gate_weight_triggers_refresh_on_audio_jump() -> None:
    steps = 5
    tv, ta = build_h3_solver_grids(steps, video_shift=1.5, audio_shift=1.5)
    sv = MiniMaxH3ReferenceScheduler(shift=1.5)
    sa = MiniMaxH3ReferenceScheduler(shift=1.5)
    sv.set_timesteps(steps)
    sa.set_timesteps(steps)
    cfg = DiffusionAccelConfig(
        enabled=True,
        threshold=0.5,
        force_last_step_refresh=False,
        audio_gate_weight=1.0,
    )
    pol = DiffusionAccelPolicyRef()
    pol.initialize("req_ag", cfg, tv, ta, 0, 0, (2, 2, 2))
    v = np.ones((1, 8, 2), dtype=np.float32)
    a = np.ones((1, 4, 2), dtype=np.float32)
    for step in range(steps):
        if step == 2:
            a = a + np.float32(5.0)
        b = pol.before_step(step, v, a, lambda: (np.zeros_like(v), np.zeros_like(a)))
        if step == 2:
            assert b.branch == Branch.REFRESH
            assert b.reason == RefreshReason.SPECTRAL_GATE
        af = pol.after_step(step, v, a, b.video_velocity, b.audio_velocity)
        v, a = pol.scheduler_step(
            v, a, af.video_velocity, af.audio_velocity, float(sv.timesteps[step]), float(sa.timesteps[step]), sv.step, sa.step
        )
        v, a, _ = pol.apply_correction(v, a)
        pol.verify_step(step, sv.step_index, sa.step_index)
    pol.reset()
    assert pol.summary["active_cache_bytes"] == 0
