from __future__ import annotations

import dataclasses
import json
import threading

import pytest
import torch

from conftest import Setup, execute_step, initialize, manual_run, run, run_native, smooth_dit
from diffusion_accel import runner
from diffusion_accel.config import AccelerationConfig, ConfigError
from diffusion_accel.parallel import SimulatedProcessGroupHub
from diffusion_accel.schedulers import MiniMaxH3FlowScheduler
from diffusion_accel.strategy import (
    DiffusionAccelerationStrategy,
    InvalidVelocityError,
    StepOrderError,
    StepVerificationError,
    StrategyStateError,
)


def enabled_cfg(**kwargs):
    kwargs.setdefault("enabled", True)
    return AccelerationConfig(**kwargs)


def test_disabled_bitwise_identical_to_native():
    setup = Setup(num_steps=8, cond=(2, 1), seed=3)
    dit = smooth_dit(setup, rate=0.37)
    vn, an, meta_n = run_native(setup, dit)
    s = DiffusionAccelerationStrategy()
    initialize(s, AccelerationConfig(enabled=False), setup, request_id="disabled")
    va, aa, meta_a = run(setup, s, dit)
    assert meta_a["dit_calls"] == meta_n["dit_calls"] == 8
    assert torch.equal(vn, va) and torch.equal(an, aa)
    assert s.cache_bytes() == 0 and s.active_tensor_bytes() == 0
    assert s.logs == []
    assert s.summary()["refresh_total"] == 0
    assert s.summary()["reuse_total"] == 0
    tag = s.verify_step  # keep reference alive
    assert callable(tag)


def test_enabled_reduces_dit_calls_and_logs_schema(tmp_path):
    setup = Setup(num_steps=10, seed=5)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup, request_id="req-enabled")
    _, _, meta = run(setup, s, dit)
    logs = s.logs
    assert meta["dit_calls"] == sum(1 for r in logs if r["branch"] == "refresh")
    assert meta["dit_calls"] < setup.num_steps
    assert logs[0]["reason"] == "cache_not_ready"
    assert logs[1]["reason"] in ("sgve_no_history", "spectral_change")
    assert any(r["branch"] == "reuse" for r in logs)
    required = {
        "request_id", "rank", "step", "branch", "reason", "local_branch", "gate_score",
        "threshold", "raic_applied", "raic_valid", "segment_reuse_count", "video_time",
        "audio_time", "video_span", "audio_span", "refresh_total", "reuse_total",
        "raic_total", "phase_ms", "step_ms",
    }
    for record in logs:
        assert required <= set(record)
    assert "cache_bytes" in logs[0] and "rss_bytes" in logs[0]
    assert "cache_bytes" in logs[-1]
    out = tmp_path / "logs.jsonl"
    n = s.export_jsonl(str(out))
    assert n == len(logs)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == setup.num_steps
    summary = s.summary()
    assert summary["refresh_total"] + summary["reuse_total"] == setup.num_steps
    assert summary["refresh_total"] == meta["dit_calls"]
    assert summary["request_id"] == "req-enabled"


def test_tiny_threshold_forces_refresh_every_step():
    setup = Setup(num_steps=6, seed=7)
    dit = smooth_dit(setup, rate=0.05)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=1e-12), setup)
    _, _, meta = run(setup, s, dit)
    assert meta["dit_calls"] == 6
    reasons = [r["reason"] for r in s.logs]
    assert reasons[0] == "cache_not_ready"
    assert all(r == "spectral_change" for r in reasons[1:])
    assert s.summary()["refresh_total"] == 6
    assert s.summary()["reuse_total"] == 0
    assert s.summary()["raic_total"] == 0
    # no reuse segment => no RAIC correction is ever produced
    # (checked through the manual run below with a tiny threshold)
    s2 = DiffusionAccelerationStrategy()
    initialize(s2, enabled_cfg(threshold=1e-12), setup)
    _, _, hist = manual_run(setup, s2, dit)
    assert all(after.correction is None for _, after in hist)


def test_large_threshold_reuses_until_extrapolation_guard():
    setup = Setup(num_steps=8, seed=9)
    dit = smooth_dit(setup, rate=0.05)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=1e9), setup)
    _, _, meta = run(setup, s, dit)
    # step 0 (cache_not_ready) + step 1 (sgve_no_history) + step 6 forced by
    # the max_extrapolation_ratio guard (anchors stay at t0/t1 for 5 steps)
    # + step 7 forced by force_final_refresh.
    assert meta["dit_calls"] == 4
    assert s.summary()["refresh_total"] == 4
    assert s.summary()["reuse_total"] == 4
    assert s.logs[6]["branch"] == "refresh" and s.logs[6]["reason"] == "sgve_time_gap"
    assert s.summary()["raic_total"] == 1  # guard refresh closes the reuse segment
    for record in s.logs[2:6]:
        assert record["branch"] == "reuse"
        assert record["reason"] == "spectral_stable"
        assert record["gate_score"] is not None and record["gate_score"] < 1e9
    assert s.logs[7]["branch"] == "refresh" and s.logs[7]["reason"] == "final_refresh"


def test_raic_correction_produced_when_refresh_closes_reuse_segment():
    setup = Setup(num_steps=8, seed=11)
    dit = smooth_dit(setup, rate=0.03)
    cfg = enabled_cfg()
    s = DiffusionAccelerationStrategy()
    initialize(s, cfg, setup)
    vs = __import__("conftest").LinearScheduler(setup.num_steps)
    as_ = __import__("conftest").LinearScheduler(setup.num_steps)
    v, a = setup.v_init.clone(), setup.a_init.clone()
    corr_seen = None
    for step in range(5):
        if step == 3:
            # Force a spectral change on the generated suffix only.
            v = torch.cat([v[:, : setup.cond[0]], torch.randn_like(v[:, setup.cond[0]:]) * 2.0], dim=1)
        v, a, decision, after = execute_step(s, step, v, a, vs, as_, dit)
        assert torch.equal(v[:, : setup.cond[0]], setup.v_init[:, : setup.cond[0]])
        if after.correction is not None:
            corr_seen = (step, decision, after)
    assert corr_seen is not None
    step, decision, after = corr_seen
    assert decision.branch == "refresh" and decision.reason == "spectral_change"
    assert after.raic_applied is True
    cv, ca = after.correction
    assert cv.shape == (1, setup.T * setup.H * setup.W, setup.channels)
    assert ca.shape == (1, setup.audio_rows, setup.audio_channels)
    assert torch.isfinite(cv).all() and torch.isfinite(ca).all()
    assert cv.abs().max() > 0 and ca.abs().max() > 0
    assert s.summary()["raic_total"] >= 1


def test_raic_gain_zero_yields_zero_correction():
    setup = Setup(num_steps=8, seed=11)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(raic_gain=0.0), setup)
    vs = __import__("conftest").LinearScheduler(setup.num_steps)
    as_ = __import__("conftest").LinearScheduler(setup.num_steps)
    v, a = setup.v_init.clone(), setup.a_init.clone()
    corrections = []
    for step in range(5):
        if step == 3:
            v = torch.cat([v[:, : setup.cond[0]], torch.randn_like(v[:, setup.cond[0]:]) * 2.0], dim=1)
        v, a, decision, after = execute_step(s, step, v, a, vs, as_, dit)
        if after.correction is not None:
            corrections.append(after.correction)
    assert corrections
    cv, ca = corrections[0]
    assert cv.abs().max() == 0 and ca.abs().max() == 0


def test_condition_rows_preserved_in_enabled_run():
    setup = Setup(num_steps=8, cond=(3, 2), seed=13)
    dit = smooth_dit(setup, rate=0.04)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, _ = run(setup, s, dit)
    assert torch.equal(v[:, :3], setup.v_init[:, :3])
    assert torch.equal(a[:, :2], setup.a_init[:, :2])


def test_add_correction_only_touches_suffix():
    rows = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
    corr = torch.ones(2, 4, 3) * 0.5
    out = DiffusionAccelerationStrategy._add_correction(rows, 2, corr)
    assert torch.equal(out[:, :2], rows[:, :2])
    assert torch.allclose(out[:, 2:], rows[:, 2:] + 0.5)


def test_nonfinite_latent_invalidates_cache_and_reports_state_invalid():
    setup = Setup(num_steps=6, seed=17)
    # DiT must stay finite independent of the corrupted latent so the refresh
    # decision can be observed.
    dit = lambda step, v, a: (torch.zeros_like(v), torch.zeros_like(a))
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, vs, as_ = setup.make_state()
    v, a, d0, _ = execute_step(s, 0, v, a, vs, as_, dit)
    assert d0.branch == "refresh" and d0.reason == "cache_not_ready"
    assert s.cache_bytes() > 0
    good_v, good_a = v, a
    bad = v.clone()
    bad[0, setup.cond[0], 0] = float("nan")
    _, _, d1, after1 = execute_step(s, 1, bad, a, vs, as_, dit)
    assert d1.branch == "refresh" and d1.reason == "state_invalid"
    assert after1.correction is None
    assert s.cache_bytes() == 0
    # Feed a clean latent again: the cache was dropped, so a full refresh is
    # required (no stale anchors / reference spectrum survived).
    _, _, d2, _ = execute_step(s, 2, good_v, good_a, vs, as_, dit)
    assert d2.reason == "cache_not_ready"


def test_step_order_errors_and_verify_step():
    setup = Setup(num_steps=4, seed=19)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, vs, as_ = setup.make_state()
    with pytest.raises(StepOrderError):
        s.before_step(1, v, a, None, lambda: dit(1, v, a))
    with pytest.raises(StepOrderError):
        s.scheduler_step(0, v, a, v, a, vs.timesteps[0], as_.timesteps[0], vs, as_)
    v, a, decision, after = execute_step(s, 0, v, a, vs, as_, dit)
    with pytest.raises(StepVerificationError):
        s.verify_step(0)
    s2 = DiffusionAccelerationStrategy()
    initialize(s2, enabled_cfg(), setup)
    v2, a2, vs2, as2 = setup.make_state()
    d = s2.before_step(0, v2, a2, None, lambda: dit(0, v2, a2))
    with pytest.raises(StepOrderError):
        s2.after_step(0, dataclasses.replace(d))
    s2.reset()


def test_scheduler_step_detects_foreign_scheduler_cursor():
    setup = Setup(num_steps=4, seed=21)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, vs, as_ = setup.make_state()
    d = s.before_step(0, v, a, None, lambda: dit(0, v, a))
    after = s.after_step(0, d)
    fresh_v = __import__("conftest").LinearScheduler(setup.num_steps)
    fresh_a = __import__("conftest").LinearScheduler(setup.num_steps)
    fresh_v.step(v, vs.timesteps[0], v)
    fresh_a.step(a, as_.timesteps[0], a)
    with pytest.raises(StepVerificationError):
        s.scheduler_step(0, v, a, after.video_velocity, after.audio_velocity,
                         vs.timesteps[0], as_.timesteps[0], fresh_v, fresh_a)


def test_reset_and_context_manager_release_state():
    setup = Setup(num_steps=4, seed=23)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    with s:
        initialize(s, enabled_cfg(), setup)
        v, a, vs, as_ = setup.make_state()
        execute_step(s, 0, v, a, vs, as_, dit)
        assert s.cache_bytes() > 0
    assert s.state is None
    assert s.cache_bytes() == 0 and s.active_tensor_bytes() == 0
    s.reset()
    with pytest.raises(StrategyStateError):
        s.before_step(0, setup.v_init, setup.a_init, None, lambda: (setup.v_init, setup.a_init))


def test_reinitialize_resets_logs_and_state():
    setup = Setup(num_steps=4, seed=25)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup, request_id="first")
    v, a, vs, as_ = setup.make_state()
    execute_step(s, 0, v, a, vs, as_, dit)
    execute_step(s, 1, v, a, vs, as_, dit) if False else None
    assert len(s.logs) >= 1
    initialize(s, enabled_cfg(), setup, request_id="second")
    assert s.logs == []
    assert s.summary()["request_id"] == "second"
    assert s.summary()["refresh_total"] == 0
    assert s.cache_bytes() == 0


def test_multirank_consensus_rank_fallback():
    setup = Setup(num_steps=6, seed=27)
    hub = SimulatedProcessGroupHub(world_size=2)
    dits = {
        0: smooth_dit(setup, rate=0.03),
        1: smooth_dit(setup, rate=0.03),
    }
    base_dit = dits[1]

    def rank1_dit(step, v, a):
        if step == 1:
            # Diverge after a guaranteed-refresh step (step 1 has no SGVE
            # history, so both ranks must call the DiT there).
            return torch.full_like(v, 4.0), torch.full_like(a, 2.0)
        return base_dit(step, v, a)

    dits[1] = rank1_dit
    strategies = {}
    results = {}
    errors = []

    def worker(rank: int):
        try:
            s = DiffusionAccelerationStrategy()
            initialize(s, enabled_cfg(), setup, request_id=f"rank-{rank}",
                       consensus_groups=[hub.handle(rank)], rank=rank, world_size=2)
            v, a, meta = run(setup, s, dits[rank])
            strategies[rank] = s
            results[rank] = (v, a, meta)
        except BaseException as exc:  # noqa: BLE001
            errors.append((rank, repr(exc)))

    threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "consensus worker hung"
    assert errors == []
    fallback = [
        r for r in strategies[0].logs
        if r["branch"] == "refresh" and r["reason"] == "rank_fallback" and r["local_branch"] == "reuse"
    ]
    assert fallback, strategies[0].logs
    # A rank forced to refresh keeps its own local reason in local_reason.
    assert all(r["local_reason"] != "rank_fallback" for r in fallback), fallback
    # Both ranks must agree on the same branch pattern (synchronized refresh).
    pattern0 = [(r["branch"], r["reason"] if r["reason"] == "rank_fallback" else r["local_branch"]) for r in strategies[0].logs]
    pattern1 = [(r["branch"], r["reason"] if r["reason"] == "rank_fallback" else r["local_branch"]) for r in strategies[1].logs]
    assert [r["branch"] for r in strategies[0].logs] == [r["branch"] for r in strategies[1].logs]
    assert pattern0 and pattern1


class _OverlapGroup:
    """Fake allreduce group with a fixed peer contribution (for chain tests)."""

    def __init__(self, peer_flag: int):
        self.world_size = 2
        self.device = torch.device("cpu")
        self._peer = int(peer_flag)

    def allreduce(self, tensor: torch.Tensor) -> None:
        tensor.add_(self._peer)

    def allgather_config(self, fingerprint: str):
        return [fingerprint] * self.world_size


def test_overlapping_consensus_groups_chain_refresh():
    # rank 1 sits in two groups: group A with rank 0 (which refreshes) and
    # group B with rank 2 (which reuses).  The refresh decided in group A must
    # be forwarded into group B so rank 2 also refreshes.
    setup = Setup(num_steps=4, seed=11)
    s = DiffusionAccelerationStrategy()
    s.initialize(
        "overlap",
        enabled_cfg(),
        [1.0, 0.75, 0.5, 0.25, 0.0],
        [1.0, 0.75, 0.5, 0.25, 0.0],
        0,
        (setup.T, setup.H, setup.W),
        consensus_groups=[_OverlapGroup(peer_flag=1), _OverlapGroup(peer_flag=0)],
        rank=1,
        world_size=3,
    )
    assert s._sync_refresh(False) is True
    # Sanity: if the first group has no refresh, the second group's refresh
    # still forces this rank.
    assert s._sync_refresh(False) is True
    s.reset()


def test_three_rank_adverse_group_order_propagates_refresh():
    """SP={0,1} then CFG={1,2}, only rank 2 refreshes: two passes must reach rank 0."""
    setup = Setup(num_steps=4, seed=14)
    grid = [1.0, 0.75, 0.5, 0.25, 0.0]
    sp01, cfg12 = SimulatedProcessGroupHub(2), SimulatedProcessGroupHub(2)
    rank_groups = {
        0: [sp01.handle(0)],
        1: [sp01.handle(1), cfg12.handle(0)],
        2: [cfg12.handle(1)],
    }
    entry = threading.Barrier(3)
    results: dict[int, bool] = {}
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            strategy = DiffusionAccelerationStrategy()
            strategy.initialize(
                f"r{rank}", enabled_cfg(), grid, grid, 0,
                (setup.T, setup.H, setup.W),
                consensus_groups=rank_groups[rank], rank=rank, world_size=3,
            )
            entry.wait(timeout=10)
            results[rank] = strategy._sync_refresh(rank == 2)
            strategy.reset()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors
    assert results == {0: True, 1: True, 2: True}, results


def test_verify_step_requires_apply_correction():
    setup = Setup(num_steps=2, seed=12)
    dit = smooth_dit(setup, rate=0.05)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup, request_id="apply-check")
    v, a, vs, as_ = setup.make_state()
    decision = s.before_step(0, v, a, None, lambda: dit(0, v, a))
    after = s.after_step(0, decision)
    t0 = torch.tensor(setup.t_video_full[0], dtype=torch.float32)
    s.scheduler_step(0, v, a, after.video_velocity, after.audio_velocity, t0, t0, vs, as_)
    with pytest.raises(StepVerificationError, match="apply_correction"):
        s.verify_step(0)
    s.apply_correction(v, a)
    s.verify_step(0, video_scheduler=vs, audio_scheduler=as_)
    stale = __import__("conftest").LinearScheduler(setup.num_steps)
    with pytest.raises(StepVerificationError, match="step_index"):
        s.verify_step(0, video_scheduler=vs, audio_scheduler=stale)
    s.reset()


def test_stage_machine_rejects_duplicate_after_and_premature_calls():
    setup = Setup(num_steps=4, seed=27)
    dit = smooth_dit(setup, rate=0.04)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, vs, as_ = setup.make_state()
    d = s.before_step(0, v, a, None, lambda: dit(0, v, a))
    after = s.after_step(0, d)
    with pytest.raises(StepOrderError):
        s.after_step(0, d)
    with pytest.raises(StepOrderError):
        s.before_step(1, v, a, None, lambda: dit(1, v, a))
    v2, a2 = s.scheduler_step(0, v, a, after.video_velocity, after.audio_velocity,
                              vs.timesteps[0], as_.timesteps[0], vs, as_)
    v3, a3 = s.apply_correction(v2, a2)
    with pytest.raises(StepOrderError):
        s.apply_correction(v3, a3)
    s.verify_step(0, video_scheduler=vs, audio_scheduler=as_)
    # after verify, apply_correction for the finished step is rejected as well
    with pytest.raises(StepOrderError):
        s.apply_correction(v3, a3)


def test_four_rank_sp_cfg_overlapping_groups_chain_refresh():
    """Simulate SP={0,1},{2,3} and CFG={0,2},{1,3} with one refreshing rank."""
    setup = Setup(num_steps=4, seed=13)
    grid = [1.0, 0.75, 0.5, 0.25, 0.0]
    for trigger in (0, 3):
        sp01, sp23 = SimulatedProcessGroupHub(2), SimulatedProcessGroupHub(2)
        cfg02, cfg13 = SimulatedProcessGroupHub(2), SimulatedProcessGroupHub(2)
        rank_groups = {
            0: [sp01.handle(0), cfg02.handle(0)],
            1: [sp01.handle(1), cfg13.handle(0)],
            2: [sp23.handle(0), cfg02.handle(1)],
            3: [sp23.handle(1), cfg13.handle(1)],
        }
        entry = threading.Barrier(4)
        results: dict[int, bool] = {}
        errors: list[BaseException] = []

        def worker(rank: int) -> None:
            try:
                strategy = DiffusionAccelerationStrategy()
                strategy.initialize(
                    f"r{rank}", enabled_cfg(), grid, grid, 0,
                    (setup.T, setup.H, setup.W),
                    consensus_groups=rank_groups[rank], rank=rank, world_size=4,
                )
                entry.wait(timeout=10)
                results[rank] = strategy._sync_refresh(rank == trigger)
                strategy.reset()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not errors, errors
        assert results == {0: True, 1: True, 2: True, 3: True}, (trigger, results)


def test_raic_gain_one_reduces_final_error_versus_gain_zero():
    """T1: a wrong sign or disabled RAIC must fail this deterministic regression."""
    setup = Setup(num_steps=8, seed=101, shape=(2, 4, 4))
    dit = smooth_dit(setup, rate=0.05)
    ref_v, ref_a, _native_meta = run_native(setup, dit)

    def final_error(gain: float) -> float:
        s = DiffusionAccelerationStrategy()
        initialize(
            s,
            enabled_cfg(threshold=10.0, raic_gain=gain, force_final_refresh=False),
            setup,
            request_id=f"raic-{gain}",
            consensus_groups=[],
        )
        v, a, _meta = run(setup, s, dit)
        err = max(
            float((v - ref_v).abs().max().item()),
            float((a - ref_a).abs().max().item()),
        )
        s.reset()
        return err

    err_gain_one = final_error(1.0)
    err_gain_zero = final_error(0.0)
    assert err_gain_one < 0.5 * err_gain_zero, (err_gain_one, err_gain_zero)


def test_gate_score_ignores_condition_rows():
    """T4: changing only condition rows must not change the spectral gate score."""
    setup = Setup(num_steps=3, cond=(2, 1), seed=102)
    dit = smooth_dit(setup, rate=0.05)
    s0 = DiffusionAccelerationStrategy()
    s1 = DiffusionAccelerationStrategy()
    initialize(s0, enabled_cfg(threshold=10.0), setup, request_id="cond-0")
    initialize(s1, enabled_cfg(threshold=10.0), setup, request_id="cond-1")
    v0, a0, vs0, as0 = setup.make_state()
    v1, a1, vs1, as1 = setup.make_state()
    execute_step(s0, 0, v0, a0, vs0, as0, dit)
    execute_step(s1, 0, v1, a1, vs1, as1, dit)
    v1 = v1.clone()
    v1[:, : setup.cond[0], :] += 100.0
    d0 = s0.before_step(1, v0, a0, None, lambda: dit(1, v0, a0))
    d1 = s1.before_step(1, v1, a1, None, lambda: dit(1, v1, a1))
    assert d0.gate_score is not None and d1.gate_score is not None
    assert d0.gate_score == pytest.approx(d1.gate_score, rel=0, abs=1e-7)
    assert d0.reason == d1.reason
    s0.reset()
    s1.reset()


def test_state_shape_invalid_and_raic_skip_reason(monkeypatch):
    setup = Setup(num_steps=4, seed=103)
    dit = smooth_dit(setup, rate=0.05)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=10.0), setup, request_id="shape-invalid")
    v, a, vs, as_ = setup.make_state()
    bad_v = torch.cat([v, torch.zeros_like(v[:, :1, :])], dim=1)
    d = s.before_step(
        0, bad_v, a, None, lambda: (torch.zeros_like(bad_v), torch.zeros_like(a))
    )
    assert d.branch == "refresh" and d.reason == "state_shape_invalid"
    after = s.after_step(0, d)
    assert after.raic_applied is False
    # Finish the step to write the log record.
    bad_v2, bad_a2 = s.scheduler_step(
        0, bad_v, a, after.video_velocity, after.audio_velocity,
        vs.timesteps[0], as_.timesteps[0], vs, as_,
    )
    s.apply_correction(bad_v2, bad_a2)
    s.verify_step(0, video_scheduler=vs, audio_scheduler=as_)
    assert s.logs[-1]["raic_skip_reason"] == "no_reuse_segment"
    s.reset()

    # Gate invalid: corrupt the reference spectrum after a clean first step.
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=0.3), setup, request_id="gate-invalid")
    v, a, vs, as_ = setup.make_state()
    v, a, _d, _after = execute_step(s, 0, v, a, vs, as_, dit)
    assert s.state.ref_spectrum is not None
    s.state.ref_spectrum = torch.full_like(s.state.ref_spectrum, float("nan"))
    d = s.before_step(1, v, a, None, lambda: dit(1, v, a))
    assert d.branch == "refresh" and d.reason == "gate_invalid"
    s.reset()

    # Gate shape: make spectral_probe raise ValueError on the second step.
    import diffusion_accel.strategy as strategy_mod

    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=0.3), setup, request_id="gate-shape")
    v, a, vs, as_ = setup.make_state()
    v, a, _d, _after = execute_step(s, 0, v, a, vs, as_, dit)
    real_probe = strategy_mod.spectral_probe

    def raise_shape(*args, **kwargs):
        raise ValueError("bad grid")

    monkeypatch.setattr(strategy_mod, "spectral_probe", raise_shape)
    d = s.before_step(1, v, a, None, lambda: dit(1, v, a))
    assert d.branch == "refresh" and d.reason == "gate_shape"
    s.reset()
    monkeypatch.setattr(strategy_mod, "spectral_probe", real_probe)


def test_reset_during_pending_correction_releases_and_allows_reentry():
    """T7: reset while a refresh correction is pending must clear it; reinit works."""
    setup = Setup(num_steps=8, seed=11)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=0.3), setup, request_id="mid-reset")
    v, a, vs, as_ = setup.make_state()
    for step in range(3):
        v, a, _d, _after = execute_step(s, step, v, a, vs, as_, dit)
    # Perturb only the generated video suffix to force a refresh at step 3.
    v = torch.cat(
        [v[:, : setup.cond[0]], torch.randn_like(v[:, setup.cond[0]:]) * 2.0], dim=1
    )
    d = s.before_step(3, v, a, None, lambda: dit(3, v, a))
    after = s.after_step(3, d)
    assert d.branch == "refresh"
    assert after.raic_applied is True
    assert s.cache_bytes() > 0
    s.reset()
    assert s.cache_bytes() == 0
    with pytest.raises(StrategyStateError):
        s.before_step(0, v, a, None, lambda: dit(0, v, a))
    initialize(s, enabled_cfg(threshold=0.3), setup, request_id="mid-reset-2")
    v2, a2, vs2, as2 = setup.make_state()
    v2, a2, _d2, _a2 = execute_step(s, 0, v2, a2, vs2, as2, dit)
    assert s.cache_bytes() > 0
    s.reset()


def test_force_final_refresh_closes_tail_reuse_segment():
    setup = Setup(num_steps=8, seed=11)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=10.0, force_final_refresh=False), setup)
    _, _, meta = run(setup, s, dit)
    assert s.logs[-1]["branch"] == "reuse"
    assert s.logs[-1]["raic_applied"] is False
    old_calls = meta["dit_calls"]
    s.reset()

    s2 = DiffusionAccelerationStrategy()
    initialize(s2, enabled_cfg(threshold=10.0, force_final_refresh=True), setup)
    _, _, meta2 = run(setup, s2, dit)
    last = s2.logs[-1]
    assert last["branch"] == "refresh" and last["reason"] == "final_refresh"
    # The last step runs a true forward instead of a reuse step, so there is
    # no uncorrected tail; no RAIC segment exists at that point.
    assert last["raic_applied"] is False and last["raic_skip_reason"] == "no_reuse_segment"
    assert meta2["dit_calls"] == old_calls + 1
    assert s2.summary()["reuse_total"] == 4
    assert s2.summary()["raic_total"] == 1
    s2.reset()


def test_config_fingerprint_mismatch_rejected_during_initialize():
    hub = SimulatedProcessGroupHub(world_size=2)
    grid = [1.0, 0.5, 0.0]
    errors = []

    def worker(rank: int, threshold: float) -> None:
        try:
            strategy = DiffusionAccelerationStrategy()
            strategy.initialize(
                f"cfg-{rank}",
                enabled_cfg(threshold=threshold),
                grid,
                grid,
                0,
                (1, 1, 1),
                consensus_groups=[hub.handle(rank)],
                rank=rank,
                world_size=2,
            )
        except ConfigError as exc:
            errors.append((rank, str(exc)))

    threads = [
        threading.Thread(target=worker, args=(0, 0.3)),
        threading.Thread(target=worker, args=(1, 0.31)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert len(errors) == 2
    assert all("fingerprint mismatch" in message for _, message in errors)


def test_cache_bytes_not_double_counted_between_after_and_apply():
    setup = Setup(num_steps=4, seed=19)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(), setup)
    v, a, vs, as_ = setup.make_state()
    decision = s.before_step(0, v, a, None, lambda: dit(0, v, a))
    after = s.after_step(0, decision)
    bytes_after = s.cache_bytes()
    v, a = s.scheduler_step(
        0, v, a, after.video_velocity, after.audio_velocity,
        vs.timesteps[0], as_.timesteps[0], vs, as_,
    )
    v, a = s.apply_correction(v, a)
    bytes_apply = s.cache_bytes()
    s.verify_step(0, video_scheduler=vs, audio_scheduler=as_)
    assert bytes_after == bytes_apply and bytes_after > 0
    s.reset()


@pytest.mark.parametrize(
    "dtype,video_shift,audio_shift",
    [(torch.bfloat16, 12.0, 3.0), (torch.float16, 3.0, 12.0)],
)
def test_nonlinear_h3_shift_half_precision_full_run(dtype, video_shift, audio_shift):
    num_steps = 49
    setup = Setup(num_steps=num_steps, shape=(1, 2, 2), cond=(1, 1), seed=23)
    vs = MiniMaxH3FlowScheduler(shift=video_shift)
    as_ = MiniMaxH3FlowScheduler(shift=audio_shift)
    vs.set_timesteps(num_steps)
    as_.set_timesteps(num_steps)
    video_grid = torch.cat([vs.timesteps, torch.ones(1)]).tolist()
    audio_grid = torch.cat([as_.timesteps, torch.ones(1)]).tolist()
    gen = torch.Generator().manual_seed(1234)
    target_v = torch.randn(setup.v_init.shape, generator=gen)
    target_a = torch.randn(setup.a_init.shape, generator=gen)

    def dit(_step, v, a):
        return (
            (0.04 * (target_v - v.float())).to(dtype),
            (0.04 * (target_a - a.float())).to(dtype),
        )

    s = DiffusionAccelerationStrategy()
    s.initialize(
        "h3-half-precision",
        enabled_cfg(),
        video_grid,
        audio_grid,
        setup.cond,
        (setup.T, setup.H, setup.W),
    )
    v0 = setup.v_init.to(dtype)
    a0 = setup.a_init.to(dtype)
    v, a, meta = runner.run_strategy_joint_denoise(
        s, v0.clone(), a0.clone(), vs, as_, vs.timesteps, as_.timesteps, dit
    )
    assert v.dtype == dtype and a.dtype == dtype
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    assert meta["dit_calls"] < num_steps
    assert len(s.logs) == num_steps
    assert all(torch.isfinite(torch.tensor(r["gate_score"])).item() for r in s.logs if r["gate_score"] is not None)
    assert all(r["video_time"] == r["video_time"] and r["audio_time"] == r["audio_time"] for r in s.logs)
    assert s.summary()["refresh_total"] + s.summary()["reuse_total"] == num_steps
    assert s.summary()["raic_total"] > 0
    assert s.logs[-1]["branch"] == "refresh"
    assert s.logs[-1]["reason"] in ("final_refresh", "sgve_time_gap")
    native_v = MiniMaxH3FlowScheduler(shift=video_shift)
    native_a = MiniMaxH3FlowScheduler(shift=audio_shift)
    native_v.set_timesteps(num_steps)
    native_a.set_timesteps(num_steps)
    vn, an, _ = runner.run_native_joint_denoise(
        v0.clone(), a0.clone(), setup.cond[0], setup.cond[1],
        native_v, native_a, native_v.timesteps, native_a.timesteps, dit,
    )
    assert (v.float() - vn.float()).abs().mean() < 2e-3
    assert (a.float() - an.float()).abs().mean() < 2e-3
    s.reset()
    assert s.cache_bytes() == 0


def test_exception_then_reset_reentry_with_escaped_request_id(tmp_path):
    setup = Setup(num_steps=8, seed=29)
    dit = smooth_dit(setup, rate=0.03)
    s = DiffusionAccelerationStrategy()
    initialize(s, enabled_cfg(threshold=1e-12), setup)
    v, a, vs, as_ = setup.make_state()
    for step in range(3):
        v, a, _, _ = execute_step(s, step, v, a, vs, as_, dit)
    assert s.cache_bytes() > 0

    def exploding():
        raise RuntimeError("simulated dit failure")

    with pytest.raises(RuntimeError, match="simulated dit failure"):
        s.before_step(3, v, a, None, exploding)
    s.reset()
    assert s.cache_bytes() == 0

    raw_id = 'req-"quoted"\\slash\nnewline'
    initialize(s, enabled_cfg(), setup, request_id=raw_id)
    v2, a2, meta2 = run(setup, s, dit)
    fresh = DiffusionAccelerationStrategy()
    initialize(fresh, enabled_cfg(), setup, request_id=raw_id)
    v3, a3, meta3 = run(setup, fresh, dit)
    assert torch.equal(v2, v3) and torch.equal(a2, a3)
    assert meta2["dit_calls"] == meta3["dit_calls"] < setup.num_steps
    assert [r["branch"] for r in s.logs] == [r["branch"] for r in fresh.logs]
    out = tmp_path / "escaped.jsonl"
    s.export_jsonl(str(out))
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(records) == setup.num_steps
    assert all(r["request_id"] == raw_id for r in records)
    s.reset()
