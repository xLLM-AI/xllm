from __future__ import annotations

import math

import pytest
import torch

from conftest import Setup, initialize, run, run_native, smooth_dit
from diffusion_accel import metrics
from diffusion_accel.config import AccelerationConfig
from diffusion_accel.schedulers import MiniMaxH3FlowScheduler
from diffusion_accel.strategy import DiffusionAccelerationStrategy
from diffusion_accel.surrogate import (
    SurrogateConfig,
    SurrogateSample,
    decode_video_frames,
    _decoder_projection,
)


def _naive_ssim(a: torch.Tensor, b: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    coords = torch.arange(window_size, dtype=torch.float64) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).to(torch.float32)
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    np = window_size * window_size
    cov = np / (np - 1.0)
    vals = []
    h, w = a.shape
    for i in range(h - window_size + 1):
        for j in range(w - window_size + 1):
            xa = a[i:i + window_size, j:j + window_size]
            xb = b[i:i + window_size, j:j + window_size]
            mu1 = (xa * win).sum()
            mu2 = (xb * win).sum()
            s1 = (xa * xa * win).sum() - mu1 * mu1
            s2 = (xb * xb * win).sum() - mu2 * mu2
            s12 = (xa * xb * win).sum() - mu1 * mu2
            s1, s2, s12 = s1 * cov, s2 * cov, s12 * cov
            vals.append(float(((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))))
    return sum(vals) / len(vals)


def test_psnr_known_values_and_frames():
    a = torch.full((8, 8, 3), 0.5)
    b = a + 0.1
    assert metrics.psnr_frame(a, b) == pytest.approx(20.0, abs=1e-4)
    assert metrics.psnr_frame(a, a) == 100.0
    frames_a = torch.rand(4, 8, 8, 3)
    frames_b = frames_a.clone()
    frames_b[1] += 0.05
    per = metrics.psnr_frames(frames_a, frames_b)
    assert per.shape == (4,)
    assert per[0].item() == 100.0
    expected = 10 * math.log10(1.0 / (0.05 ** 2))
    assert per[1].item() == pytest.approx(expected, rel=1e-4)
    with pytest.raises(ValueError):
        metrics.psnr_frames(frames_a, frames_b[:2])


def test_ssim_matches_naive_reference_and_bounds():
    torch.manual_seed(0)
    a = torch.rand(16, 16)
    b = torch.rand(16, 16)
    got = metrics.ssim_frame(a.unsqueeze(-1), b.unsqueeze(-1))
    want = _naive_ssim(a, b)
    assert got == pytest.approx(want, abs=1e-5)
    assert metrics.ssim_frame(a, a) == pytest.approx(1.0, abs=1e-6)
    frames_a = torch.rand(3, 16, 16, 1)
    frames_b = torch.rand(3, 16, 16, 1)
    per = metrics.ssim_frames(frames_a, frames_b)
    assert per.shape == (3,)
    for i in range(3):
        assert per[i].item() == pytest.approx(metrics.ssim_frame(frames_a[i], frames_b[i]), abs=1e-5)
    assert torch.all(per <= 1.0 + 1e-4)
    with pytest.raises(ValueError):
        metrics.ssim_frames(torch.rand(3, 8, 8, 1), torch.rand(3, 8, 8, 1))


def test_paired_bootstrap_ci_and_per_video_mean():
    ci = metrics.paired_bootstrap_ci([0.1] * 20, n_boot=500, seed=1)
    assert ci["mean_diff"] == pytest.approx(0.1)
    assert ci["ci_low"] == pytest.approx(0.1, abs=1e-9)
    assert ci["ci_high"] == pytest.approx(0.1, abs=1e-9)
    diffs = [0.1, -0.2, 0.3, 0.05, 0.15, -0.05, 0.2, 0.0]
    ci1 = metrics.paired_bootstrap_ci(diffs, n_boot=2000, seed=7)
    ci2 = metrics.paired_bootstrap_ci(diffs, n_boot=2000, seed=7)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["mean_diff"] <= ci1["ci_high"]
    assert metrics.per_video_mean([1.0, 2.0, 3.0]) == 2.0
    with pytest.raises(ValueError):
        metrics.per_video_mean([])


def test_minimax_h3_scheduler_flow():
    sched = MiniMaxH3FlowScheduler(shift=12.0)
    sched.set_timesteps(5, device="cpu")
    assert sched.sigmas.shape == (6,)
    assert sched.timesteps.shape == (5,)
    assert torch.allclose(sched.timesteps, 1.0 - sched.sigmas[:-1])
    assert sched.step_index == -1
    assert sched.index_for_timestep(sched.timesteps[2]) == 2
    x = torch.randn(1, 4, 4)
    v = torch.randn(1, 4, 4)
    for step in range(5):
        x = sched.step(v, sched.timesteps[step], x)
        assert sched.step_index == step + 1
        assert torch.isfinite(x).all()
    with pytest.raises(Exception):
        sched.step(v, sched.timesteps[0], x)
    sched.reset_cursor()
    assert sched.step_index == -1


def test_surrogate_smoke_native_and_accelerated():
    cfg = SurrogateConfig(
        num_steps=6,
        latent_frames=2,
        latent_height=4,
        latent_width=4,
        latent_channels=8,
        hidden_channels=32,
        audio_rows=8,
        audio_channels=4,
        audio_hidden=16,
        frames=8,
        decoded_height=4,
        decoded_width=4,
        device="cpu",
    )
    sample = SurrogateSample(101, "a calico cat sleeping on a windowsill", cfg)
    sample.reset_schedulers()
    from diffusion_accel.runner import run_native_joint_denoise, run_strategy_joint_denoise
    vn, an, meta_n = run_native_joint_denoise(
        sample.video_init.clone(), sample.audio_init.clone(), 0, 0,
        sample.video_scheduler, sample.audio_scheduler,
        sample.video_timesteps, sample.audio_timesteps, sample.dit_fn,
    )
    assert meta_n["dit_calls"] == 6
    assert torch.isfinite(vn).all() and torch.isfinite(an).all()

    sample.reset_schedulers()
    strategy = DiffusionAccelerationStrategy()
    strategy.initialize("surrogate-smoke", AccelerationConfig(enabled=True),
                        sample.video_t_full, sample.audio_t_full, (0, 0), cfg.grid())
    va, aa, meta_a = run_strategy_joint_denoise(
        strategy, sample.video_init.clone(), sample.audio_init.clone(),
        sample.video_scheduler, sample.audio_scheduler,
        sample.video_timesteps, sample.audio_timesteps, sample.dit_fn,
    )
    assert va.shape == vn.shape and aa.shape == an.shape
    assert torch.isfinite(va).all() and torch.isfinite(aa).all()
    assert meta_a["dit_calls"] < 6
    proj = _decoder_projection(cfg, torch.device("cpu"))
    frames = decode_video_frames(va, cfg, proj)
    assert frames.shape == (cfg.frames, cfg.decoded_height, cfg.decoded_width, 3)
    assert frames.min() >= 0.0 and frames.max() <= 1.0
    strategy.reset()


def test_synchronize_device_calls_npu_when_available(monkeypatch):
    import diffusion_accel.runner as runner

    calls = []

    class FakeNpu:
        def is_available(self):
            return True

        def synchronize(self):
            calls.append("npu")

    monkeypatch.setattr(runner.torch, "npu", FakeNpu(), raising=False)
    runner.synchronize_device()
    assert calls == ["npu"]
