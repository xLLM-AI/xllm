import math

import pytest
import torch

from diffusion_accel.config import AccelerationConfig, ConfigError
from diffusion_accel.spectral import dct_matrix, spectral_distance, spectral_probe
from diffusion_accel.strategy import DiffusionAccelerationStrategy


def test_config_defaults_and_fingerprint_stability():
    cfg = AccelerationConfig()
    assert cfg.enabled is False
    assert cfg.threshold == 0.3
    assert cfg.power == 3.0
    assert cfg.validate() is cfg
    fp1 = cfg.fingerprint()
    fp2 = AccelerationConfig().fingerprint()
    assert fp1 == fp2 and len(fp1) == 16
    assert AccelerationConfig(enabled=True).fingerprint() != fp1
    assert AccelerationConfig(threshold=0.31).fingerprint() != fp1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0.0},
        {"threshold": -1.0},
        {"threshold": float("nan")},
        {"power": 0.0},
        {"power": float("inf")},
        {"raic_gain": -0.1},
        {"raic_gain": 2.1},
        {"max_extrapolation_ratio": 0.5},
        {"time_epsilon": 0.0},
        {"eps": 0.0},
        {"estimate_relative_bound": 1.0},
        {"threshold": "0.3"},
    ],
)
def test_config_validation_rejects_bad_values(kwargs):
    with pytest.raises(ConfigError):
        AccelerationConfig(**kwargs).validate()


def test_time_grid_validation():
    cfg = AccelerationConfig(enabled=True)
    good = [0.0, 0.25, 0.5, 0.75, 1.0]
    with DiffusionAccelerationStrategy() as s:
        s.initialize("ok", cfg, good, good, (0, 0), (2, 2, 2))
        assert s.context.num_steps == 4
    cases = [
        ([0.0], [0.0]),
        ([0.0, 0.5, 1.0], [0.0, 0.5]),
        ([0.0, float("nan"), 1.0], [0.0, 0.5, 1.0]),
        ([0.0, 0.6, 0.4, 1.0], [0.0, 0.3, 0.6, 1.0]),
    ]
    for tv, ta in cases:
        with DiffusionAccelerationStrategy() as s:
            with pytest.raises(ConfigError):
                s.initialize("bad", cfg, tv, ta, (0, 0), (2, 2, 2))
    # zero-length step is allowed (constant segment)
    with DiffusionAccelerationStrategy() as s:
        s.initialize("zero-step", cfg, [0.0, 0.0, 1.0], [0.0, 0.5, 1.0], (0, 0), (2, 2, 2))
        assert s.context.num_steps == 2


def test_dct_matrix_is_orthogonal():
    for n in (1, 2, 5, 12):
        m = dct_matrix(n)
        assert m.shape == (n, n)
        eye = m @ m.T
        assert torch.allclose(eye, torch.eye(n), atol=1e-5), n


def test_spectral_probe_shape_and_batch_normalization():
    torch.manual_seed(0)
    t, h, w, c = 2, 4, 4, 6
    rows = torch.randn(2, t * h * w, c)
    probe = spectral_probe(rows, (t, h, w))
    assert probe.shape == (2, t, h, w)
    assert probe.dtype == torch.float32
    mean = probe.mean(dim=(1, 2, 3))
    std = probe.std(dim=(1, 2, 3), unbiased=False)
    assert torch.allclose(mean, torch.zeros(2), atol=1e-5)
    assert torch.allclose(std, torch.ones(2), atol=1e-4)
    # deterministic
    assert torch.equal(probe, spectral_probe(rows, (t, h, w)))
    # shape mismatch is rejected
    with pytest.raises(ValueError):
        spectral_probe(rows, (t, h, w + 1))
    # constant input: normalization stays finite thanks to eps
    const = torch.zeros(1, t * h * w, c)
    p = spectral_probe(const, (t, h, w))
    assert torch.isfinite(p).all()


def test_spectral_distance_properties():
    torch.manual_seed(1)
    a = spectral_probe(torch.randn(1, 2 * 4 * 4, 4), (2, 4, 4))
    b = a * 1.0
    assert spectral_distance(a, b, 3.0) == pytest.approx(0.0, abs=1e-7)
    c = a + 0.5
    d1 = spectral_distance(a, c, 1.0)
    d3 = spectral_distance(a, c, 3.0)
    assert d3 >= d1 > 0.0
    assert math.isfinite(d3)
    assert math.isnan(spectral_distance(a, a[:, :1], 3.0))
