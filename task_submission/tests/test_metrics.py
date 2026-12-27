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
"""Offline tests for evaluation metrics, dataset validation, and red lines."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from check_submission_package import check_directory, check_zip  # noqa: E402
from metrics import (  # noqa: E402
    LpipsEvaluator,
    compute_psnr_per_frame,
    compute_ssim_per_frame,
    evaluate_audio,
    paired_bootstrap_ci,
)
from run_vbench50_template import build_run_manifest  # noqa: E402


DATASET_PATH = (
    Path(__file__).resolve().parents[3]
    / "spec"
    / "extracted"
    / "Diffusion Acceleration 算法开发"
    / "vbench50_seed42.json"
)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_h3_accel.json"


def test_psnr_and_ssim_identical_and_noisy_frames() -> None:
    rng = np.random.default_rng(42)
    ref = rng.integers(0, 256, size=(4, 48, 64, 3), dtype=np.uint8)
    psnr_same = compute_psnr_per_frame(ref, ref)
    ssim_same = compute_ssim_per_frame(ref, ref)
    assert np.all(np.isinf(psnr_same))
    assert np.allclose(ssim_same, 1.0, atol=1e-6)

    # Constant +10/255 shift => exact PSNR = -10*log10((10/255)^2) ~= 28.1308 dB.
    shifted = np.clip(ref.astype(np.int32) + 10, 0, 255).astype(np.uint8)
    # Construct non-clipping image for exact MSE verification.
    mid = np.full((2, 32, 32, 3), 120, dtype=np.uint8)
    mid_shifted = np.full((2, 32, 32, 3), 130, dtype=np.uint8)
    expected_psnr = -10.0 * math.log10((10.0 / 255.0) ** 2)
    psnr_exact = compute_psnr_per_frame(mid, mid_shifted)
    assert np.allclose(psnr_exact, expected_psnr, atol=1e-4)

    ssim_shifted = compute_ssim_per_frame(ref, shifted)
    assert np.all(ssim_shifted < 1.0)
    assert np.all(ssim_shifted > 0.7)


def test_lpips_fails_closed_when_dependency_missing() -> None:
    try:
        import lpips  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="Official LPIPS evaluation requires"):
            LpipsEvaluator(device="cpu")


def test_audio_integrity_and_quality_checks() -> None:
    sr = 32000
    expected_len = int(round((124 / 24.0) * sr))
    t = np.arange(expected_len, dtype=np.float32) / sr
    ref = np.stack([0.3 * np.sin(2 * np.pi * 440.0 * t), 0.25 * np.sin(2 * np.pi * 660.0 * t)])
    # Also test MiniMax-H3 VAE [C, 1, S] layout.
    report_same = evaluate_audio(ref[:, None, :], ref_audio=ref[:, None, :], sample_rate=sr)
    assert report_same.ok
    assert report_same.snr_db is not None and math.isinf(report_same.snr_db)
    assert report_same.si_sdr_db is not None and math.isinf(report_same.si_sdr_db)
    assert report_same.waveform_corr is not None and report_same.waveform_corr > 0.9999
    assert report_same.lsd_db is not None and report_same.lsd_db < 1e-4

    rng = np.random.default_rng(5)
    # Use small gain perturbation on the pure tones so non-carrier bins don't
    # dominate LSD from the -160 dB noise floor, and also test broadband noise.
    scaled = ref * np.float32(0.95)
    report_scaled = evaluate_audio(scaled, ref_audio=ref, sample_rate=sr)
    assert report_scaled.ok
    assert report_scaled.lsd_db is not None and report_scaled.lsd_db < 1.0

    noisy = ref + 0.01 * rng.standard_normal(ref.shape).astype(np.float32)
    report_noisy = evaluate_audio(noisy, ref_audio=ref, sample_rate=sr)
    assert report_noisy.ok
    assert report_noisy.snr_db is not None and report_noisy.snr_db > 20.0
    assert report_noisy.waveform_corr is not None and report_noisy.waveform_corr > 0.99
    assert report_noisy.lsd_db is not None and report_noisy.lsd_db > report_scaled.lsd_db

    # Silence and NaN must fail integrity checks.
    bad_silent = evaluate_audio(np.zeros_like(ref), sample_rate=sr)
    assert not bad_silent.ok
    assert any("silent_audio" in x for x in bad_silent.issues)

    bad_nan = ref.copy()
    bad_nan[0, 10] = np.nan
    report_nan = evaluate_audio(bad_nan, sample_rate=sr)
    assert not report_nan.ok
    assert "non_finite_samples" in report_nan.issues


def test_paired_bootstrap_ci_reproducible() -> None:
    cand = np.linspace(26.0, 28.0, 50)
    base = np.linspace(25.0, 26.5, 50)
    r1 = paired_bootstrap_ci(cand, base, num_resamples=2000, seed=42)
    r2 = paired_bootstrap_ci(cand, base, num_resamples=2000, seed=42)
    assert r1 == r2
    assert r1["ci_low"] < r1["mean_diff"] < r1["ci_high"]
    assert r1["ci_low"] > 0.0


def test_real_vbench50_dataset_and_manifest_generation(tmp_path: Path) -> None:
    assert DATASET_PATH.is_file()
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert data["count"] == 50
    assert len(data["samples"]) == 50
    ids = [s["id"] for s in data["samples"]]
    assert len(set(ids)) == 50

    manifest_out = tmp_path / "manifest.json"
    manifest = build_run_manifest(
        dataset_path=DATASET_PATH,
        model_path="/path/to/MiniMax-H3",
        xllm_binary="/path/to/xllm",
        output_root=tmp_path / "out",
        config_path=CONFIG_PATH,
    )
    assert manifest["dataset_count"] == 50
    assert len(manifest["runs"]) == 2
    assert manifest["runs"][0]["flags"] != manifest["runs"][1]["flags"]
    assert "--dit_h3_accel_enabled=false" in manifest["runs"][0]["flags"]
    assert "--dit_h3_accel_enabled=true" in manifest["runs"][1]["flags"]
    assert manifest["runs"][0]["request_spec"]["num_inference_steps"] == 49
    manifest_out.write_text(json.dumps(manifest), encoding="utf-8")
    assert manifest_out.is_file()


def test_submission_package_redline_checker(tmp_path: Path) -> None:
    from check_submission_package import check_notes_file

    pkg = tmp_path / "pkg"
    (pkg / "inputs").mkdir(parents=True)
    (pkg / "golden").mkdir(parents=True)
    (pkg / "inputs" / "sample.bin").write_bytes(b"\x01\x02\x03")
    (pkg / "golden" / "ref.bin").write_bytes(b"\x04\x05\x06")
    # Missing SHA256SUMS.txt must fail when require_inputs_golden=True.
    res_no_sha = check_directory(pkg, require_inputs_golden=True)
    assert not res_no_sha["ok"]
    assert any("missing_sha256sums" in i for i in res_no_sha["issues"])

    (pkg / "inputs" / "SHA256SUMS.txt").write_text("00  sample.bin\n", encoding="utf-8")
    (pkg / "golden" / "SHA256SUMS.txt").write_text("00  ref.bin\n", encoding="utf-8")
    assert check_directory(pkg, require_inputs_golden=True, check_sensitive=True)["ok"]

    # Nested zip must fail.
    nested = pkg / "bad.zip"
    with zipfile.ZipFile(nested, "w") as zf:
        zf.writestr("x.txt", "hello")
    res = check_directory(pkg, require_inputs_golden=True)
    assert not res["ok"]
    assert any("nested_zips" in i for i in res["issues"])
    nested.unlink()

    # Empty dir must fail.
    (pkg / "empty_dir").mkdir()
    res_empty = check_directory(pkg, require_inputs_golden=True)
    assert not res_empty["ok"]
    assert any("empty_dirs" in i for i in res_empty["issues"])
    (pkg / "empty_dir").rmdir()

    # Notes file length cap (480 chars) and sensitive check.
    notes_ok = tmp_path / "notes_ok.md"
    notes_ok.write_text("ok" * 20, encoding="utf-8")
    assert check_notes_file(notes_ok)["ok"]
    notes_long = tmp_path / "notes_long.md"
    notes_long.write_text("a" * 481, encoding="utf-8")
    assert not check_notes_file(notes_long)["ok"]

    # Outer zip check passes when clean.
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as zf:
        zf.write(pkg / "inputs" / "sample.bin", "pkg/inputs/sample.bin")
        zf.write(pkg / "inputs" / "SHA256SUMS.txt", "pkg/inputs/SHA256SUMS.txt")
        zf.write(pkg / "golden" / "ref.bin", "pkg/golden/ref.bin")
        zf.write(pkg / "golden" / "SHA256SUMS.txt", "pkg/golden/SHA256SUMS.txt")
    assert check_zip(outer, require_inputs_golden=True, check_sensitive=True)["ok"]
