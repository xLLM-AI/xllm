from __future__ import annotations

import json
import shlex
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from diffusion_accel import formal_eval


def _make_dataset(tmp_path: Path, n: int = 2) -> Path:
    samples = [
        {"index": i, "id": 100 + i, "prompt": f"prompt {i} with 'quote'", "dimensions": ["d"]}
        for i in range(n)
    ]
    p = tmp_path / "mini.json"
    p.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return p


def _write_wav(path: Path, rate: int = 16000, seconds: float = 0.1) -> None:
    n = int(rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(n, dtype=np.int16).tobytes())


def _make_sample(root: Path, sid: int, frames: np.ndarray, denoise: float, rank_times: dict | None = None) -> Path:
    d = root / f"sample_{sid:04d}"
    (d / "frames").mkdir(parents=True, exist_ok=True)
    for i in range(frames.shape[0]):
        Image.fromarray(frames[i]).save(d / "frames" / f"frame_{i:04d}.png")
    _write_wav(d / "audio.wav")
    rec = {"denoise_seconds_by_rank": rank_times or {"0": denoise}}
    (d / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


def test_full_plan_has_50_unique_seeds():
    dataset = formal_eval.load_dataset(formal_eval.DEFAULT_DATASET, require_full=True)
    assert len(dataset["samples"]) == 50
    assert len({s["id"] for s in dataset["samples"]}) == 50
    assert all(s["seed"] == 42 + s["id"] for s in dataset["samples"])
    plan = formal_eval.build_plan(formal_eval.DEFAULT_DATASET, "/tmp/nonexistent-plan-root")
    assert len(plan["runs"]) == 100
    assert plan["dataset_sha256"] == formal_eval.DATASET_SHA256
    assert {r["config"] for r in plan["runs"]} == {"native", "accel"}


def test_render_command_quotes_and_rejects_unknown():
    out = formal_eval.render_command(
        "run --prompt {prompt} --seed {seed} --out {out_dir}",
        {"prompt": "a 'quote' and $HOME; echo bad", "seed": 99, "out_dir": "/tmp/a b"},
    )
    parts = shlex.split(out)
    assert parts[2] == "a 'quote' and $HOME; echo bad"
    assert parts[4] == "99"
    assert parts[6] == "/tmp/a b"
    with pytest.raises(KeyError):
        formal_eval.render_command("x {missing}", {})


def test_parse_accel_log_ranks_and_mismatch():
    lines = []
    for rank in (0, 1):
        for step in range(3):
            branch = "refresh" if step == 0 else ("reuse" if rank == 0 else "refresh")
            lines.append(
                "[diffusion_accel] "
                + json.dumps({"rank": rank, "step": step, "branch": branch, "reason": "x", "step_ms": 10.0 + rank})
            )
        lines.append(f"[diffusion_accel_summary] request_id=r{rank} rank={rank} steps=3 refresh=1 reuse=2 raic=0 cache_bytes=12")
    parsed = formal_eval.parse_accel_log("\n".join(lines))
    assert parsed["rank_count"] == 2
    assert parsed["per_rank"]["0"]["step_count"] == 3
    assert parsed["per_rank"]["1"]["denoise_seconds_sum_step_ms"] == pytest.approx(0.033)
    assert parsed["branch_mismatches"]
    assert parsed["errors"] == []


def test_sample_validation_and_pipeline_score(tmp_path):
    dataset = _make_dataset(tmp_path, n=2)
    rng = np.random.default_rng(0)
    base_frames = rng.integers(0, 255, size=(3, 16, 16, 3), dtype=np.uint8)
    native = tmp_path / "native"
    accel = tmp_path / "accel"
    for i, sid in enumerate((100, 101)):
        _make_sample(native, sid, base_frames, 4.0, {"0": 4.0, "1": 3.0})
        _make_sample(accel, sid, base_frames, 1.5, {"0": 1.5, "1": 2.0})
        # Add accel step logs (3 steps for 3 frames; validator only enforces 49 at 124)
        logs = []
        for step in range(3):
            logs.append(
                "[diffusion_accel] "
                + json.dumps({"rank": 0, "step": step, "branch": "refresh" if step == 0 else "reuse", "reason": "x", "step_ms": 5.0})
            )
        (accel / f"sample_{sid:04d}" / "stdout.log").write_text("\n".join(logs), encoding="utf-8")

    info = formal_eval.validate_sample_output(accel / "sample_0100", expected_frames=3)
    assert info["valid_frames"] and info["valid_audio"]
    assert info["denoise_source"].startswith("record.")
    assert info["errors"] == []

    report = formal_eval.score_pair(
        native, accel, dataset_path=dataset, compute_lpips=False,
        require_full=False, expected_frames=3,
    )
    assert report["aggregate"]["n_total"] == 2
    assert report["aggregate"]["n_metric_scored"] == 2
    assert report["aggregate"]["psnr_mean"] == pytest.approx(100.0)
    assert report["aggregate"]["ssim_mean"] == pytest.approx(1.0)
    assert report["aggregate"]["speedup"] == pytest.approx(2.0)  # native 4+4 / accel 2+2
    assert report["formal_acceptance"] is False  # LPIPS disabled + not 50 samples
    paths = formal_eval.write_report(report, tmp_path / "out")
    assert Path(paths["json"]).exists() and Path(paths["csv"]).exists() and Path(paths["markdown"]).exists()


def test_cli_plan_run_and_score(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    root = tmp_path / "runroot"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "formal_eval.py"
    py = sys.executable
    # Use a tiny helper script as the external generator.
    helper = tmp_path / "gen.py"
    helper.write_text(
        "import json, os, sys, wave, numpy as np\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "out = Path(os.environ['OUT_DIR']); (out/'frames').mkdir(parents=True, exist_ok=True)\n"
        "for i in range(1):\n"
        "    Image.fromarray(np.full((16,16,3), 128, dtype=np.uint8)).save(out/'frames'/f'frame_{i:04d}.png')\n"
        "with wave.open(str(out/'audio.wav'), 'wb') as w:\n"
        "    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(np.zeros(160, dtype=np.int16).tobytes())\n"
        "den = 0.5 if os.environ['CONFIG']=='native' else 0.2\n"
        "(out/'record.json').write_text(json.dumps({'denoise_seconds_by_rank': {'0': den}}))\n",
        encoding="utf-8",
    )
    # Build a plan with a 1-frame spec by editing plan.json after plan, then run.
    plan_cmd = [py, str(cli), "plan", "--dataset", str(dataset), "--root", str(root), "--allow-partial"]
    assert subprocess.run(plan_cmd, capture_output=True, text=True).returncode == 0
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["spec"]["frames"] = 1
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    # Dataset has 2 configs x 1 sample = 2 runs.
    run_cmd = [py, str(cli), "run", "--plan", str(plan_path), "--command", f"{py} {helper}"]
    r = subprocess.run(run_cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK native sample_0100" in r.stdout and "OK accel sample_0100" in r.stdout
    score_cmd = [
        py, str(cli), "score", "--native-root", str(root / "native"), "--accel-root", str(root / "accel"),
        "--dataset", str(dataset), "--out", str(tmp_path / "report"), "--frames", "1",
        "--skip-lpips", "--allow-partial",
    ]
    s = subprocess.run(score_cmd, capture_output=True, text=True)
    assert s.returncode == 0, s.stderr
    out = json.loads(s.stdout)
    assert out["n_total"] == 1
    assert out["speedup"] == pytest.approx(2.5)
