#!/usr/bin/env python3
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
"""Run a deterministic synthetic self-check of the NumPy reference strategy.

This script intentionally produces ONLY synthetic reference data. It is not a
MiniMax-H3 model run, not Video/audio quality evidence, and not a performance
measurement. It exercises the full five-stage loop on a 49-step ODE with the
same grid shape and solver time grids as the task setup.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SUBMISSION_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SUBMISSION_DIR / "python"))

from diffusion_accel_ref import (  # noqa: E402
    DiffusionAccelReference,
    Options,
    ReferenceScheduler,
    build_time_grid,
)


def _run(
    options: Options,
    video_init: np.ndarray,
    audio_init: np.ndarray,
    bias_video: np.ndarray,
    bias_audio: np.ndarray,
    cond_video: int,
    cond_audio: int,
    grid: tuple[int, int, int],
    steps: int,
) -> dict[str, Any]:
    scheduler_v = ReferenceScheduler(12.0)
    scheduler_a = ReferenceScheduler(3.0)
    scheduler_v.set_timesteps(steps)
    scheduler_a.set_timesteps(steps)
    policy = DiffusionAccelReference()
    policy.initialize(
        request_id="synthetic_selfcheck",
        options=options,
        video_t=build_time_grid(steps, 12.0),
        audio_t=build_time_grid(steps, 3.0),
        video_condition_rows=cond_video,
        audio_condition_rows=cond_audio,
        grid=grid,
    )
    video_rows = video_init.copy()
    audio_rows = audio_init.copy()
    branches: list[str] = []
    reasons: list[str] = []
    correction_steps: list[int] = []
    forward_calls = 0

    def velocity_fn(video, audio, tv, ta):
        vv = (bias_video + 0.3 * math.sin(2.0 * tv) - 0.15 * video).astype(np.float32)
        va = (bias_audio + 0.25 * math.cos(1.5 * ta) - 0.10 * audio).astype(np.float32)
        return vv, va

    for step in range(steps):
        tv = float(scheduler_v.timesteps[step])
        ta = float(scheduler_a.timesteps[step])

        def full_forward():
            nonlocal forward_calls
            forward_calls += 1
            return velocity_fn(video_rows, audio_rows, tv, ta)

        before = policy.before_step(step, video_rows, audio_rows, full_forward)
        after = policy.after_step(
            step, video_rows, audio_rows, before.video_velocity, before.audio_velocity
        )
        video_rows, audio_rows = policy.scheduler_step(
            video_rows,
            audio_rows,
            after.video_velocity,
            after.audio_velocity,
            scheduler_v.step,
            scheduler_a.step,
        )
        video_rows, audio_rows, applied = policy.apply_correction(video_rows, audio_rows)
        if applied.applied_video or applied.applied_audio:
            correction_steps.append(step)
        policy.verify_step(step, scheduler_v.step_index, scheduler_a.step_index)
        branches.append(before.branch.value)
        reasons.append(before.reason.value)

    summary = policy.summary()
    return {
        "video_final": video_rows,
        "audio_final": audio_rows,
        "branches": branches,
        "reasons": reasons,
        "correction_steps": correction_steps,
        "forward_calls": forward_calls,
        "summary": summary,
        "condition_unchanged_video": bool(
            np.array_equal(video_rows[:, :cond_video, :], video_init[:, :cond_video, :])
        ),
        "condition_unchanged_audio": bool(
            np.array_equal(audio_rows[:, :cond_audio, :], audio_init[:, :cond_audio, :])
        ),
    }


def build_report(seed: int = 123, steps: int = 49) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    grid = (4, 4, 4)
    gen_video = math.prod(grid)
    cond_video, cond_audio = 2, 1
    audio_gen = 8
    video_init = rng.standard_normal((1, cond_video + gen_video, 4), dtype=np.float32) * 0.5
    audio_init = rng.standard_normal((1, cond_audio + audio_gen, 3), dtype=np.float32) * 0.5
    bias_video = rng.standard_normal((1, cond_video + gen_video, 4), dtype=np.float32) * 0.3
    bias_audio = rng.standard_normal((1, cond_audio + audio_gen, 3), dtype=np.float32) * 0.3

    common = dict(
        video_init=video_init,
        audio_init=audio_init,
        bias_video=bias_video,
        bias_audio=bias_audio,
        cond_video=cond_video,
        cond_audio=cond_audio,
        grid=grid,
        steps=steps,
    )
    baseline = _run(Options(enabled=False), **common)
    default_options = Options(
        enabled=True,
        threshold=0.3,
        power=3.0,
        raic_gain=1.0,
        velocity_gain=0.5,
        error_budget=0.0,
        warmup_steps=1,
        tail_steps=1,
        max_reuse_steps=0,
        log_steps=True,
    )
    accelerated = _run(default_options, **common)
    budget_options = Options(
        enabled=True,
        threshold=0.3,
        power=3.0,
        raic_gain=1.0,
        velocity_gain=0.5,
        error_budget=0.01,
        warmup_steps=1,
        tail_steps=1,
        max_reuse_steps=2,
        log_steps=True,
    )
    budget = _run(budget_options, **common)

    def _errors(result: dict[str, Any]) -> dict[str, float]:
        video_diff = result["video_final"][:, cond_video:, :] - baseline["video_final"][:, cond_video:, :]
        audio_diff = result["audio_final"][:, cond_audio:, :] - baseline["audio_final"][:, cond_audio:, :]
        return {
            "video_rmse_vs_baseline": float(np.sqrt(np.mean(video_diff**2))),
            "video_mean_abs_vs_baseline": float(np.mean(np.abs(video_diff))),
            "audio_rmse_vs_baseline": float(np.sqrt(np.mean(audio_diff**2))),
            "audio_mean_abs_vs_baseline": float(np.mean(np.abs(audio_diff))),
        }

    def _serialize(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "forward_calls": result["forward_calls"],
            "summary": result["summary"],
            "branch_counts": {
                "refresh": result["branches"].count("refresh"),
                "reuse": result["branches"].count("reuse"),
            },
            "reason_counts": {
                reason: result["reasons"].count(reason)
                for reason in sorted(set(result["reasons"]))
            },
            "correction_steps": result["correction_steps"],
            "condition_unchanged_video": result["condition_unchanged_video"],
            "condition_unchanged_audio": result["condition_unchanged_audio"],
            **_errors(result),
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "scope": "synthetic_reference_only_not_model_metrics",
        "disclaimer": (
            "Synthetic 49-step ODE run of the NumPy reference strategy only. "
            "No MiniMax-H3 model, no Ascend 910C, no VBench-50 images/audio, "
            "no official PSNR/LPIPS/SSIM/speedup measurement."
        ),
        "seed": seed,
        "episode": {
            "steps": steps,
            "sigma_points": steps + 1,
            "grid": list(grid),
            "condition_rows_video": cond_video,
            "condition_rows_audio": cond_audio,
            "video_shift": 12.0,
            "audio_shift": 3.0,
        },
        "runs": {
            "native_baseline": _serialize(baseline),
            "accelerated_default_options": _serialize(accelerated),
            "accelerated_error_budget_0.01_max_reuse_2": _serialize(budget),
        },
    }
    runs = report["runs"]
    report["checks"] = {
        "baseline_all_refresh": runs["native_baseline"]["forward_calls"] == steps,
        "baseline_zero_cache": runs["native_baseline"]["summary"]["peak_cache_bytes"] == 0,
        "accelerated_reuses_steps": runs["accelerated_default_options"]["summary"]["reuse_steps"] > 0,
        "accelerated_has_corrections": runs["accelerated_default_options"]["summary"]["corrections"] > 0,
        "budget_guard_triggered": "error_budget"
        in runs["accelerated_error_budget_0.01_max_reuse_2"]["reason_counts"],
        "condition_rows_untouched": all(
            run["condition_unchanged_video"] and run["condition_unchanged_audio"]
            for run in runs.values()
        ),
    }
    report["ok"] = all(report["checks"].values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic NumPy reference self-check.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steps", type=int, default=49)
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "selfcheck_report.json")
    args = parser.parse_args()

    report = build_report(seed=args.seed, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "ok": report["ok"],
        "checks": report["checks"],
        "baseline_forward_calls": report["runs"]["native_baseline"]["forward_calls"],
        "accelerated_forward_calls": report["runs"]["accelerated_default_options"]["forward_calls"],
        "accelerated_reuse_steps": report["runs"]["accelerated_default_options"]["summary"]["reuse_steps"],
        "accelerated_corrections": report["runs"]["accelerated_default_options"]["summary"]["corrections"],
        "budget_guard_reasons": report["runs"]["accelerated_error_budget_0.01_max_reuse_2"]["reason_counts"],
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
