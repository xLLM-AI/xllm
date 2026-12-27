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
"""Full 50-sample VBench paired evaluation and acceptance checker."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from metrics import (
    LpipsEvaluator,
    compute_psnr_per_frame,
    compute_ssim_per_frame,
    evaluate_audio,
    paired_bootstrap_ci,
)


SPEEDUP_THRESHOLD = 2.1
PSNR_THRESHOLD_DB = 25.4
LPIPS_THRESHOLD = 0.12
SSIM_THRESHOLD = 0.84


def _load_sample_timing(timing_record: dict[str, Any]) -> float:
    """Return max denoising latency (ms) across all ranks for one request."""
    rank_ms = timing_record.get("rank_denoise_ms")
    if isinstance(rank_ms, list) and rank_ms:
        return max(float(v) for v in rank_ms)
    if "denoise_ms" in timing_record:
        return float(timing_record["denoise_ms"])
    raise ValueError(f"Timing record missing rank_denoise_ms / denoise_ms: {timing_record}")


def evaluate_directory_pair(
    dataset_path: Path,
    baseline_dir: Path,
    candidate_dir: Path,
    lpips_device: str = "cpu",
    require_lpips: bool = True,
    compare_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate all 50 VBench samples strictly using unrounded thresholds."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = dataset["samples"]
    if len(samples) != 50:
        raise ValueError(f"Expected 50 samples in dataset, got {len(samples)}")

    lpips_eval: Optional[LpipsEvaluator] = None
    if require_lpips:
        lpips_eval = LpipsEvaluator(device=lpips_device)
    else:
        try:
            lpips_eval = LpipsEvaluator(device=lpips_device)
        except RuntimeError:
            lpips_eval = None

    per_sample: list[dict[str, Any]] = []
    base_total_ms = 0.0
    cand_total_ms = 0.0
    total_full_dit = 0
    total_reuse = 0
    audio_failures = 0

    for item in samples:
        vid_id = int(item["id"])
        expected_seed = 42 + vid_id
        tag = f"id_{vid_id:04d}"
        base_video_path = baseline_dir / tag / "frames.npy"
        cand_video_path = candidate_dir / tag / "frames.npy"
        base_audio_path = baseline_dir / tag / "audio.npy"
        cand_audio_path = candidate_dir / tag / "audio.npy"
        base_meta_path = baseline_dir / tag / "meta.json"
        cand_meta_path = candidate_dir / tag / "meta.json"
        for p in (
            base_video_path,
            cand_video_path,
            base_audio_path,
            cand_audio_path,
            base_meta_path,
            cand_meta_path,
        ):
            if not p.is_file():
                raise FileNotFoundError(f"Missing required artifact: {p}")

        base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
        cand_meta = json.loads(cand_meta_path.read_text(encoding="utf-8"))
        if int(base_meta.get("seed", -1)) != expected_seed or int(cand_meta.get("seed", -1)) != expected_seed:
            raise ValueError(f"Seed mismatch for {tag}: expected {expected_seed}")
        if base_meta.get("prompt_embed_sha256") != cand_meta.get("prompt_embed_sha256"):
            raise ValueError(f"prompt_embed_sha256 mismatch for {tag}")

        base_frames = np.load(base_video_path)
        cand_frames = np.load(cand_video_path)
        if base_frames.shape != (124, 544, 960, 3) or cand_frames.shape != (124, 544, 960, 3):
            raise ValueError(f"Unexpected frame shape for {tag}: {base_frames.shape}, {cand_frames.shape}")

        psnr_frames = compute_psnr_per_frame(base_frames, cand_frames)
        ssim_frames = compute_ssim_per_frame(base_frames, cand_frames)
        psnr_mean = float(np.mean(psnr_frames))
        ssim_mean = float(np.mean(ssim_frames))
        lpips_mean: Optional[float] = None
        if lpips_eval is not None:
            lpips_mean = float(np.mean(lpips_eval.score_per_frame(base_frames, cand_frames)))

        audio_report = evaluate_audio(
            np.load(cand_audio_path),
            ref_audio=np.load(base_audio_path),
            sample_rate=int(cand_meta.get("audio_sampling_rate", 32000)),
            expected_channels=2,
            num_frames=124,
            video_fps=24.0,
        )
        if not audio_report.ok:
            audio_failures += 1

        b_ms = _load_sample_timing(base_meta)
        c_ms = _load_sample_timing(cand_meta)
        base_total_ms += b_ms
        cand_total_ms += c_ms
        total_full_dit += int(cand_meta.get("full_dit_steps", 0))
        total_reuse += int(cand_meta.get("reuse_steps", 0))

        row: dict[str, Any] = {
            "id": vid_id,
            "index": int(item["index"]),
            "dimensions": item.get("dimensions", []),
            "seed": expected_seed,
            "psnr": psnr_mean,
            "ssim": ssim_mean,
            "lpips": lpips_mean,
            "baseline_denoise_ms": b_ms,
            "candidate_denoise_ms": c_ms,
            "full_dit_steps": int(cand_meta.get("full_dit_steps", 0)),
            "reuse_steps": int(cand_meta.get("reuse_steps", 0)),
            "audio": asdict(audio_report),
        }
        if compare_dir is not None:
            cmp_meta = json.loads((compare_dir / tag / "meta.json").read_text(encoding="utf-8"))
            cmp_frames = np.load(compare_dir / tag / "frames.npy")
            row["compare_psnr"] = float(np.mean(compute_psnr_per_frame(base_frames, cmp_frames)))
            row["compare_ssim"] = float(np.mean(compute_ssim_per_frame(base_frames, cmp_frames)))
            row["compare_denoise_ms"] = _load_sample_timing(cmp_meta)
            if lpips_eval is not None:
                row["compare_lpips"] = float(
                    np.mean(lpips_eval.score_per_frame(base_frames, cmp_frames))
                )
        per_sample.append(row)

    mean_psnr = float(np.mean([r["psnr"] for r in per_sample]))
    mean_ssim = float(np.mean([r["ssim"] for r in per_sample]))
    mean_lpips: Optional[float] = (
        float(np.mean([r["lpips"] for r in per_sample]))
        if all(r["lpips"] is not None for r in per_sample)
        else None
    )
    speedup = base_total_ms / cand_total_ms if cand_total_ms > 0.0 else math.nan

    checks = {
        "sample_count_eq_50": len(per_sample) == 50,
        "speedup_gt_2_1": speedup > SPEEDUP_THRESHOLD,
        "psnr_gt_25_4": mean_psnr > PSNR_THRESHOLD_DB,
        "ssim_gt_0_84": mean_ssim > SSIM_THRESHOLD,
        "lpips_lt_0_12": (mean_lpips is not None) and (mean_lpips < LPIPS_THRESHOLD),
        "audio_all_ok": audio_failures == 0,
    }
    report: dict[str, Any] = {
        "dataset_count": len(per_sample),
        "summary": {
            "psnr_db": mean_psnr,
            "ssim": mean_ssim,
            "lpips": mean_lpips,
            "baseline_total_denoise_ms": base_total_ms,
            "candidate_total_denoise_ms": cand_total_ms,
            "joint_denoise_speedup": speedup,
            "total_full_dit_steps": total_full_dit,
            "total_reuse_steps": total_reuse,
            "audio_failures": audio_failures,
        },
        "checks": checks,
        "overall_pass": all(checks.values()),
        "per_sample": per_sample,
    }
    if compare_dir is not None:
        report["paired_vs_compare"] = {
            "psnr": paired_bootstrap_ci(
                np.array([r["psnr"] for r in per_sample]),
                np.array([r["compare_psnr"] for r in per_sample]),
            ),
            "ssim": paired_bootstrap_ci(
                np.array([r["ssim"] for r in per_sample]),
                np.array([r["compare_ssim"] for r in per_sample]),
            ),
        }
        if mean_lpips is not None and all("compare_lpips" in r for r in per_sample):
            report["paired_vs_compare"]["lpips"] = paired_bootstrap_ci(
                np.array([r["lpips"] for r in per_sample]),
                np.array([r["compare_lpips"] for r in per_sample]),
            )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VBench-50 MiniMax-H3 results.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--compare-dir", type=Path, default=None)
    parser.add_argument("--lpips-device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = evaluate_directory_pair(
        dataset_path=args.dataset,
        baseline_dir=args.baseline_dir,
        candidate_dir=args.candidate_dir,
        lpips_device=args.lpips_device,
        require_lpips=True,
        compare_dir=args.compare_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if result["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
