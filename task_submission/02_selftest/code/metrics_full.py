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
# ==============================================================================
"""Evaluate 50 paired raw RGB videos (124 frames, 960x544, RGB uint8).

PSNR/SSIM: mean over the 124 frames per video, equal-weight mean over videos.
LPIPS: AlexNet v0.1, inputs [-1, 1], mean over frames per video, then mean over
videos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_analysis_dir = str(HERE / "analysis")
if _analysis_dir not in sys.path:
    sys.path.insert(0, _analysis_dir)
from metrics_ref import psnr_frame, ssim_frame  # noqa: E402

_LPIPS_CACHE = {}


def eval_one(args: tuple) -> dict:
    sid, base_path, pred_path, weights_dir, lpips_device, frames, h, w, skip_lpips, batch = args
    ref = np.fromfile(base_path, dtype=np.uint8)
    pred = np.fromfile(pred_path, dtype=np.uint8)
    expected = frames * h * w * 3
    if ref.size != expected or pred.size != expected:
        raise RuntimeError(f"id={sid} size mismatch ref={ref.size} pred={pred.size} expected={expected}")
    ref = ref.reshape(frames, h, w, 3)
    pred = pred.reshape(frames, h, w, 3)
    psnrs = [psnr_frame(ref[i], pred[i]) for i in range(frames)]
    ssims = [ssim_frame(ref[i], pred[i]) for i in range(frames)]
    mse = float(np.mean((ref.astype(np.float32) / 255.0 - pred.astype(np.float32) / 255.0) ** 2))
    lpips = None
    if not skip_lpips:
        import torch

        if lpips_device == "npu":
            import torch_npu  # noqa: F401
        from lpips_ref import AlexNetLPIPS, frames_to_lpips_input

        dev = torch.device(lpips_device)
        if lpips_device == "cpu":
            torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
        key = (lpips_device, weights_dir)
        model = _LPIPS_CACHE.get(key)
        if model is None:
            model = AlexNetLPIPS(
                os.path.join(weights_dir, "alexnet-owt-4df8aa71.pth"), os.path.join(weights_dir, "v0.1", "alex.pth")
            ).to(dev)
            _LPIPS_CACHE[key] = model
        scores = []
        with torch.no_grad():
            for i in range(0, frames, batch):
                r = frames_to_lpips_input(torch.from_numpy(ref[i : i + batch].copy())).to(dev)
                p = frames_to_lpips_input(torch.from_numpy(pred[i : i + batch].copy())).to(dev)
                scores.append(model(r, p).detach().cpu())
        lpips = float(torch.cat(scores).mean().item())
    return {
        "id": int(sid),
        "frames": frames,
        "psnr_db": float(np.mean(psnrs)),
        "psnr_db_mse": float(-10.0 * np.log10(max(mse, 1e-30))),
        "ssim": float(np.mean(ssims)),
        "lpips": lpips,
        "psnr_min_frame": float(np.min(psnrs)),
        "psnr_max_frame": float(np.max(psnrs)),
        "ssim_min_frame": float(np.min(ssims)),
        "ssim_max_frame": float(np.max(ssims)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-json", default="/work/task/vbench50_seed42.json")
    ap.add_argument("--ids", default="")
    ap.add_argument("--base-prefix", default="base50")
    ap.add_argument("--accel-prefix", default="acc50")
    ap.add_argument("--raw-dir", default="/logs/raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir", default="/work/third_party/lpips/weights")
    ap.add_argument("--lpips-device", default="cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--skip-lpips", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x]
    else:
        with open(args.samples_json, encoding="utf-8") as f:
            ids = [int(s["id"]) for s in json.load(f)["samples"]]
    if args.limit:
        ids = ids[: args.limit]
    raw = Path(args.raw_dir)
    jobs = []
    for sid in ids:
        jobs.append(
            (
                sid,
                str(raw / f"{args.base_prefix}_{sid}.rgb"),
                str(raw / f"{args.accel_prefix}_{sid}.rgb"),
                args.weights_dir,
                args.lpips_device,
                args.frames,
                args.height,
                args.width,
                args.skip_lpips,
                args.batch,
            )
        )
    results = []
    if args.workers > 1 and not args.skip_lpips and args.lpips_device == "cpu":
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(processes=args.workers) as pool:
            for res in pool.imap_unordered(eval_one, jobs):
                print(json.dumps(res), flush=True)
                results.append(res)
    else:
        for job in jobs:
            res = eval_one(job)
            print(json.dumps(res), flush=True)
            results.append(res)
    results.sort(key=lambda x: x["id"])
    metrics = ["psnr_db", "psnr_db_mse", "ssim", "lpips"]

    def agg(key: str) -> dict | None:
        vals = [r[key] for r in results if r.get(key) is not None]
        if not vals:
            return None
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": int(arr.size),
        }

    summary = {
        "n_samples": len(results),
        "frames_per_video": args.frames,
        "aggregate": {k: agg(k) for k in metrics},
        "verdict": {
            "psnr_gt_25_4": bool(agg("psnr_db") and agg("psnr_db")["mean"] > 25.4),
            "ssim_gt_0_84": bool(agg("ssim") and agg("ssim")["mean"] > 0.84),
            "lpips_lt_0_12": bool(agg("lpips") is not None and agg("lpips")["mean"] < 0.12),
        },
        "per_sample": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "SUMMARY",
        json.dumps(
            {"n_samples": len(results), "aggregate": summary["aggregate"], "verdict": summary["verdict"]},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
