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
"""Evaluate paired MiniMax-H3 mp4 outputs with task-book PSNR / SSIM / LPIPS."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "analysis"))
from lpips_ref import AlexNetLPIPS, frames_to_lpips_input  # noqa: E402
from metrics_ref import psnr_frame, ssim_frame  # noqa: E402


def read_frames(path: str, limit: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if limit and len(frames) >= limit:
            break
    cap.release()
    return np.stack(frames, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--weights-dir", default="/work/third_party/lpips/weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip-lpips", action="store_true")
    args = ap.parse_args()
    ref = read_frames(args.ref, args.limit)
    pred = read_frames(args.pred, args.limit)
    n = min(len(ref), len(pred))
    if n == 0:
        raise RuntimeError("no frames decoded")
    ref, pred = ref[:n], pred[:n]
    psnrs = [psnr_frame(ref[i], pred[i]) for i in range(n)]
    ssims = [ssim_frame(ref[i], pred[i]) for i in range(n)]
    psnr = float(np.mean(psnrs))
    ssim = float(np.mean(ssims))
    lpips_val = None
    if not args.skip_lpips:
        dev = torch.device(args.device)
        wdir = args.weights_dir
        model = AlexNetLPIPS(os.path.join(wdir, "alexnet-owt-4df8aa71.pth"), os.path.join(wdir, "v0.1", "alex.pth")).to(
            dev
        )
        scores = []
        batch = 4
        with torch.no_grad():
            for i in range(0, n, batch):
                r = frames_to_lpips_input(torch.from_numpy(ref[i : i + batch])).to(dev)
                p = frames_to_lpips_input(torch.from_numpy(pred[i : i + batch])).to(dev)
                scores.append(model(r, p).detach().cpu())
        lpips_val = float(torch.cat(scores).mean().item())
    res = {
        "frames": n,
        "psnr_db": psnr,
        "ssim": ssim,
        "lpips": lpips_val,
        "ref_shape": list(ref.shape),
        "pred_shape": list(pred.shape),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
