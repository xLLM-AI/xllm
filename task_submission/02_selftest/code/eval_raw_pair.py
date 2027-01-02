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
"""Evaluate paired raw RGB uint8 dumps [T,H,W,3] with PSNR / SSIM / LPIPS."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "analysis"))
from metrics_ref import psnr_frame, ssim_frame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-lpips", action="store_true")
    ap.add_argument("--lpips-device", default="cpu")
    ap.add_argument("--weights-dir", default="/work/third_party/lpips/weights")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    shape = (args.frames, args.height, args.width, 3)
    ref = np.fromfile(args.ref, dtype=np.uint8)
    pred = np.fromfile(args.pred, dtype=np.uint8)
    if ref.size != int(np.prod(shape)) or pred.size != int(np.prod(shape)):
        raise RuntimeError(f"size mismatch ref={ref.size} pred={pred.size} expected={int(np.prod(shape))}")
    ref = ref.reshape(shape)
    pred = pred.reshape(shape)
    n = args.limit or args.frames
    n = min(n, args.frames)
    psnrs = [psnr_frame(ref[i], pred[i]) for i in range(n)]
    ssims = [ssim_frame(ref[i], pred[i]) for i in range(n)]
    psnr = float(np.mean(psnrs))
    ssim = float(np.mean(ssims))
    lpips_val = None
    if not args.skip_lpips:
        import torch
        from lpips_ref import AlexNetLPIPS, frames_to_lpips_input

        dev = torch.device(args.lpips_device)
        wdir = args.weights_dir
        model = AlexNetLPIPS(os.path.join(wdir, "alexnet-owt-4df8aa71.pth"), os.path.join(wdir, "v0.1", "alex.pth")).to(
            dev
        )
        scores = []
        batch = 4
        with torch.no_grad():
            for i in range(0, n, batch):
                r = frames_to_lpips_input(torch.from_numpy(ref[i : i + batch].copy())).to(dev)
                p = frames_to_lpips_input(torch.from_numpy(pred[i : i + batch].copy())).to(dev)
                scores.append(model(r, p).detach().cpu())
        lpips_val = float(torch.cat(scores).mean().item())
    res = {
        "frames": n,
        "psnr_db": psnr,
        "ssim": ssim,
        "lpips": lpips_val,
        "psnr_first": float(psnrs[0]),
        "psnr_last": float(psnrs[-1]),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
