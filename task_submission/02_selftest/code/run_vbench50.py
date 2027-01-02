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
"""Run the 50 frozen VBench prompts against a running MiniMax-H3 xLLM server.

Each sample is sent through /v1/video/generation using the precomputed
conditioning tensor (same text features as native baseline) and the frozen
seed rule seed = 42 + VBench ID.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["base", "accel"])
    ap.add_argument("--samples-json", default="/work/task/vbench50_seed42.json")
    ap.add_argument("--conditioning-dir", default="/work/conditioning")
    ap.add_argument("--out-dir", default="/logs/test_final")
    ap.add_argument("--results", default="")
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--only-ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(args.samples_json, encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    only_ids = {int(x) for x in args.only_ids.split(",") if x} if args.only_ids else None
    if only_ids is not None:
        samples = [s for s in samples if int(s["id"]) in only_ids]
    if args.limit:
        samples = samples[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results) if args.results else Path(f"/logs/eval/results_{args.mode}.jsonl")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("ok"):
                    done.add(int(rec["id"]))
            except Exception:
                pass

    gen = Path(__file__).resolve().with_name("h3_generate.py")
    for idx, sample in enumerate(samples):
        sid = int(sample["id"])
        if sid in done:
            print(f"[{idx + 1}/{len(samples)}] id={sid} already done, skip", flush=True)
            continue
        seed = 42 + sid
        cond = Path(args.conditioning_dir) / f"conditioning_{sid}.pt"
        out_mp4 = out_dir / f"{args.mode}_{sid}.mp4"
        prefix = "base50" if args.mode == "base" else "acc50"
        request_id = f"{prefix}_{sid}"
        cmd = [
            sys.executable,
            str(gen),
            "--conditioning",
            str(cond),
            "--out",
            str(out_mp4),
            "--size",
            f"{args.width}*{args.height}",
            "--frames",
            str(args.frames),
            "--fps",
            str(args.fps),
            "--steps",
            str(args.steps),
            "--seed",
            str(seed),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--request-id",
            request_id,
            "--timeout",
            "3600",
        ]
        ts = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.time() - ts
        ok = proc.returncode == 0 and proc.stdout.strip().startswith("OK ")
        rec = {
            "id": sid,
            "seed": seed,
            "prompt": sample.get("prompt", ""),
            "mode": args.mode,
            "request_id": request_id,
            "ok": ok,
            "rc": proc.returncode,
            "client_s": dt,
            "start_time": ts,
            "mp4": str(out_mp4),
            "stdout": proc.stdout.strip()[-2000:],
            "stderr": proc.stderr.strip()[-2000:],
        }
        with results_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{idx + 1}/{len(samples)}] id={sid} seed={seed} ok={ok} "
            f"client_s={dt:.1f}s {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''}",
            flush=True,
        )
        if not ok:
            print(f"id={sid} failed stderr={proc.stderr[-1000:]}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
