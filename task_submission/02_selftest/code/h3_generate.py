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
"""Send one MiniMax-H3 T2VA request to xLLM /v1/video/generation.

Usage:
  python3 h3_generate.py --conditioning conditioning_654.pt --out out.mp4 \
      --size 960*544 --frames 124 --steps 50 --seed 696 --port 18100
"""

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditioning", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--model", default="minimax-h3")
    ap.add_argument("--size", default="960*544")
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-type", default="base64")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--request-json", default=None)
    ap.add_argument("--request-id", default=None)
    args = ap.parse_args()

    import torch

    cond = torch.load(args.conditioning, map_location="cpu", weights_only=True)
    emb = cond["prompt_embed"]
    if emb.ndim == 3 and emb.shape[0] == 1:
        emb = emb.squeeze(0)
    embedding = emb.float().contiguous()
    tags = cond["prompt_token_tags"].tolist()
    payload = {
        "model": args.model,
        "input": {
            "prompt": cond["prompt"],
            "prompt_embed": {
                "name": "prompt_embed",
                "datatype": "FP32",
                "shape": list(embedding.shape),
                "contents": {"fp32_contents": embedding.flatten().tolist()},
                "parameters": {"prompt_token_tags": {"int64_tensor_param": tags}},
            },
        },
        "parameters": {
            "size": args.size,
            "num_inference_steps": args.steps,
            "seed": args.seed,
            "num_frames": args.frames,
            "fps": args.fps,
            "sampling_rate": 32000,
            "flow_shift": 12.0,
            "guidance_scale": 1.0,
            "num_videos_per_prompt": 1,
            "output_type": args.output_type,
        },
    }
    if args.request_id:
        payload["request_id"] = args.request_id
    if args.request_json:
        Path(args.request_json).write_text(json.dumps(payload))
    url = f"http://{args.host}:{args.port}/v1/video/generation"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        body = resp.read()
    dt = time.perf_counter() - t0
    result = json.loads(body)
    if "output" not in result:
        raise RuntimeError(f"request failed: {result}")
    results = result["output"].get("results", [])
    if not results:
        raise RuntimeError(f"no results: {result}")
    video = results[0].get("video", {})
    if "base64" in video and video["base64"]:
        Path(args.out).write_bytes(base64.b64decode(video["base64"], validate=True))
    elif "url" in video and video["url"]:
        with urllib.request.urlopen(video["url"], timeout=600) as r2:
            Path(args.out).write_bytes(r2.read())
    else:
        raise RuntimeError(f"no video payload keys={list(video.keys())}")
    print(
        f"OK latency={dt:.3f}s size={Path(args.out).stat().st_size} "
        f"out={args.out} results_meta={ {k: v for k, v in results[0].items() if k != 'video'} }",
        flush=True,
    )


if __name__ == "__main__":
    main()
