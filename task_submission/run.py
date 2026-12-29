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

"""Run the fixed VBench pairs against a local native xLLM MiniMax-H3 server."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.logger import logger
from task_submission.prepare import DATASET_SHA256, check_model, embedding_hash, load_samples

SPEC = {"width": 960, "height": 544, "frames": 124, "fps": 24, "sampling_rate": 32000, "sigma_points": 50}
MODEL_NAME = "MiniMax-H3"
INTERVALS = SPEC["sigma_points"] - 1
AUDIO_SAMPLES = round(SPEC["frames"] * SPEC["sampling_rate"] / SPEC["fps"])


def _read_embedding(sample: dict, features: Path, manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    sample_id = str(sample["id"])
    with np.load(features / f"{sample_id}.npz", allow_pickle=False) as saved:
        embedding, tags = saved["embedding"], saved["tags"]
        if (
            saved["prompt"].item() != sample["prompt"]
            or embedding_hash(embedding, tags) != manifest["embedding_sha256"][sample_id]
        ):
            raise ValueError(f"Conditioning changed for sample {sample_id}")
    return embedding, tags


def _metadata(sample: dict, manifest: dict) -> dict:
    return {
        **SPEC,
        "id": sample["id"],
        "prompt": sample["prompt"],
        "dimensions": sample["dimensions"],
        "seed": 42 + sample["id"],
        "model_id": manifest["model_id"],
        "embedding_sha256": manifest["embedding_sha256"][str(sample["id"])],
        "warmup_completed": True,
    }


def _payload(meta: dict, embedding: np.ndarray, tags: np.ndarray, eval_id: int) -> dict:
    # v0.12.0 stacks the batch dimension in DiTForwardInputBuilder.
    return {
        "model": MODEL_NAME,
        "input": {
            "prompt": meta["prompt"],
            "prompt_embed": {
                "name": "prompt_embed",
                "datatype": "FP32",
                "shape": list(embedding.shape),
                "contents": {"fp32_contents": embedding.ravel().tolist()},
                "parameters": {
                    "prompt_token_tags": {"int64_tensor_param": tags.tolist()},
                    "h3_eval_id": {"int64_param": eval_id},
                },
            },
        },
        "parameters": {
            "size": f"{meta['width']}*{meta['height']}",
            "num_frames": meta["frames"],
            "fps": meta["fps"],
            "num_inference_steps": INTERVALS,
            "seed": meta["seed"],
            "sampling_rate": meta["sampling_rate"],
            "guidance_scale": 1.0,
            "num_videos_per_prompt": 1,
            "output_type": "base64",
        },
    }


def _request(port: int, payload: dict, meta: dict) -> bytes:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/video/generation",
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=7200) as response:
        (result,) = json.load(response)["output"]["results"]
    for field in ("width", "height", "seed", "fps", "num_frames"):
        if float(result[field]) != meta["frames" if field == "num_frames" else field]:
            raise ValueError(f"Unexpected xLLM {field}: {result[field]}")
    movie = base64.b64decode(result["video"]["base64"], validate=True)
    if not movie:
        raise ValueError("Empty video response")
    return movie


def _check_output(folder: Path, meta: dict, enabled: bool, eval_id: int) -> tuple[str, str]:
    # These are raw, pre-FFmpeg server dumps. Never score a decoded MP4.
    if (folder / "video.rgb").stat().st_size != SPEC["width"] * SPEC["height"] * SPEC["frames"] * 3:
        raise ValueError(f"Missing RGB frames in {folder}")
    audio = np.fromfile(folder / "audio.f32", dtype="<f4")
    if audio.size != 2 * AUDIO_SAMPLES or not np.isfinite(audio).all():
        raise ValueError(f"Invalid stereo waveform in {folder}")
    signatures = set()
    branches = set()
    for rank in range(8):
        path = folder / f"rank_{rank}.json"
        record = json.loads(path.read_bytes())
        if (
            record["id"] != eval_id
            or record["rank"] != rank
            or record["seed"] != meta["seed"]
            or record["enabled"] is not enabled
            or record["sampling_rate"] != meta["sampling_rate"]
            or not math.isfinite(record["denoise_ms"])
            or record["denoise_ms"] <= 0
            or len(record["steps"]) != INTERVALS
            or record["cache_after_bytes"] != 0
        ):
            raise ValueError(f"Invalid request, timing, or cache lifecycle in {path}")
        signatures.add((record["noise_hash"], record["embedding_hash"]))
        decisions = tuple(step["branch"] for step in record["steps"])
        if not set(decisions) <= ({"refresh", "reuse"} if enabled else {"refresh"}):
            raise ValueError(f"Unexpected branch in {path}")
        branches.add(decisions)
    if len(signatures) != 1 or len(branches) != 1:
        raise ValueError(f"Ranks disagree on inputs or branches in {folder}")
    return signatures.pop()


def _capture_hashes(folder: Path) -> dict[str, str]:
    result = {}
    for name in ("video.rgb", "audio.f32", "evaluate.py"):
        path = Path(__file__).with_name(name) if name == "evaluate.py" else folder / name
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _existing(folder: Path, meta: dict, enabled: bool) -> tuple[str, str]:
    expected = {**meta, "capture_sha256": _capture_hashes(folder)}
    if json.loads((folder / "input.json").read_bytes()) != expected:
        raise ValueError(f"Input mismatch in {folder}")
    return _check_output(folder, meta, enabled, meta["id"])


def run(args: argparse.Namespace) -> None:
    samples = load_samples()
    if args.smoke:
        samples = samples[:1]
    manifest = json.loads((args.features / "manifest.json").read_bytes())
    if manifest["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Feature manifest does not match the frozen dataset")
    check_model(args.model, manifest)
    enabled = args.mode == "on"
    folder = args.root / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    baseline = {}
    if enabled:
        for sample in samples:
            baseline[sample["id"]] = _existing(
                args.root / "off" / str(sample["id"]), _metadata(sample, manifest), False
            )
    # The extra call uses the first frozen prompt. Its directory is never a scored ID.
    for index, sample in enumerate([samples[0], *samples]):
        eval_id = -1 if index == 0 else sample["id"]
        target = folder / str(eval_id)
        meta = _metadata(sample, manifest)
        embedding, tags = _read_embedding(sample, args.features, manifest)
        if target.exists() and index > 0:
            if not args.resume:
                raise FileExistsError(f"Use a new output root or verify existing samples with --resume: {target}")
            signature = _existing(target, meta, enabled)
            if enabled and signature != baseline[eval_id]:
                raise ValueError(f"Unpaired noise or features in {target}")
            logger.info("Verified existing %s", target)
            continue

        logger.info("%s %d/%d, VBench %d (capture %d)", args.mode, index, len(samples), sample["id"], eval_id)
        previous = target / "rank_0.json"
        stamp = previous.stat().st_mtime_ns if previous.exists() else None
        movie = _request(args.port, _payload(meta, embedding, tags, eval_id), meta)
        if previous.stat().st_mtime_ns == stamp:
            raise ValueError(f"No fresh server capture in {target}. Check XLLM_H3_EVAL_DIR.")
        signature = _check_output(target, meta, enabled, eval_id)
        if enabled and signature != baseline[sample["id"]]:
            raise ValueError(f"Unpaired noise or features in {target}")
        (target / "preview.mp4").write_bytes(movie)
        if index > 0:
            meta["capture_sha256"] = _capture_hashes(target)
            (target / "input.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Completed %s with %d measured requests plus warmup", args.mode, len(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("off", "on"))
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument(
        "--smoke", action="store_true", help="One full-resolution pair member only. Not an acceptance run."
    )
    parser.add_argument("--resume", action="store_true", help="Verify and skip only complete existing samples")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
