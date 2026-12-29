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
"""Score paired MiniMax-H3 raw outputs and synchronized denoising logs on CPU."""

import argparse
import hashlib
import json
import math
import re
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.logger import logger

_DATASET = Path(__file__).with_name("vbench50_seed42.json")
_DATASET_SHA256 = "c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499"
_ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
_CALIBRATION_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"
_VIDEO_SHAPE = (124, 544, 960, 3)
_SAMPLE_RATE = 32000
_AUDIO_SHAPE = (2, math.floor(124 / 24 * _SAMPLE_RATE + 0.5))
_MODES = ("off", "on")
_STAGES = ("gate_ms", "dit_ms", "estimate_ms", "scheduler_ms", "correction_ms", "verify_ms")
_MEMORY = (
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "cache_peak_bytes",
    "allocated_before_bytes",
    "allocated_after_bytes",
    "active_before_bytes",
    "active_after_bytes",
    "reserved_before_bytes",
    "reserved_after_bytes",
    "cache_after_bytes",
)
_METRICS = ("psnr_db", "lpips", "ssim")
_Record = dict[str, Any]


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _samples(path: Path) -> list[_Record]:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _DATASET_SHA256:
        raise ValueError(f"{path}: expected the frozen VBench 50 appendix")
    return json.loads(raw)["samples"]


def _load_lpips() -> tuple[torch.nn.Module, _Record]:
    import lpips
    import torchvision

    backbone = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    if not backbone.is_file():
        raise FileNotFoundError(f"{backbone}: prepare the AlexNet weights per METRICS.md")
    calibration = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    metadata = {
        "device": "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "lpips": version("lpips"),
        "alexnet_sha256": _sha256(backbone),
        "alex_v0.1_sha256": _sha256(calibration),
        "script_sha256": _sha256(Path(__file__)),
        "dataset_sha256": _DATASET_SHA256,
    }
    if (
        metadata["alexnet_sha256"] != _ALEXNET_SHA256
        or metadata["alex_v0.1_sha256"] != _CALIBRATION_SHA256
        or metadata["lpips"] != "0.1.4"
    ):
        raise ValueError("Expected torchvision AlexNet ImageNet V1 and lpips==0.1.4")
    model = lpips.LPIPS(net="alex", version="0.1", verbose=False).cpu().eval()
    return model, metadata


def _ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-frame channel-mean SSIM with population moments and valid windows."""
    offset = torch.arange(-5, 6, dtype=torch.float32)
    kernel = torch.softmax(-0.5 * (offset / 1.5).square(), dim=0)
    moments = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
    groups = moments.shape[1]
    window = kernel.view(1, 1, 1, 11).repeat(groups, 1, 1, 1)
    moments = F.conv2d(moments, window, groups=groups)
    moments = F.conv2d(moments, window.transpose(2, 3), groups=groups)
    mx, my, xx, yy, xy = moments.chunk(5, dim=1)
    luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
    contrast = (2 * (xy - mx * my) + 0.03**2) / ((xx - mx.square()) + (yy - my.square()) + 0.03**2)
    return (luminance * contrast).mean(dim=(1, 2, 3))


@torch.inference_mode()
def _score_video(
    reference: np.ndarray,
    candidate: np.ndarray,
    model: torch.nn.Module,
    batch_size: int,
) -> _Record:
    batches = []
    for start in range(0, len(reference), batch_size):
        x, y = [
            torch.from_numpy(raw[start : start + batch_size]).permute(0, 3, 1, 2).float() / 255
            for raw in (reference, candidate)
        ]
        mse = (x - y).square().mean(dim=(1, 2, 3))
        psnr = -10.0 * torch.log10(mse)
        lpips = model(2 * x - 1, 2 * y - 1).flatten()
        batches.append(torch.stack([psnr, lpips, _ssim(x, y)], dim=1))
    scores = torch.cat(batches).double()
    if not torch.isfinite(scores[:, 1:]).all() or torch.isnan(scores[:, 0]).any():
        raise ValueError("Non-finite video scores")
    return {
        **dict(zip(_METRICS, scores.mean(dim=0).tolist(), strict=True)),
        "exact_frames": int(torch.isposinf(scores[:, 0]).sum()),
    }


def _audio(path: Path) -> _Record:
    if path.stat().st_size != math.prod(_AUDIO_SHAPE) * 4:
        raise ValueError(f"{path}: expected stereo FP32 {_AUDIO_SHAPE}")
    samples = np.fromfile(path, dtype="<f4").reshape(_AUDIO_SHAPE)
    if not np.isfinite(samples).all():
        raise ValueError(f"{path}: non-finite waveform")
    return {
        "sampling_rate": _SAMPLE_RATE,
        "samples_per_channel": samples.shape[1],
        "duration_s": samples.shape[1] / _SAMPLE_RATE,
        "peak": np.abs(samples).max(axis=1).tolist(),
        "rms": np.sqrt(np.square(samples.astype(np.float64)).mean(axis=1)).tolist(),
        "fraction_abs_ge_1": (np.abs(samples) >= 1).mean(axis=1).tolist(),
        "sha256": _sha256(path),
    }


def _read_input(folder: Path, sample: _Record) -> _Record:
    path = folder / "input.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "id": sample["id"],
        "prompt": sample["prompt"],
        "seed": 42 + sample["id"],
        "dimensions": sample["dimensions"],
        "width": 960,
        "height": 544,
        "frames": 124,
        "fps": 24,
        "sigma_points": 50,
        "sampling_rate": _SAMPLE_RATE,
    }
    for key, value in expected.items():
        if data[key] != value:
            raise ValueError(f"{path}: unexpected {key}")
    if data["warmup_completed"] is not True:
        raise ValueError(f"{path}: missing warmup")
    for key in ("model_id", "embedding_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", data[key]):
            raise ValueError(f"{path}: invalid {key}")
    return data


def _rank_log(path: Path, rank: int, sample_id: int, enabled: bool) -> _Record:
    log = json.loads(path.read_text(encoding="utf-8"))
    if (log["id"], log["rank"], log["seed"], log["sampling_rate"]) != (
        sample_id,
        rank,
        42 + sample_id,
        _SAMPLE_RATE,
    ) or log["enabled"] is not enabled:
        raise ValueError(f"{path}: wrong request, rank or mode")
    if not math.isfinite(log["denoise_ms"]) or log["denoise_ms"] <= 0:
        raise ValueError(f"{path}: invalid denoise_ms")
    if not log["noise_hash"] or not log["embedding_hash"]:
        raise ValueError(f"{path}: missing input fingerprint")
    if any(type(log[k]) is not int or log[k] < 0 for k in _MEMORY):
        raise ValueError(f"{path}: invalid memory statistics")
    if log["cache_after_bytes"] or (not enabled and log["cache_peak_bytes"]):
        raise ValueError(f"{path}: cache not released or allocated while disabled")
    if not all(math.isfinite(log[k]) for k in ("threshold", "power")):
        raise ValueError(f"{path}: invalid gate configuration")
    if len(log["steps"]) != 49:
        raise ValueError(f"{path}: expected 49 sampling intervals")
    for i, step in enumerate(log["steps"]):
        if (step["step"], step["video_position"], step["audio_position"]) != (i, i + 1, i + 1):
            raise ValueError(f"{path}: invalid sampling position at step {i}")
        if step["branch"] not in ("refresh", "reuse") or not step["reason"]:
            raise ValueError(f"{path}: invalid branch or reason at step {i}")
        if (not enabled or i < 2) and step["branch"] != "refresh":
            raise ValueError(f"{path}: invalid reuse at step {i}")
        if type(step["corrected"]) is not bool or (
            step["corrected"] and (not i or step["branch"] != "refresh" or log["steps"][i - 1]["branch"] != "reuse")
        ):
            raise ValueError(f"{path}: invalid correction at step {i}")
        if any(not math.isfinite(step[k]) or step[k] < 0 for k in _STAGES):
            raise ValueError(f"{path}: invalid stage time at step {i}")
        if any(not 0 <= step[k] < 1 or (i > 0 and step[k] <= log["steps"][i - 1][k]) for k in ("t_video", "t_audio")):
            raise ValueError(f"{path}: invalid solver time at step {i}")
    return log


def _request(folder: Path, sample_id: int, enabled: bool) -> _Record:
    logs = [_rank_log(folder / f"rank_{r}.json", r, sample_id, enabled) for r in range(8)]
    first = logs[0]
    steps = first["steps"]
    for log in logs[1:]:
        for key in ("threshold", "power", "noise_hash", "embedding_hash"):
            if log[key] != first[key]:
                raise ValueError(f"{folder}: ranks disagree on {key}")
        for a, b in zip(steps, log["steps"], strict=True):
            if any(a[k] != b[k] for k in ("branch", "corrected", "t_video", "t_audio")):
                raise ValueError(f"{folder}: ranks disagree at step {a['step']}")
    slowest = max(logs, key=lambda r: r["denoise_ms"])
    video = folder / "video.rgb"
    if video.stat().st_size != math.prod(_VIDEO_SHAPE):
        raise ValueError(f"{video}: expected raw RGB uint8 {_VIDEO_SHAPE}")
    return {
        "noise_hash": first["noise_hash"],
        "embedding_hash": first["embedding_hash"],
        "config": {k: first[k] for k in ("enabled", "threshold", "power")},
        "grid": [(s["t_video"], s["t_audio"]) for s in steps],
        "denoise_ms": slowest["denoise_ms"],
        "slowest_rank": slowest["rank"],
        "refresh": sum(s["branch"] == "refresh" for s in steps),
        "reuse": sum(s["branch"] == "reuse" for s in steps),
        "corrections": sum(s["corrected"] for s in steps),
        "ranks": [
            {
                **{k: log[k] for k in ("rank", "denoise_ms", *_MEMORY)},
                "stage_ms": {k: math.fsum(s[k] for s in log["steps"]) for k in _STAGES},
            }
            for log in logs
        ],
        "audio": _audio(folder / "audio.f32"),
    }


def _pairs(root: Path, samples: list[_Record]) -> list[_Record]:
    pairs = []
    for sample in samples:
        sample_id = sample["id"]
        pair = {"id": sample_id, "dimensions": sample["dimensions"]}
        for mode in _MODES:
            folder = root / mode / str(sample_id)
            data = _read_input(folder, sample)
            pair[mode] = _request(folder, sample_id, mode == "on")
            pair[mode]["video_sha256"] = _sha256(folder / "video.rgb")
            if data["capture_sha256"] != {
                "video.rgb": pair[mode]["video_sha256"],
                "audio.f32": pair[mode]["audio"]["sha256"],
                "evaluate.py": _sha256(Path(__file__)),
            }:
                raise ValueError(f"{folder}: raw media or scoring script changed after capture")
            pair[mode]["embedding_sha256"] = data["embedding_sha256"]
            pair[mode]["model_id"] = data["model_id"]
            for key in ("model_id", "config", "grid"):
                if pairs and pair[mode][key] != pairs[0][mode][key]:
                    raise ValueError(f"{folder}: mixed {key}")
        for key in ("grid", "model_id", "embedding_sha256", "embedding_hash", "noise_hash"):
            if pair["off"][key] != pair["on"][key]:
                raise ValueError(f"ID {sample_id}: unpaired {key}")
        pairs.append(pair)
    return pairs


def _totals(requests: list[_Record]) -> _Record:
    slowest = [r["ranks"][r["slowest_rank"]] for r in requests]
    return {
        "config": requests[0]["config"],
        "denoise_ms": math.fsum(r["denoise_ms"] for r in requests),
        "slowest_rank_stage_ms": {k: math.fsum(r["stage_ms"][k] for r in slowest) for k in _STAGES},
        **{k: sum(r[k] for r in requests) for k in ("refresh", "reuse", "corrections")},
        "per_rank_max_bytes": [{k: max(r["ranks"][rank][k] for r in requests) for k in _MEMORY} for rank in range(8)],
    }


def _summary(pairs: list[_Record], samples: list[_Record]) -> _Record:
    if len(pairs) != 50 or [p["id"] for p in pairs] != [s["id"] for s in samples]:
        raise ValueError("Expected exactly the 50 paired appendix IDs in order")
    totals = {mode: _totals([p[mode] for p in pairs]) for mode in _MODES}
    speedup = totals["off"]["denoise_ms"] / totals["on"]["denoise_ms"]
    scores = {k: math.fsum(p[k] for p in pairs) / 50 for k in _METRICS}
    checks = {
        "psnr_db": scores["psnr_db"] > 25.4,
        "lpips": scores["lpips"] < 0.12,
        "ssim": scores["ssim"] > 0.84,
        "speedup": speedup > 2.1,
    }
    return {
        "samples": len(pairs),
        **scores,
        "speedup": speedup,
        **totals,
        "checks": checks,
        "four_metrics_pass": all(checks.values()),
        "audio_quality": "pending_separate_review",
    }


def _write_json(path: Path, data: _Record) -> None:
    # A zero MSE is mathematically +infinity. JSON has no infinity literal.
    if data.get("psnr_db") == math.inf:
        data = {**data, "psnr_db": "+inf"}
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=_DATASET)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--diagnostic-id", type=int, help="One VBench ID, no acceptance decision")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    samples = _samples(args.dataset)
    diagnostic = args.diagnostic_id is not None
    if diagnostic:
        samples = [s for s in samples if s["id"] == args.diagnostic_id]
        if not samples:
            parser.error("diagnostic ID must come from the frozen appendix")
    pairs = _pairs(args.root, samples)
    if args.check_only:
        logger.info("Validated input pairing, raw sizes, audio and rank logs for %s pairs", len(pairs))
        return
    model, metadata = _load_lpips()
    metadata.update({"threads": args.threads, "batch_size": args.batch_size})
    output = args.root / ("diagnostics" if diagnostic else "scores")
    output.mkdir(exist_ok=True)
    if not diagnostic and (output / "summary.json").exists():
        parser.error("scores/summary.json already exists. Use a fresh run directory to preserve the previous run.")
    for pair in pairs:
        videos = []
        for mode in _MODES:
            path = args.root / mode / str(pair["id"]) / "video.rgb"
            videos.append(np.memmap(path, mode="c", dtype=np.uint8, shape=_VIDEO_SHAPE))
        pair.update(_score_video(videos[0], videos[1], model, args.batch_size))
        pair["speedup"] = pair["off"]["denoise_ms"] / pair["on"]["denoise_ms"]
        pair["diagnostic_only"] = diagnostic
        pair["implementation"] = metadata
        _write_json(output / f"{pair['id']}.json", pair)
        logger.info("Scored VBench ID %s", pair["id"])
    if diagnostic:
        logger.info("Diagnostic only. No acceptance decision.")
        return
    result = _summary(pairs, samples)
    result.update({"implementation": metadata, "model_id": pairs[0]["off"]["model_id"]})
    _write_json(output / "summary.json", result)
    logger.info("Four metric checks: %s. Audio quality requires separate review.", result["checks"])


if __name__ == "__main__":
    main()
