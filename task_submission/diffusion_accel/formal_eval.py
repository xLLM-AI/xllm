"""Formal 50-sample evaluation plumbing for MiniMax-H3 Diffusion Acceleration.

The module is deliberately backend-agnostic: it plans the frozen vbench50 runs,
invokes an external xLLM generation command per sample, validates deliverables,
parses ``[diffusion_accel]`` logs from every rank, and computes the paired
PSNR/SSIM/LPIPS + denoising-speedup report required by the task statement.
It does not create model outputs by itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from . import metrics

DATASET_SHA256 = "c37c88539c665cfcd12737cf072121f7d84f4bb9af5ea1e2d697573b45b2b499"
_ASSET_ROOT = Path(__file__).resolve().parents[1]
_DATASET_CANDIDATES = [
    _ASSET_ROOT / "task_submission" / "appendix" / "vbench50_seed42.json",
    _ASSET_ROOT / "appendix" / "vbench50_seed42.json",
    _ASSET_ROOT.parent / "appendix" / "vbench50_seed42.json",
]
DEFAULT_DATASET = next((p for p in _DATASET_CANDIDATES if p.is_file()), _DATASET_CANDIDATES[0])
SPEC = {
    "width": 960,
    "height": 544,
    "frames": 124,
    "fps": 24,
    "steps": 50,
    "denoise_calls": 49,
}
THRESHOLDS = {"psnr": 25.4, "lpips": 0.12, "ssim": 0.84, "speedup": 2.1}
CONFIG_FLAGS = {
    "native": {"enabled": False, "threshold": 0.3, "power": 3.0, "raic_gain": 1.0},
    "accel": {"enabled": True, "threshold": 0.3, "power": 3.0, "raic_gain": 1.0},
    "accel_no_raic": {"enabled": True, "threshold": 0.3, "power": 3.0, "raic_gain": 0.0},
    "accel_all_refresh": {"enabled": True, "threshold": 1e-12, "power": 3.0, "raic_gain": 1.0},
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path | str, require_full: bool = True) -> Dict[str, Any]:
    """Load vbench50 and validate the minimum integrity constraints."""

    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    samples = raw.get("samples") if isinstance(raw, dict) else raw
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"dataset has no samples: {path}")
    if require_full and len(samples) != 50:
        raise ValueError(f"formal dataset must have 50 samples, got {len(samples)}")
    seen = set()
    clean = []
    for i, entry in enumerate(samples):
        if not isinstance(entry, dict):
            raise ValueError(f"sample #{i} is not an object")
        sid = int(entry["id"])
        if sid in seen:
            raise ValueError(f"duplicate sample id {sid}")
        seen.add(sid)
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"sample {sid} has empty prompt")
        clean.append(
            {
                "index": int(entry.get("index", i)),
                "id": sid,
                "seed": 42 + sid,
                "prompt": prompt,
                "dimensions": entry.get("dimensions", []),
                "source_indices": entry.get("source_indices", []),
            }
        )
    out = dict(raw) if isinstance(raw, dict) else {}
    out["samples"] = clean
    out["_path"] = str(path.resolve())
    out["_sha256"] = _sha256_file(path)
    if require_full and out["_sha256"] != DATASET_SHA256:
        raise ValueError(
            f"dataset sha256 mismatch: {out['_sha256']} != {DATASET_SHA256}"
        )
    return out


def build_plan(
    dataset_path: Path | str,
    root: Path | str,
    configs: Sequence[str] = ("native", "accel"),
    spec: Optional[Mapping[str, Any]] = None,
    require_full: bool = True,
) -> Dict[str, Any]:
    dataset = load_dataset(dataset_path, require_full=require_full)
    spec_out = dict(SPEC)
    if spec:
        spec_out.update({k: int(v) for k, v in spec.items()})
    root = Path(root)
    runs = []
    for config in configs:
        if config not in CONFIG_FLAGS:
            raise ValueError(f"unknown config {config}")
        for s in dataset["samples"]:
            out_dir = root / config / f"sample_{s['id']:04d}"
            runs.append(
                {
                    "config": config,
                    "id": s["id"],
                    "index": s["index"],
                    "seed": s["seed"],
                    "prompt": s["prompt"],
                    "out_dir": str(out_dir.resolve()),
                    "request_json": str((out_dir / "request.json").resolve()),
                    "flags": dict(CONFIG_FLAGS[config]),
                }
            )
    return {
        "schema": "diffusion_accel_formal_plan_v1",
        "generated_at": _now_utc(),
        "dataset": dataset["_path"],
        "dataset_sha256": dataset["_sha256"],
        "dataset_count": len(dataset["samples"]),
        "spec": spec_out,
        "configs": list(configs),
        "runs": runs,
    }


PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def render_command(template: str, values: Mapping[str, Any]) -> str:
    """Substitute ``{name}`` placeholders with shell-quoted values."""

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"unknown command placeholder {{{key}}}")
        return shlex.quote(str(values[key]))

    return PLACEHOLDER.sub(repl, template)


def _sample_paths(sample_dir: Path) -> Dict[str, Any]:
    return {"sample_dir": sample_dir, "frames_dir": sample_dir / "frames"}


def _find_frames(sample_dir: Path) -> Tuple[Optional[str], List[Any]]:
    frames_dir = sample_dir / "frames"
    if frames_dir.is_dir():
        files = sorted(
            p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        return "png_dir", files
    for name in ("frames.npz", "frames.npy"):
        p = sample_dir / name
        if p.is_file():
            return name, [p]
    return None, []


def load_frames(sample_dir: Path | str, expected_frames: Optional[int] = None) -> torch.Tensor:
    """Return RGB uint8 frames with shape [F,H,W,3]."""

    sample_dir = Path(sample_dir)
    kind, files = _find_frames(sample_dir)
    if kind == "png_dir":
        if not files:
            raise FileNotFoundError(f"no frame PNG/JPG in {sample_dir / 'frames'}")
        if expected_frames is not None and len(files) != expected_frames:
            raise ValueError(f"expected {expected_frames} frames, found {len(files)} in {sample_dir}")
        from PIL import Image

        arr = []
        for p in files:
            with Image.open(p) as im:
                arr.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
        stacked = np.stack(arr, axis=0)
    elif kind == "frames.npz":
        with np.load(files[0], allow_pickle=False) as data:
            key = "frames" if "frames" in data else data.files[0]
            stacked = np.asarray(data[key])
    elif kind == "frames.npy":
        stacked = np.load(files[0], allow_pickle=False)
    else:
        raise FileNotFoundError(f"frames not found in {sample_dir}")
    if stacked.ndim != 4 or stacked.shape[-1] != 3:
        raise ValueError(f"frames must be [F,H,W,3], got {stacked.shape}")
    if stacked.dtype != np.uint8:
        raise ValueError(f"frames must be uint8 RGB, got {stacked.dtype}")
    if expected_frames is not None and stacked.shape[0] != expected_frames:
        raise ValueError(f"expected {expected_frames} frames, got {stacked.shape[0]}")
    return torch.from_numpy(stacked.copy())


def load_audio_info(sample_dir: Path | str) -> Dict[str, Any]:
    sample_dir = Path(sample_dir)
    candidates = []
    for pat in ("audio.*", "*.wav", "*.flac"):
        candidates.extend(sorted(sample_dir.glob(pat)))
    uniq = []
    for p in candidates:
        if p.is_file() and p not in uniq:
            uniq.append(p)
    if not uniq:
        return {"audio_found": False, "audio_ok": False, "error": "no audio file"}
    p = uniq[0]
    info: Dict[str, Any] = {
        "audio_found": True,
        "audio_file": p.name,
        "bytes": p.stat().st_size,
    }
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                channels = w.getnchannels()
                width = w.getsampwidth()
                duration = frames / float(rate) if rate else 0.0
            info.update(
                {
                    "sample_rate": rate,
                    "channels": channels,
                    "sample_width": width,
                    "num_frames": frames,
                    "duration_s": duration,
                    "audio_ok": bool(frames > 0 and rate > 0 and duration > 0.0),
                }
            )
        except Exception as exc:  # noqa: BLE001
            info.update({"audio_ok": False, "error": repr(exc)[:200]})
    else:
        info.update({"audio_ok": bool(p.stat().st_size > 0), "error": "non-wav metadata not parsed"})
    return info


def load_record(sample_dir: Path | str) -> Dict[str, Any]:
    sample_dir = Path(sample_dir)
    for name in ("record.json", "run_meta.json", "metadata.json"):
        p = sample_dir / name
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {"value": data}
            except Exception as exc:  # noqa: BLE001
                return {"_error": f"bad {name}: {exc}"}
    return {}


LOG_PREFIX = "[diffusion_accel] "
SUMMARY_PREFIX = "[diffusion_accel_summary]"


def parse_accel_log(text: str) -> Dict[str, Any]:
    """Parse per-step JSON logs and summaries, grouped by rank."""

    ranks: Dict[str, Dict[str, Any]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if LOG_PREFIX in line:
            payload = line.split(LOG_PREFIX, 1)[1].strip()
            try:
                rec = json.loads(payload)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"line {lineno}: bad step json: {exc}")
                continue
            rank = str(rec.get("rank", "unknown"))
            bucket = ranks.setdefault(
                rank, {"steps": {}, "step_ms": [], "branches": [], "reasons": []}
            )
            step = rec.get("step")
            if step is None:
                errors.append(f"line {lineno}: missing step")
                continue
            if step in bucket["steps"]:
                errors.append(f"line {lineno}: duplicate rank {rank} step {step}")
            bucket["steps"][step] = rec
            if isinstance(rec.get("step_ms"), (int, float)):
                bucket["step_ms"].append(float(rec["step_ms"]))
            bucket["branches"].append(rec.get("branch"))
            bucket["reasons"].append(rec.get("reason"))
        elif SUMMARY_PREFIX in line:
            payload = line.split(SUMMARY_PREFIX, 1)[1].strip()
            kv = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", payload))
            rank = str(kv.get("rank", "unknown"))
            summaries[rank] = kv
    per_rank = {}
    for rank, bucket in ranks.items():
        step_nums = sorted(bucket["steps"])
        step_ms_sum = sum(bucket["step_ms"]) if bucket["step_ms"] else None
        per_rank[rank] = {
            "step_count": len(step_nums),
            "unique_steps": len(step_nums),
            "steps": step_nums,
            "branches": bucket["branches"],
            "reasons": bucket["reasons"],
            "step_ms_sum": step_ms_sum,
            "denoise_seconds_sum_step_ms": None if step_ms_sum is None else step_ms_sum / 1000.0,
            "summary": summaries.get(rank),
        }
    # Cross-rank branch consistency at each step (only when multiple ranks exist).
    branch_diffs = []
    all_ranks = sorted(per_rank)
    if len(all_ranks) > 1:
        step_sets = [set(ranks[r]["steps"]) for r in all_ranks]
        common = set.intersection(*step_sets) if step_sets else set()
        for step in sorted(common):
            vals = {ranks[r]["steps"][step].get("branch") for r in all_ranks}
            if len(vals) > 1:
                branch_diffs.append({"step": step, "branches": sorted(str(v) for v in vals)})
        for i in range(1, len(all_ranks)):
            if set(ranks[all_ranks[i]]["steps"]) != set(ranks[all_ranks[0]]["steps"]):
                errors.append("ranks have different step sets")
                break
    return {
        "per_rank": per_rank,
        "rank_count": len(per_rank),
        "summary_count": len(summaries),
        "branch_mismatches": branch_diffs,
        "errors": errors,
    }


def _read_log_text(sample_dir: Path) -> str:
    chunks = []
    for name in ("stdout.log", "stdout.txt", "run.log", "stderr.log"):
        p = sample_dir / name
        if p.is_file():
            try:
                chunks.append(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                pass
    return "\n".join(chunks)


def _timing_from_record(rec: Mapping[str, Any]) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    for key in ("denoise_seconds_by_rank", "denoise_seconds", "denoise_time_by_rank"):
        val = rec.get(key)
        if val is None:
            continue
        if isinstance(val, dict):
            out = {}
            for k, v in val.items():
                if isinstance(v, (int, float)):
                    out[str(k)] = float(v)
            if out:
                return out, f"record.{key}"
        elif isinstance(val, list) and all(isinstance(v, (int, float)) for v in val):
            if val:
                return {str(i): float(v) for i, v in enumerate(val)}, f"record.{key}"
        elif isinstance(val, (int, float)):
            return {"0": float(val)}, f"record.{key}"
    return None, None


def validate_sample_output(
    sample_dir: Path | str,
    expected_frames: int = 124,
    require_record: bool = False,
) -> Dict[str, Any]:
    sample_dir = Path(sample_dir)
    out: Dict[str, Any] = {
        "sample_dir": str(sample_dir),
        "exists": sample_dir.is_dir(),
        "valid_frames": False,
        "valid_audio": False,
        "frames_count": 0,
        "audio": {},
        "record": {},
        "accel_log": None,
        "denoise_seconds_by_rank": None,
        "denoise_source": None,
        "errors": [],
    }
    if not sample_dir.is_dir():
        out["errors"].append("sample_dir missing")
        return out
    try:
        frames = load_frames(sample_dir, expected_frames=expected_frames)
        out["frames_count"] = int(frames.shape[0])
        out["frame_shape"] = list(frames.shape[1:])
        out["valid_frames"] = True
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"frames: {exc}")
    audio = load_audio_info(sample_dir)
    out["audio"] = audio
    out["valid_audio"] = bool(audio.get("audio_ok"))
    if not out["valid_audio"]:
        out["errors"].append(f"audio: {audio.get('error', 'invalid')}")
    rec = load_record(sample_dir)
    out["record"] = rec
    if require_record and not rec:
        out["errors"].append("record.json missing")
    if rec.get("_error"):
        out["errors"].append(rec["_error"])

    log_text = _read_log_text(sample_dir)
    parsed = parse_accel_log(log_text) if log_text else {"per_rank": {}, "errors": []}
    if parsed.get("per_rank"):
        out["accel_log"] = parsed
        # Summary/step counts: accel should be 49 steps/rank; native logs may be absent.
        for rank, info in parsed["per_rank"].items():
            if info["step_count"] != max(expected_frames - 1, 1) and expected_frames == 124:
                if info["step_count"] != 49:
                    out["errors"].append(f"rank {rank}: expected 49 accel steps, got {info['step_count']}")
        if parsed.get("branch_mismatches"):
            out["errors"].append("cross-rank branch mismatch")
        for e in parsed.get("errors", []):
            out["errors"].append(f"log: {e}")

    times, src = _timing_from_record(rec)
    if times is None and parsed.get("per_rank"):
        fallback = {}
        for rank, info in parsed["per_rank"].items():
            val = info.get("denoise_seconds_sum_step_ms")
            if isinstance(val, (int, float)):
                fallback[rank] = float(val)
        if fallback:
            times, src = fallback, "log.sum_step_ms"
    out["denoise_seconds_by_rank"] = times
    out["denoise_source"] = src
    return out


def _max_rank_time(sample_dir: Path) -> Tuple[Optional[float], Optional[str]]:
    # Lightweight path: only record.json and logs are needed, not frame decoding.
    sample_dir = Path(sample_dir)
    rec = load_record(sample_dir)
    times, src = _timing_from_record(rec)
    if times is None:
        parsed = parse_accel_log(_read_log_text(sample_dir))
        fallback = {}
        for rank, info in parsed.get("per_rank", {}).items():
            v = info.get("denoise_seconds_sum_step_ms")
            if isinstance(v, (int, float)):
                fallback[rank] = float(v)
        if fallback:
            times, src = fallback, "log.sum_step_ms"
    if not times:
        return None, None
    return max(times.values()), src


def _frames_to_device_float(frames: torch.Tensor, device: str) -> torch.Tensor:
    return frames.to(device=device, dtype=torch.float32) / 255.0


def score_pair(
    native_root: Path | str,
    accel_root: Path | str,
    dataset_path: Path | str = DEFAULT_DATASET,
    config: str = "accel",
    device: str = "cpu",
    compute_lpips: bool = True,
    require_full: bool = True,
    allow_incomplete: bool = False,
    lpips_metric: Any = None,
    expected_frames: int = 124,
) -> Dict[str, Any]:
    """Score paired native/candidate outputs and produce the formal report."""

    dataset = load_dataset(dataset_path, require_full=require_full)
    native_root = Path(native_root)
    accel_root = Path(accel_root)
    lp = None
    lpips_error = None
    if compute_lpips:
        try:
            lp = lpips_metric if lpips_metric is not None else metrics.LpipsMetric.get(device)
        except Exception as exc:  # noqa: BLE001
            lpips_error = repr(exc)[:300]

    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    native_total = 0.0
    accel_total = 0.0
    timing_rows = []
    for s in dataset["samples"]:
        sid = s["id"]
        ndir = native_root / f"sample_{sid:04d}"
        adir = accel_root / f"sample_{sid:04d}"
        row: Dict[str, Any] = {
            "id": sid,
            "index": s["index"],
            "seed": s["seed"],
            "config": config,
            "dimensions": s.get("dimensions", []),
        }
        sample_errors = []
        # frames
        try:
            nf = load_frames(ndir, expected_frames=expected_frames)
            af = load_frames(adir, expected_frames=expected_frames)
            if nf.shape != af.shape:
                raise ValueError(f"shape mismatch native {tuple(nf.shape)} candidate {tuple(af.shape)}")
            # Metrics on CPU to keep the implementation stable across NPU/CPU.
            nfc = _frames_to_device_float(nf, "cpu")
            afc = _frames_to_device_float(af, "cpu")
            psnr_per_frame = metrics.psnr_frames(afc, nfc)
            ssim_per_frame = metrics.ssim_frames(afc, nfc)
            row["psnr"] = float(psnr_per_frame.mean().item())
            row["ssim"] = float(ssim_per_frame.mean().item())
            row["psnr_frames"] = [float(x) for x in psnr_per_frame.tolist()]
            row["ssim_frames"] = [float(x) for x in ssim_per_frame.tolist()]
            if lp is not None:
                # LPIPS uses [0,1] RGB frames and converts to [-1,1] internally.
                idx = list(range(afc.shape[0]))
                vals = [lp.frame(afc[i], nfc[i]) for i in idx]
                row["lpips"] = float(sum(vals) / len(vals))
                row["lpips_frames"] = vals
            else:
                row["lpips"] = None
            row["frames"] = int(afc.shape[0])
        except Exception as exc:  # noqa: BLE001
            sample_errors.append(f"frames_metrics: {exc}")
            row.update({"psnr": None, "ssim": None, "lpips": None, "frames": 0})

        naudio = load_audio_info(ndir)
        aaudio = load_audio_info(adir)
        row["native_audio"] = naudio
        row["accel_audio"] = aaudio
        row["audio_ok"] = bool(naudio.get("audio_ok") and aaudio.get("audio_ok"))
        if not row["audio_ok"]:
            sample_errors.append("audio invalid or missing")

        ntime, nsrc = _max_rank_time(ndir)
        atime, asrc = _max_rank_time(adir)
        row["native_denoise_s_max_rank"] = ntime
        row["accel_denoise_s_max_rank"] = atime
        row["native_denoise_source"] = nsrc
        row["accel_denoise_source"] = asrc
        if ntime is None or atime is None or atime <= 0:
            sample_errors.append("denoise timing missing")
        else:
            native_total += ntime
            accel_total += atime
            timing_rows.append((sid, ntime, atime))

        # Record accel log counts if available.
        parsed = parse_accel_log(_read_log_text(adir))
        row["accel_log_rank_count"] = parsed.get("rank_count", 0)
        if parsed.get("branch_mismatches"):
            sample_errors.append("cross-rank branch mismatch")
        if parsed.get("errors"):
            sample_errors.extend(f"log: {e}" for e in parsed["errors"])
        row["steps"] = parsed.get("per_rank", {})

        if sample_errors:
            row["errors"] = sample_errors
            errors.extend(f"sample {sid}: {e}" for e in sample_errors)
        rows.append(row)

    complete_rows = [
        r for r in rows
        if r.get("psnr") is not None and r.get("ssim") is not None and r.get("lpips") is not None
    ]
    metric_rows = [
        r for r in rows
        if r.get("psnr") is not None and r.get("ssim") is not None
    ]

    def mean_field(field: str, source: List[Dict[str, Any]]) -> Optional[float]:
        vals = [r[field] for r in source if isinstance(r.get(field), (int, float))]
        return float(sum(vals) / len(vals)) if vals else None

    aggregate = {
        "psnr_mean": mean_field("psnr", metric_rows),
        "ssim_mean": mean_field("ssim", metric_rows),
        "lpips_mean": mean_field("lpips", complete_rows),
        "n_total": len(rows),
        "n_metric_scored": len(metric_rows),
        "n_lpips_scored": len(complete_rows),
        "n_audio_ok": sum(1 for r in rows if r["audio_ok"]),
        "n_timing": len(timing_rows),
        "native_denoise_total_s": native_total if timing_rows else None,
        "accel_denoise_total_s": accel_total if timing_rows else None,
        "speedup": (native_total / accel_total) if accel_total > 0 else None,
        "denoise_aggregation": "sum over samples of max rank time",
    }
    passed = {
        "psnr": bool(aggregate["psnr_mean"] is not None and aggregate["psnr_mean"] > THRESHOLDS["psnr"]),
        "ssim": bool(aggregate["ssim_mean"] is not None and aggregate["ssim_mean"] > THRESHOLDS["ssim"]),
        "lpips": bool(aggregate["lpips_mean"] is not None and aggregate["lpips_mean"] < THRESHOLDS["lpips"]),
        "speedup": bool(aggregate["speedup"] is not None and aggregate["speedup"] > THRESHOLDS["speedup"]),
    }
    full = len(rows) == 50 if require_full else len(rows) > 0
    all_samples_ok = all(not r.get("errors") for r in rows)
    can_accept = bool(
        full
        and all_samples_ok
        and len(metric_rows) == len(rows)
        and len(complete_rows) == len(rows)
        and lp is not None
        and all(passed.values())
    )
    reasons = []
    if not full:
        reasons.append("sample set is not the formal 50")
    if errors:
        reasons.append(f"{len(errors)} sample/log errors")
    if lp is None:
        reasons.append(f"LPIPS unavailable: {lpips_error or 'disabled'}")
    for k, v in passed.items():
        if not v:
            reasons.append(f"threshold not met: {k}")

    report = {
        "schema": "diffusion_accel_formal_report_v1",
        "generated_at": _now_utc(),
        "dataset": dataset["_path"],
        "dataset_sha256": dataset["_sha256"],
        "config": config,
        "thresholds": dict(THRESHOLDS),
        "aggregate": aggregate,
        "passed_thresholds": passed,
        "formal_acceptance": can_accept,
        "acceptance_reasons": reasons,
        "errors": errors,
        "lpips_error": lpips_error,
        "rows": rows,
    }
    return report


def write_report(report: Mapping[str, Any], out_dir: Path | str) -> Dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "formal_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_dir / "per_sample_scores.csv"
    fields = [
        "id", "index", "seed", "config", "psnr", "ssim", "lpips", "frames",
        "audio_ok", "native_denoise_s_max_rank", "accel_denoise_s_max_rank",
        "native_denoise_source", "accel_denoise_source", "errors",
    ]
    import csv

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in report.get("rows", []):
            rr = dict(r)
            if rr.get("errors"):
                rr["errors"] = "; ".join(rr["errors"])
            w.writerow({k: rr.get(k) for k in fields})
    md_path = out_dir / "formal_summary.md"
    agg = report.get("aggregate", {})
    passed = report.get("passed_thresholds", {})
    lines = [
        "# Diffusion Acceleration 正式评测汇总",
        "",
        f"生成时间：{report.get('generated_at')}",
        f"配置：{report.get('config')}",
        f"数据集：`{report.get('dataset')}`",
        f"正式验收：**{'PASS' if report.get('formal_acceptance') else 'NOT ACCEPTED'}**",
        "",
        "| 指标 | 数值 | 阈值 | 判定 |",
        "| --- | ---: | ---: | --- |",
    ]
    def fmt(v, nd=6):
        return "-" if v is None else f"{v:.{nd}f}"
    lines += [
        f"| PSNR (dB) | {fmt(agg.get('psnr_mean'), 4)} | > 25.4 | {'通过' if passed.get('psnr') else '未通过'} |",
        f"| SSIM | {fmt(agg.get('ssim_mean'), 6)} | > 0.84 | {'通过' if passed.get('ssim') else '未通过'} |",
        f"| LPIPS | {fmt(agg.get('lpips_mean'), 6)} | < 0.12 | {'通过' if passed.get('lpips') else '未通过'} |",
        f"| 联合去噪加速比 | {fmt(agg.get('speedup'), 4)} | > 2.1 | {'通过' if passed.get('speedup') else '未通过'} |",
        "",
        f"样本数：{agg.get('n_total')}，指标样本：{agg.get('n_metric_scored')}，LPIPS 样本：{agg.get('n_lpips_scored')}，音频有效：{agg.get('n_audio_ok')}，计时样本：{agg.get('n_timing')}",
        "",
        f"未通过原因：{'；'.join(report.get('acceptance_reasons', [])) or '无'}",
        f"错误：{'；'.join(report.get('errors', [])) or '无'}",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}
