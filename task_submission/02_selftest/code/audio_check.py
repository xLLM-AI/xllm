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
"""Audio integrity and paired quality checks for the 50 raw stereo f32 dumps.

The raw F32 dumps carry no rate metadata, so the sample rate is verified
independently with ffprobe against the encoded audio track of the delivered
mp4 files (--encode-dir). Missing base/accel pairs are reported explicitly
instead of being skipped: every aggregate ``all_*`` flag is false unless the
full expected ID set is present and every check passes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def stats(x: np.ndarray, sr: int) -> dict:
    x = x.astype(np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    dc = float(np.mean(x)) if x.size else 0.0
    clip = float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
    finite = bool(np.isfinite(x).all())
    n = int(x.shape[-1]) if x.ndim >= 2 else int(x.size)
    return {
        "shape": list(x.shape),
        "samples": n,
        "duration_s_at_32k": n / 32000,
        "channels": int(x.shape[0]) if x.ndim == 2 else 1,
        "finite": finite,
        "peak": peak,
        "rms": rms,
        "dc": dc,
        "clip_fraction": clip,
        "sample_rate_from_raw_dump": sr,
    }


def paired_metrics(base: np.ndarray, acc: np.ndarray) -> dict:
    n = min(base.shape[-1], acc.shape[-1])
    b = base[:, :n].astype(np.float64)
    a = acc[:, :n].astype(np.float64)
    diff = a - b
    mse = float(np.mean(diff**2))
    sig = float(np.mean(b**2))
    snr = float(10.0 * np.log10((sig + 1e-30) / (mse + 1e-30)))
    corr = float(np.corrcoef(b.flatten(), a.flatten())[0, 1]) if b.size > 1 else 0.0
    # log-magnitude spectrum distance (per channel mean)
    import torch

    bt = torch.from_numpy(b.astype(np.float32))
    at = torch.from_numpy(a.astype(np.float32))
    win = 1024
    hop = 256
    sb = torch.stft(bt, n_fft=win, hop_length=hop, return_complex=True).abs()
    sa = torch.stft(at, n_fft=win, hop_length=hop, return_complex=True).abs()
    lb = torch.log1p(sb)
    la = torch.log1p(sa)
    spec_cos = float(torch.nn.functional.cosine_similarity(lb.flatten().unsqueeze(0), la.flatten().unsqueeze(0)).item())
    spec_l1 = float((la - lb).abs().mean().item())
    return {
        "snr_db": snr,
        "waveform_corr": corr,
        "logmag_spectrum_cosine": spec_cos,
        "logmag_l1": spec_l1,
    }


def ffprobe_audio_sample_rate(path: Path, ffprobe: str) -> int:
    """Read the actual audio-track sample rate from an encoded file."""
    out = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not out:
        raise RuntimeError(f"{path}: encoded file has no audio track")
    return int(out.splitlines()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/logs/raw")
    ap.add_argument("--base-prefix", default="base50")
    ap.add_argument("--accel-prefix", default="acc50")
    ap.add_argument(
        "--encode-dir",
        default="",
        help="directory with base_<id>.mp4 / accel_<id>.mp4; "
        "audio-track sample rates are verified here with "
        "ffprobe (independent of the raw dumps)",
    )
    ap.add_argument(
        "--encode-base-prefix",
        default="",
        help="mp4 filename prefix for the base mode in --encode-dir (default: --base-prefix)",
    )
    ap.add_argument(
        "--encode-accel-prefix",
        default="",
        help="mp4 filename prefix for the accel mode in --encode-dir (default: --accel-prefix)",
    )
    ap.add_argument(
        "--skip-encode-check",
        action="store_true",
        help="skip ffprobe verification (aggregates then report sample_rate_verified=false)",
    )
    ap.add_argument("--samples-json", default="/work/task/vbench50_seed42.json")
    ap.add_argument("--sample-rate", type=int, default=32000, help="expected sample rate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ffprobe = shutil.which("ffprobe")
    if args.skip_encode_check:
        ffprobe = None
    elif ffprobe is None:
        raise RuntimeError(
            "ffprobe not found; install static-ffmpeg (pip install "
            "static-ffmpeg) or pass --skip-encode-check explicitly to "
            "mark sample rates as unverified"
        )

    with open(args.samples_json, encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    ids = [int(s["id"]) for s in samples]
    raw_dir = Path(args.raw_dir)
    rows: list[dict] = []
    missing_ids: list[int] = []
    encode_rates: dict[int, dict[str, int]] = {}
    encode_bad: list[str] = []
    for sid in ids:
        bp = raw_dir / f"{args.base_prefix}_{sid}_audio.f32"
        apth = raw_dir / f"{args.accel_prefix}_{sid}_audio.f32"
        if not bp.exists() or not apth.exists():
            missing_ids.append(sid)
            continue
        b = np.fromfile(bp, dtype=np.float32)
        a = np.fromfile(apth, dtype=np.float32)
        # Stereo [2, 165333] flattened by raw dump; infer channels from size
        # (dump log records shape; fall back to mono when not even).
        n_total = b.size
        if n_total % 2 == 0 and b.size == a.size:
            b2 = b.reshape(2, -1)
            a2 = a.reshape(2, -1)
        else:
            b2 = b.reshape(1, -1)
            a2 = a.reshape(1, -1)
        rec = {
            "id": sid,
            "base": stats(b2, 0),
            "accel": stats(a2, 0),
            "paired": paired_metrics(b2, a2),
        }
        if ffprobe is not None:
            rates: dict[str, int] = {}
            encode_prefixes = (
                ("base", args.encode_base_prefix or args.base_prefix),
                ("accel", args.encode_accel_prefix or args.accel_prefix),
            )
            for mode, prefix in encode_prefixes:
                enc = Path(args.encode_dir) / f"{prefix}_{sid}.mp4"
                if not enc.exists():
                    encode_bad.append(str(enc))
                    continue
                rates[mode] = ffprobe_audio_sample_rate(enc, ffprobe)
            encode_rates[sid] = rates
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    duration_ok = bool(rows) and all(
        abs(r["base"]["duration_s_at_32k"] - 124.0 / 24.0) < 1e-3
        and abs(r["accel"]["duration_s_at_32k"] - 124.0 / 24.0) < 1e-3
        for r in rows
    )
    rates_ok = (
        ffprobe is not None
        and not encode_bad
        and all(len(r) == 2 and all(v == args.sample_rate for v in r.values()) for r in encode_rates.values())
    )
    complete = bool(rows) and len(rows) == len(ids) and not missing_ids

    summary = {
        "n_expected": len(ids),
        "n_samples": len(rows),
        "missing_ids": missing_ids,
        "complete": complete,
        "expected_duration_s": 124.0 / 24.0,
        "sample_rate_expected": args.sample_rate,
        "sample_rate_source": (
            "ffprobe(audio track of encoded mp4)" if ffprobe is not None else "NOT VERIFIED (--skip-encode-check)"
        ),
        "sample_rate_verified": rates_ok,
        "encoded_files_missing": sorted(set(encode_bad)),
        "all_finite": bool(rows) and complete and all(r["base"]["finite"] and r["accel"]["finite"] for r in rows),
        "all_duration_ok": bool(rows) and complete and duration_ok,
        "all_sample_rate_32000": bool(rows) and complete and rates_ok,
        "min_waveform_corr": min((r["paired"]["waveform_corr"] for r in rows), default=None),
        "mean_snr_db": (float(np.mean([r["paired"]["snr_db"] for r in rows])) if rows else None),
        "mean_logmag_spectrum_cosine": (
            float(np.mean([r["paired"]["logmag_spectrum_cosine"] for r in rows])) if rows else None
        ),
        "per_sample_rates": {str(k): v for k, v in sorted(encode_rates.items())},
        "per_sample": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "SUMMARY",
        json.dumps({k: summary[k] for k in summary if k != "per_sample" and k != "per_sample_rates"}, indent=2),
    )
    if not (summary["all_finite"] and summary["all_duration_ok"] and summary["all_sample_rate_32000"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
