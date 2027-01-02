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
"""Generate the delivered per-sample / summary CSVs from the final JSONs.

All narrative numbers in the submission are derived from these JSON artifacts;
this script re-generates every CSV so tables can never drift from the data:
  metrics_per_sample.csv / metrics_summary.csv  <- metrics_full.json
  audio_summary.csv                             <- audio_report.json
  performance_per_sample.csv / memory_summary.csv <- performance_memory.json
                                                    + results_*.jsonl (client_s)
  per_sample_full.csv                           <- join of the above
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _f(val) -> str:
    return "" if val is None else f"{val}"


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _f(row.get(k)) for k in header})
    print(f"wrote {path} ({len(rows)} rows)")


def make_metrics(mf: dict, out_dir: Path) -> list[dict]:
    rows = []
    for rec in mf["per_sample"]:
        rows.append(
            {
                k: rec.get(k)
                for k in (
                    "id",
                    "frames",
                    "psnr_db",
                    "psnr_db_mse",
                    "ssim",
                    "lpips",
                    "psnr_min_frame",
                    "psnr_max_frame",
                    "ssim_min_frame",
                    "ssim_max_frame",
                )
            }
        )
    write_csv(
        out_dir / "metrics_per_sample.csv",
        [
            "id",
            "frames",
            "psnr_db",
            "psnr_db_mse",
            "ssim",
            "lpips",
            "psnr_min_frame",
            "psnr_max_frame",
            "ssim_min_frame",
            "ssim_max_frame",
        ],
        rows,
    )
    agg = mf["aggregate"]
    summary_rows = [
        {
            "metric": k,
            "mean": v["mean"],
            "std": v["std"],
            "median": v["median"],
            "min": v["min"],
            "max": v["max"],
            "n": v["n"],
        }
        for k, v in agg.items()
        if v is not None
    ]
    write_csv(out_dir / "metrics_summary.csv", ["metric", "mean", "std", "median", "min", "max", "n"], summary_rows)
    return rows


def make_audio(ar: dict, out_dir: Path) -> list[dict]:
    rows = []
    for rec in ar["per_sample"]:
        base = rec["base"]
        accel = rec["accel"]
        # Old audio_report.json used "duration_s"; current audio_check.py
        # reports "duration_s_at_32k".
        rows.append(
            {
                "id": rec["id"],
                "base_duration_s": base.get("duration_s_at_32k", base.get("duration_s")),
                "accel_duration_s": accel.get("duration_s_at_32k", accel.get("duration_s")),
                "sample_rate": ar.get("sample_rate_expected", 32000),
                "sample_rate_verified": ar.get("sample_rate_verified"),
                "channels": rec["base"]["channels"],
                "finite": rec["base"]["finite"] and rec["accel"]["finite"],
                "base_peak": rec["base"]["peak"],
                "accel_peak": rec["accel"]["peak"],
                "base_rms": rec["base"]["rms"],
                "accel_rms": rec["accel"]["rms"],
                "base_clip_fraction": rec["base"]["clip_fraction"],
                "accel_clip_fraction": rec["accel"]["clip_fraction"],
                "snr_db": rec["paired"]["snr_db"],
                "waveform_corr": rec["paired"]["waveform_corr"],
                "logmag_spectrum_cosine": rec["paired"]["logmag_spectrum_cosine"],
                "logmag_l1": rec["paired"]["logmag_l1"],
            }
        )
    write_csv(
        out_dir / "audio_summary.csv",
        [
            "id",
            "base_duration_s",
            "accel_duration_s",
            "sample_rate",
            "sample_rate_verified",
            "channels",
            "finite",
            "base_peak",
            "accel_peak",
            "base_rms",
            "accel_rms",
            "base_clip_fraction",
            "accel_clip_fraction",
            "snr_db",
            "waveform_corr",
            "logmag_spectrum_cosine",
            "logmag_l1",
        ],
        rows,
    )
    return rows


def make_performance(
    pm: dict,
    client_s: dict[int, dict[str, float]],
    order: list[tuple[int, int]],
    out_dir: Path,
) -> list[dict]:
    accel = pm["accel"]
    da = accel["da_request"]
    rows = []
    for sid, seed in sorted(order, key=lambda x: x[1]):
        key = str(sid)
        # denoise/da_request maps are keyed by seed in performance_memory.json.
        seed_key = str(seed)
        req = da.get(seed_key, {})
        base_client = client_s.get(sid, {}).get("base")
        accel_client = client_s.get(sid, {}).get("accel")
        b_ms = pm["base"]["denoise_ms_max"].get(seed_key)
        a_ms = accel["denoise_ms_max"].get(seed_key)
        rows.append(
            {
                "id": sid,
                "seed": seed,
                "base_denoise_ms_max": b_ms,
                "accel_denoise_ms_max": a_ms,
                "sample_speedup": (b_ms / a_ms) if b_ms and a_ms else None,
                "accel_refresh": req.get("refresh"),
                "accel_reuse": req.get("reuse"),
                "accel_error": req.get("error"),
                "accel_total_step_ms": req.get("total_step_ms"),
                "accel_total_forward_ms": req.get("total_forward_ms"),
                "cache_bytes_peak": req.get("cache_bytes_peak"),
                "base_client_s": base_client,
                "accel_client_s": accel_client,
            }
        )
    write_csv(
        out_dir / "performance_per_sample.csv",
        [
            "id",
            "seed",
            "base_denoise_ms_max",
            "accel_denoise_ms_max",
            "sample_speedup",
            "accel_refresh",
            "accel_reuse",
            "accel_error",
            "accel_total_step_ms",
            "accel_total_forward_ms",
            "cache_bytes_peak",
            "base_client_s",
            "accel_client_s",
        ],
        rows,
    )

    mem_rows = []
    for mode in ("base", "accel"):
        for phase, ranks in pm[mode]["memory"].items():
            for rank, rec in sorted(ranks.items()):
                mem_rows.append(
                    {
                        "mode": mode,
                        "phase": phase,
                        "rank": rank,
                        "alloc_peak_max": rec["alloc_peak_max"],
                        "reserved_peak_max": rec["reserved_peak_max"],
                        "alloc_cur_max": rec["alloc_cur_max"],
                        "reserved_cur_max": rec["reserved_cur_max"],
                        "active_cur_max": rec["active_cur_max"],
                        "active_peak_max": rec["active_peak_max"],
                        "hbm_free_min": rec["hbm_free_min"],
                        "n": rec["n"],
                    }
                )
    write_csv(
        out_dir / "memory_summary.csv",
        [
            "mode",
            "phase",
            "rank",
            "alloc_peak_max",
            "reserved_peak_max",
            "alloc_cur_max",
            "reserved_cur_max",
            "active_cur_max",
            "active_peak_max",
            "hbm_free_min",
            "n",
        ],
        mem_rows,
    )
    return rows


def make_full(metrics: list[dict], audio: list[dict], perf: list[dict], out_dir: Path) -> None:
    m_by_id = {r["id"]: r for r in metrics}
    a_by_id = {r["id"]: r for r in audio}
    rows = []
    for p in sorted(perf, key=lambda x: x.get("seed") or 0):
        sid = p["id"]
        m = m_by_id.get(sid, {})
        a = a_by_id.get(sid, {})
        rows.append(
            {
                "id": sid,
                "seed": p.get("seed"),
                "psnr_db": m.get("psnr_db"),
                "psnr_db_mse": m.get("psnr_db_mse"),
                "ssim": m.get("ssim"),
                "lpips": m.get("lpips"),
                "base_denoise_ms_max": p.get("base_denoise_ms_max"),
                "accel_denoise_ms_max": p.get("accel_denoise_ms_max"),
                "sample_speedup": p.get("sample_speedup"),
                "accel_refresh": p.get("accel_refresh"),
                "accel_reuse": p.get("accel_reuse"),
                "accel_error": p.get("accel_error"),
                "cache_bytes_peak": p.get("cache_bytes_peak"),
                "audio_duration_s": a.get("base_duration_s"),
                "audio_sample_rate": a.get("sample_rate"),
                "audio_finite": a.get("finite"),
                "audio_snr_db": a.get("snr_db"),
                "audio_waveform_corr": a.get("waveform_corr"),
                "audio_logmag_spectrum_cosine": a.get("logmag_spectrum_cosine"),
                "base_client_s": p.get("base_client_s"),
                "accel_client_s": p.get("accel_client_s"),
            }
        )
    write_csv(
        out_dir / "per_sample_full.csv",
        [
            "id",
            "seed",
            "psnr_db",
            "psnr_db_mse",
            "ssim",
            "lpips",
            "base_denoise_ms_max",
            "accel_denoise_ms_max",
            "sample_speedup",
            "accel_refresh",
            "accel_reuse",
            "accel_error",
            "cache_bytes_peak",
            "audio_duration_s",
            "audio_sample_rate",
            "audio_finite",
            "audio_snr_db",
            "audio_waveform_corr",
            "audio_logmag_spectrum_cosine",
            "base_client_s",
            "accel_client_s",
        ],
        rows,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics_full.json")
    ap.add_argument("--audio", default="audio_report.json")
    ap.add_argument("--perf", default="performance_memory.json")
    ap.add_argument("--base-results", default="results_base.jsonl")
    ap.add_argument("--accel-results", default="results_accel.jsonl")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    mf = _load(args.metrics)
    ar = _load(args.audio)
    pm = _load(args.perf)

    client_s: dict[int, dict[str, float]] = {}
    for path, mode in ((args.base_results, "base"), (args.accel_results, "accel")):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("ok"):
                client_s.setdefault(int(rec["id"]), {})[mode] = rec.get("client_s")

    # request_order was added by the fixed analyze_logs.py; older
    # performance_memory.json files derive the order from results_base.jsonl.
    order = [(int(r["id"]), int(r["seed"])) for r in pm.get("request_order", [])]
    if not order:
        order = [
            (int(r["id"]), int(r["seed"]))
            for r in (json.loads(line) for line in Path(args.base_results).read_text().splitlines())
            if r.get("ok")
        ]

    metrics = make_metrics(mf, Path(args.out_dir))
    audio = make_audio(ar, Path(args.out_dir))
    perf = make_performance(pm, client_s, order, Path(args.out_dir))
    make_full(metrics, audio, perf, Path(args.out_dir))


if __name__ == "__main__":
    main()
