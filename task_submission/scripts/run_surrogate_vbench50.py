#!/usr/bin/env python3
"""Run the 50-sample vbench50 surrogate experiment for Diffusion Acceleration.

This is a PROXY experiment: it runs the exact strategy code and the exact
MiniMax-H3 flow-scheduler math on a deterministic CPU surrogate DiT because
the real MiniMax-H3 weights and an Ascend 910C are not available on this
machine.  Every produced artifact labels it as surrogate evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_accel import metrics  # noqa: E402
from diffusion_accel.config import AccelerationConfig  # noqa: E402
from diffusion_accel.runner import (  # noqa: E402
    run_native_joint_denoise,
    run_strategy_joint_denoise,
)
from diffusion_accel.strategy import DiffusionAccelerationStrategy, _rss_bytes  # noqa: E402
from diffusion_accel.surrogate import (  # noqa: E402
    SurrogateConfig,
    SurrogateSample,
    _decoder_projection,
    audio_latent_psnr_db,
    decode_video_frames,
    surrogate_config_dict,
)

DEFAULT_SAMPLES = (
    "/Users/zyfz/Desktop/比赛/25_昇腾任务广场/任务书/diffusion_accel/"
    "Diffusion Acceleration 算法开发/vbench50_seed42.json"
)

CONFIGS = {
    "accel": dict(enabled=True, threshold=0.3, power=3.0, raic_gain=1.0),
    "accel_no_raic": dict(enabled=True, threshold=0.3, power=3.0, raic_gain=0.0),
    "accel_all_refresh": dict(enabled=True, threshold=1e-12, power=3.0, raic_gain=1.0),
}

_W: dict = {}


def _init_worker(threads: int) -> None:
    torch.set_num_threads(threads)
    cfg = SurrogateConfig(device="cpu")
    _W["cfg"] = cfg
    _W["grid"] = cfg.grid()
    _W["proj"] = _decoder_projection(cfg, torch.device("cpu"))
    _W["config_names"] = []
    try:
        _W["lpips"] = metrics.LpipsMetric.get("cpu")
        _W["lpips_error"] = None
    except Exception as exc:  # noqa: BLE001
        _W["lpips"] = None
        _W["lpips_error"] = repr(exc)[:300]


def process_sample(task):
    idx, entry, config_names = task
    cfg = _W["cfg"]
    grid = _W["grid"]
    proj = _W["proj"]
    lpips_metric = _W.get("lpips")
    sample_id = int(entry["id"])
    prompt = entry["prompt"]
    rec = {
        "index": idx,
        "id": sample_id,
        "seed": cfg.seed_base + sample_id,
        "prompt": prompt,
        "source_indices": entry.get("source_indices"),
        "dimensions": entry.get("dimensions"),
    }
    rows, timings, memory, steps = [], [], [], []
    try:
        sample = SurrogateSample(sample_id, prompt, cfg)
        sample.reset_schedulers()
        t0 = time.perf_counter()
        c0 = time.process_time()
        native_v, native_a, native_meta = run_native_joint_denoise(
            sample.video_init.clone(),
            sample.audio_init.clone(),
            0,
            0,
            sample.video_scheduler,
            sample.audio_scheduler,
            sample.video_timesteps,
            sample.audio_timesteps,
            sample.dit_fn,
        )
        native_wall = time.perf_counter() - t0
        native_cpu = time.process_time() - c0
        native_frames = decode_video_frames(native_v, cfg, proj)

        for cname in config_names:
            kwargs = CONFIGS[cname]
            sample.reset_schedulers()
            strategy = DiffusionAccelerationStrategy()
            strategy.initialize(
                f"surrogate-{sample_id}-{cname}",
                AccelerationConfig(**kwargs),
                sample.video_t_full,
                sample.audio_t_full,
                (0, 0),
                grid,
            )
            t0 = time.perf_counter()
            c0 = time.process_time()
            v, a, meta = run_strategy_joint_denoise(
                strategy,
                sample.video_init.clone(),
                sample.audio_init.clone(),
                sample.video_scheduler,
                sample.audio_scheduler,
                sample.video_timesteps,
                sample.audio_timesteps,
                sample.dit_fn,
            )
            wall = time.perf_counter() - t0
            cpu = time.process_time() - c0
            summary = strategy.summary()
            logs = list(strategy.logs)
            frames = decode_video_frames(v, cfg, proj)

            psnr_val = float(metrics.psnr_frames(frames, native_frames).mean().item())
            ssim_val = float(metrics.ssim_frames(frames, native_frames).mean().item())
            lpips_val = None
            if lpips_metric is not None:
                lpips_val = lpips_metric.frames(frames, native_frames)
            audio_psnr = audio_latent_psnr_db(native_a, a)
            bitwise_video = bool(torch.equal(v, native_v))
            bitwise_audio = bool(torch.equal(a, native_a))
            max_diff_v = float((v - native_v).abs().max().item())
            max_diff_a = float((a - native_a).abs().max().item())

            row = dict(rec)
            row.update(
                {
                    "config": cname,
                    "native_denoise_seconds": round(native_meta["denoise_seconds"], 6),
                    "native_wall_seconds": round(native_wall, 6),
                    "native_cpu_seconds": round(native_cpu, 6),
                    "accel_denoise_seconds": round(meta["denoise_seconds"], 6),
                    "accel_wall_seconds": round(wall, 6),
                    "accel_cpu_seconds": round(cpu, 6),
                    "speedup_denoise": round(
                        native_meta["denoise_seconds"] / max(meta["denoise_seconds"], 1e-9), 4
                    ),
                    "speedup_cpu": round(native_cpu / max(cpu, 1e-9), 4),
                    "dit_calls": int(meta["dit_calls"]),
                    "refresh_total": int(summary.get("refresh_total", 0)),
                    "reuse_total": int(summary.get("reuse_total", 0)),
                    "raic_total": int(summary.get("raic_total", 0)),
                    "psnr_db": round(psnr_val, 4),
                    "ssim": round(ssim_val, 6),
                    "lpips": None if lpips_val is None else round(lpips_val, 6),
                    "audio_latent_psnr_db": round(audio_psnr, 4),
                    "video_latent_psnr_db": round(audio_latent_psnr_db(native_v, v), 4),
                    "bitwise_equal_video": bitwise_video,
                    "bitwise_equal_audio": bitwise_audio,
                    "max_abs_diff_video": max_diff_v,
                    "max_abs_diff_audio": max_diff_a,
                    "cache_bytes": int(summary.get("cache_bytes", 0)),
                    "rss_bytes": int(_rss_bytes()),
                }
            )
            rows.append(row)
            timings.append(
                {
                    "id": sample_id,
                    "index": idx,
                    "config": cname,
                    "native_denoise_seconds": native_meta["denoise_seconds"],
                    "accel_denoise_seconds": meta["denoise_seconds"],
                    "native_wall_seconds": native_wall,
                    "accel_wall_seconds": wall,
                    "native_cpu_seconds": native_cpu,
                    "accel_cpu_seconds": cpu,
                    "native_dit_calls": native_meta["dit_calls"],
                    "accel_dit_calls": meta["dit_calls"],
                    "refresh_total": summary.get("refresh_total", 0),
                    "reuse_total": summary.get("reuse_total", 0),
                    "raic_total": summary.get("raic_total", 0),
                    "cache_bytes": summary.get("cache_bytes", 0),
                }
            )
            memory.append(
                {
                    "id": sample_id,
                    "config": cname,
                    "cache_bytes": int(summary.get("cache_bytes", 0)),
                    "n_anchors": len(strategy.state.anchors["video"]) if strategy.state else 0,
                    "rss_bytes": int(_rss_bytes()),
                    "device": "cpu",
                }
            )
            for log in logs:
                step = {"id": sample_id, "index": idx, "config": cname}
                step.update(log)
                steps.append(step)
            strategy.reset()
        return {
            "index": idx,
            "id": sample_id,
            "rows": rows,
            "timings": timings,
            "memory": memory,
            "steps": steps,
            "exception": None,
            "lpips_error": _W.get("lpips_error"),
            "lpips_available": lpips_metric is not None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "index": idx,
            "id": sample_id,
            "rows": rows,
            "timings": timings,
            "memory": memory,
            "steps": steps,
            "exception": {
                "index": idx,
                "id": sample_id,
                "error": repr(exc),
                "traceback": traceback.format_exc()[:4000],
            },
            "lpips_error": _W.get("lpips_error"),
            "lpips_available": lpips_metric is not None,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_samples(path: str, limit: int | None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = data["samples"]
    if limit is not None:
        samples = samples[:limit]
    return data, samples


def git_head(repo: Path) -> dict:
    import subprocess

    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return {"commit": sha, "branch": branch}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default=DEFAULT_SAMPLES)
    parser.add_argument("--out", default=str(ROOT / "results" / "surrogate_50"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--configs", default="accel,accel_no_raic,accel_all_refresh")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_data, samples = load_samples(args.samples, args.limit)
    cfg = SurrogateConfig(device="cpu")
    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]

    per_sample_rows = []
    timing_rows = []
    memory_rows = []
    step_records = []
    exceptions = []
    lpips_available = None
    lpips_error = None
    started = time.time()

    tasks = [(idx, entry, config_names) for idx, entry in enumerate(samples)]
    if args.workers <= 1 or len(tasks) <= 1:
        _init_worker(args.threads)
        results = []
        for task in tasks:
            res = process_sample(task)
            results.append(res)
            if res["rows"]:
                last = res["rows"][-1]
                print(
                    f"[{res['index'] + 1}/{len(samples)}] sample {res['id']} "
                    f"last_speedup={last['speedup_denoise']} psnr={last['psnr_db']}",
                    flush=True,
                )
            if res["exception"]:
                print(f"[{res['index'] + 1}/{len(samples)}] sample {res['id']} FAILED: {res['exception']['error']}", flush=True)
    else:
        results = []
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.threads,)
        ) as pool:
            future_map = {pool.submit(process_sample, t): t[0] for t in tasks}
            for fut in as_completed(future_map):
                res = fut.result()
                results.append(res)
                if res["rows"]:
                    last = res["rows"][-1]
                    print(
                        f"[{res['index'] + 1}/{len(samples)}] sample {res['id']} "
                        f"last_speedup={last['speedup_denoise']} psnr={last['psnr_db']}",
                        flush=True,
                    )
                if res["exception"]:
                    print(
                        f"[{res['index'] + 1}/{len(samples)}] sample {res['id']} FAILED: {res['exception']['error']}",
                        flush=True,
                    )
        results.sort(key=lambda r: r["index"])

    for res in results:
        per_sample_rows.extend(res["rows"])
        timing_rows.extend(res["timings"])
        memory_rows.extend(res["memory"])
        step_records.extend(res["steps"])
        if res["exception"]:
            exceptions.append(res["exception"])
        if res.get("lpips_available") is not None:
            lpips_available = bool(res["lpips_available"])
            lpips_error = res.get("lpips_error")

    # ------------------------------------------------------------------ write
    def write_jsonl(path: Path, rows):
        with open(path, "w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    write_jsonl(out_dir / "per_step_log.jsonl", step_records)
    write_jsonl(out_dir / "timings.jsonl", timing_rows)
    write_jsonl(out_dir / "memory.jsonl", memory_rows)
    write_jsonl(out_dir / "exceptions.jsonl", exceptions)

    csv_fields = [
        "index", "id", "seed", "config", "native_denoise_seconds", "accel_denoise_seconds",
        "speedup_denoise", "native_cpu_seconds", "accel_cpu_seconds", "speedup_cpu",
        "dit_calls", "refresh_total", "reuse_total", "raic_total",
        "psnr_db", "ssim", "lpips", "audio_latent_psnr_db", "video_latent_psnr_db", "bitwise_equal_video",
        "bitwise_equal_audio", "max_abs_diff_video", "max_abs_diff_audio", "cache_bytes",
        "rss_bytes",
    ]
    with open(out_dir / "per_sample_scores.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in per_sample_rows:
            writer.writerow(row)

    aggregate = {
        "schema": "diffusion_accel.surrogate_aggregate.v1",
        "evidence_type": "SURROGATE_PROXY_ON_CPU_NOT_ASCEND_910C",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_samples_requested": len(samples),
        "n_samples_ok": len(samples) - len(exceptions),
        "n_exceptions": len(exceptions),
        "lpips": {
            "available": lpips_available,
            "metric": "AlexNet v0.1 (lpips package) on decoded 64x64 surrogate frames in [0,1]",
            "error": lpips_error,
        },
        "configs": {},
    }
    for cname in config_names:
        rows = [r for r in per_sample_rows if r["config"] == cname]
        if not rows:
            continue
        n = len(rows)
        psnr = [r["psnr_db"] for r in rows]
        ssim = [r["ssim"] for r in rows]
        lp = [r["lpips"] for r in rows if r["lpips"] is not None]
        apsnr = [r["audio_latent_psnr_db"] for r in rows]
        speedups = [r["speedup_denoise"] for r in rows]
        cpu_speedups = [r["speedup_cpu"] for r in rows]
        nat_sum = sum(r["native_denoise_seconds"] for r in rows)
        acc_sum = sum(r["accel_denoise_seconds"] for r in rows)
        nat_cpu_sum = sum(r["native_cpu_seconds"] for r in rows)
        acc_cpu_sum = sum(r["accel_cpu_seconds"] for r in rows)
        dit_calls = [r["dit_calls"] for r in rows]
        agg = {
            "n": n,
            "dit_calls_total": int(sum(dit_calls)),
            "dit_calls_mean": float(sum(dit_calls) / n),
            "refresh_total": int(sum(r["refresh_total"] for r in rows)),
            "reuse_total": int(sum(r["reuse_total"] for r in rows)),
            "raic_total": int(sum(r["raic_total"] for r in rows)),
            "native_denoise_seconds_sum": round(nat_sum, 6),
            "accel_denoise_seconds_sum": round(acc_sum, 6),
            "speedup_sum_ratio": round(nat_sum / max(acc_sum, 1e-9), 4),
            "speedup_mean_per_sample": round(sum(speedups) / n, 4),
            "speedup_min_per_sample": min(speedups),
            "speedup_max_per_sample": max(speedups),
            "native_cpu_seconds_sum": round(nat_cpu_sum, 6),
            "accel_cpu_seconds_sum": round(acc_cpu_sum, 6),
            "speedup_cpu_sum_ratio": round(nat_cpu_sum / max(acc_cpu_sum, 1e-9), 4),
            "speedup_cpu_mean_per_sample": round(sum(cpu_speedups) / n, 4),
            "speedup_cpu_min_per_sample": min(cpu_speedups),
            "speedup_cpu_max_per_sample": max(cpu_speedups),
            "speedup_cpu_bootstrap_ci": metrics.paired_bootstrap_ci(cpu_speedups, n_boot=5000, seed=0),
            "mean_psnr_db": round(sum(psnr) / n, 4),
            "min_psnr_db": min(psnr),
            "psnr_bootstrap_ci": metrics.paired_bootstrap_ci(psnr, n_boot=5000, seed=0),
            "mean_ssim": round(sum(ssim) / n, 6),
            "min_ssim": min(ssim),
            "ssim_bootstrap_ci": metrics.paired_bootstrap_ci(ssim, n_boot=5000, seed=0),
            "mean_lpips": None if not lp else round(sum(lp) / len(lp), 6),
            "max_lpips": None if not lp else max(lp),
            "mean_audio_latent_psnr_db": round(sum(apsnr) / n, 4),
            "min_audio_latent_psnr_db": min(apsnr),
            "mean_video_latent_psnr_db": round(sum(r["video_latent_psnr_db"] for r in rows) / n, 4),
            "min_video_latent_psnr_db": min(r["video_latent_psnr_db"] for r in rows),
            "bitwise_equal_video_count": int(sum(1 for r in rows if r["bitwise_equal_video"])),
            "bitwise_equal_audio_count": int(sum(1 for r in rows if r["bitwise_equal_audio"])),
            "max_abs_diff_video": max(r["max_abs_diff_video"] for r in rows),
            "max_abs_diff_audio": max(r["max_abs_diff_audio"] for r in rows),
            "surrogate_metrics_above_task_thresholds_not_formal_acceptance": {
                "speedup_wall_gt_2.1": bool((nat_sum / max(acc_sum, 1e-9)) > 2.1),
                "speedup_cpu_gt_2.1": bool((nat_cpu_sum / max(acc_cpu_sum, 1e-9)) > 2.1),
                "speedup_gt_2.1": bool((nat_cpu_sum / max(acc_cpu_sum, 1e-9)) > 2.1),
                "psnr_gt_25.4": bool((sum(psnr) / n) > 25.4),
                "ssim_gt_0.84": bool((sum(ssim) / n) > 0.84),
                "lpips_lt_0.12": None if not lp else bool((sum(lp) / len(lp)) < 0.12),
            },
            "cache_bytes_mean": int(round(sum(r["cache_bytes"] for r in rows) / n)),
        }
        aggregate["configs"][cname] = agg

    aggregate["formal_acceptance_status"] = "NOT_EVALUATED_SURROGATE_PROXY_ON_CPU"

    (out_dir / "aggregate.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )

    xllm_repo = ROOT / "xllm"
    manifest = {
        "schema": "diffusion_accel.surrogate_manifest.v1",
        "task": "昇腾任务广场 Diffusion Acceleration 算法开发 (MiniMax-H3, xLLM v0.12.0)",
        "evidence_type": "SURROGATE_PROXY_ON_CPU_NOT_ASCEND_910C",
        "disclaimer": (
            "本机无昇腾 910C / CANN / MiniMax-H3 权重。所有指标均来自 CPU 上的确定性代理 DiT "
            "与代理解码器，只能证明策略逻辑、正确性不变量与相对趋势，不能替代 910C 正式验收。"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - started, 3),
        "samples_file": args.samples,
        "samples_sha256": sha256_file(Path(args.samples)),
        "samples_source_name": task_data.get("source_name"),
        "script": str(Path(__file__)),
        "script_sha256": sha256_file(Path(__file__)),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_threads_per_worker": args.threads,
        "workers": args.workers if len(tasks) > 1 else 1,
        "device": "cpu",
        "configs": CONFIGS,
        "config_names_run": config_names,
        "surrogate": surrogate_config_dict(cfg),
        "xllm_repo": git_head(xllm_repo),
        "outputs": {
            "per_sample_scores.csv": "per-sample metrics for every config",
            "per_step_log.jsonl": "per-step strategy logs for every sample/config",
            "timings.jsonl": "per-sample denoise timing and DiT call counts",
            "memory.jsonl": "cache bytes and RSS per sample/config",
            "exceptions.jsonl": "any failed sample",
            "aggregate.json": "aggregate metrics, CIs and threshold verdicts",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"elapsed_seconds": round(time.time() - started, 2), "exceptions": len(exceptions)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
