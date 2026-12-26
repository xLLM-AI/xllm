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
"""Launch 8-die MiniMax-H3 VBench-50 evaluation and aggregate timing/memory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


_SUMMARY_RE = re.compile(r"H3_DENOISE_SUMMARY\s+(.*)$")
_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def _parse_kv_line(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, raw in _KV_RE.findall(text):
        if raw in ("true", "false"):
            out[key] = raw == "true"
            continue
        try:
            out[key] = int(raw)
        except ValueError:
            try:
                out[key] = float(raw)
            except ValueError:
                out[key] = raw
    return out


def _parse_rank_summaries(log_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not log_path.is_file():
        return records
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _SUMMARY_RE.search(line)
        if match:
            records.append(_parse_kv_line(match.group(1)))
    return records


def _format_id_tag(sample_id: int) -> str:
    return f"id_{sample_id:04d}"


def _build_meta_and_report(
    output_dir: Path,
    world_size: int,
    audio_sampling_rate: int,
    mode_config: dict[str, Any],
) -> dict[str, Any]:
    rank_jsonl_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    rank_summaries: dict[int, list[dict[str, Any]]] = {}
    rank_timed_rows: dict[int, list[dict[str, Any]]] = {}

    for rank in range(world_size):
        jsonl_path = output_dir / f"rank_{rank}.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Missing rank JSONL: {jsonl_path}")
        timed_rows: list[dict[str, Any]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("is_warmup"):
                continue
            timed_rows.append(row)
            key = (str(row["mode"]), int(row["id"]))
            rank_jsonl_rows.setdefault(key, []).append(row)
        rank_timed_rows[rank] = timed_rows

        summaries = _parse_rank_summaries(output_dir / f"rank_{rank}.log")
        if len(summaries) != len(timed_rows):
            raise RuntimeError(
                f"Rank {rank}: H3_DENOISE_SUMMARY count ({len(summaries)}) != "
                f"timed JSONL count ({len(timed_rows)})"
            )
        rank_summaries[rank] = summaries

    # Verify identical (mode, id) ordering across all ranks and stitch summaries.
    ref_rows = rank_timed_rows[0]
    mode_totals: dict[str, dict[str, Any]] = {}
    max_cache_after_reset = 0
    per_mode_peak_alloc: dict[str, int] = {}
    per_mode_peak_reserved: dict[str, int] = {}
    per_mode_peak_acl_used: dict[str, int] = {}
    per_mode_peak_cache: dict[str, int] = {}

    for idx, ref_row in enumerate(ref_rows):
        mode = str(ref_row["mode"])
        sample_id = int(ref_row["id"])
        seed = int(ref_row["seed"])
        embed_sha = str(ref_row["prompt_embed_sha256"])

        rank_denoise_ms: list[float] = []
        rank_wall_ms: list[float] = []
        rank_full_steps: list[int] = []
        rank_reuse_steps: list[int] = []
        rank_corr_counts: list[int] = []
        rank_peer_fallbacks: list[int] = []
        rank_gate_ms: list[float] = []
        rank_sync_ms: list[float] = []
        rank_forward_ms: list[float] = []
        rank_estimate_ms: list[float] = []
        rank_scheduler_ms: list[float] = []
        rank_correction_ms: list[float] = []

        for rank in range(world_size):
            rrow = rank_timed_rows[rank][idx]
            rs = rank_summaries[rank][idx]
            if str(rrow["mode"]) != mode or int(rrow["id"]) != sample_id:
                raise RuntimeError(
                    f"Order mismatch at idx={idx} rank={rank}: {rrow} vs {ref_row}"
                )
            rank_denoise_ms.append(float(rs["denoise_ms"]))
            rank_wall_ms.append(float(rrow["forward_wall_ms"]))
            rank_full_steps.append(int(rs.get("full_dit_steps", 0)))
            rank_reuse_steps.append(int(rs.get("reuse_steps", 0)))
            rank_corr_counts.append(int(rs.get("correction_count", 0)))
            rank_peer_fallbacks.append(int(rs.get("peer_fallback_count", 0)))
            rank_gate_ms.append(float(rs.get("gate_ms", 0.0)))
            rank_sync_ms.append(float(rs.get("sync_ms", 0.0)))
            rank_forward_ms.append(float(rs.get("forward_ms", 0.0)))
            rank_estimate_ms.append(float(rs.get("estimate_ms", 0.0)))
            rank_scheduler_ms.append(float(rs.get("scheduler_ms", 0.0)))
            rank_correction_ms.append(float(rs.get("correction_ms", 0.0)))
            max_cache_after_reset = max(
                max_cache_after_reset, int(rs.get("active_cache_bytes_after_reset", 0))
            )
            per_mode_peak_alloc[mode] = max(
                per_mode_peak_alloc.get(mode, 0), int(rrow.get("allocated_peak_bytes", 0))
            )
            per_mode_peak_reserved[mode] = max(
                per_mode_peak_reserved.get(mode, 0), int(rrow.get("reserved_peak_bytes", 0))
            )
            per_mode_peak_acl_used[mode] = max(
                per_mode_peak_acl_used.get(mode, 0), int(rrow.get("acl_used_bytes", 0))
            )
            per_mode_peak_cache[mode] = max(
                per_mode_peak_cache.get(mode, 0), int(rs.get("peak_cache_bytes", 0))
            )

        if len(set(rank_full_steps)) != 1 or len(set(rank_reuse_steps)) != 1:
            raise RuntimeError(
                f"Rank decision divergence on mode={mode} id={sample_id}: "
                f"full={rank_full_steps} reuse={rank_reuse_steps}"
            )

        meta = {
            "id": sample_id,
            "index": int(ref_row["index"]),
            "seed": seed,
            "mode": mode,
            "prompt_embed_sha256": embed_sha,
            "audio_sampling_rate": audio_sampling_rate,
            "video_shape": ref_row.get("video_shape"),
            "audio_shape": ref_row.get("audio_shape"),
            "rank_denoise_ms": rank_denoise_ms,
            "denoise_ms": max(rank_denoise_ms),
            "rank_forward_wall_ms": rank_wall_ms,
            "full_dit_steps": rank_full_steps[0],
            "reuse_steps": rank_reuse_steps[0],
            "correction_count": max(rank_corr_counts),
            "peer_fallback_count": sum(rank_peer_fallbacks),
            "component_ms_max": {
                "gate_ms": max(rank_gate_ms),
                "sync_ms": max(rank_sync_ms),
                "forward_ms": max(rank_forward_ms),
                "estimate_ms": max(rank_estimate_ms),
                "scheduler_ms": max(rank_scheduler_ms),
                "correction_ms": max(rank_correction_ms),
            },
        }
        sample_dir = output_dir / mode / _format_id_tag(sample_id)
        if sample_dir.is_dir():
            (sample_dir / "meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        agg = mode_totals.setdefault(
            mode,
            {
                "sample_count": 0,
                "total_denoise_ms": 0.0,
                "total_wall_ms": 0.0,
                "total_full_dit_steps": 0,
                "total_reuse_steps": 0,
                "total_correction_count": 0,
                "total_peer_fallback_count": 0,
                "total_gate_ms": 0.0,
                "total_sync_ms": 0.0,
                "total_forward_ms": 0.0,
                "total_estimate_ms": 0.0,
                "total_scheduler_ms": 0.0,
                "total_correction_ms": 0.0,
            },
        )
        agg["sample_count"] += 1
        agg["total_denoise_ms"] += max(rank_denoise_ms)
        agg["total_wall_ms"] += max(rank_wall_ms)
        agg["total_full_dit_steps"] += rank_full_steps[0]
        agg["total_reuse_steps"] += rank_reuse_steps[0]
        agg["total_correction_count"] += max(rank_corr_counts)
        agg["total_peer_fallback_count"] += sum(rank_peer_fallbacks)
        agg["total_gate_ms"] += max(rank_gate_ms)
        agg["total_sync_ms"] += max(rank_sync_ms)
        agg["total_forward_ms"] += max(rank_forward_ms)
        agg["total_estimate_ms"] += max(rank_estimate_ms)
        agg["total_scheduler_ms"] += max(rank_scheduler_ms)
        agg["total_correction_ms"] += max(rank_correction_ms)

    for mode, agg in mode_totals.items():
        agg["max_allocated_bytes"] = per_mode_peak_alloc.get(mode, 0)
        agg["max_reserved_bytes"] = per_mode_peak_reserved.get(mode, 0)
        agg["max_acl_used_bytes"] = per_mode_peak_acl_used.get(mode, 0)
        agg["peak_cache_bytes"] = per_mode_peak_cache.get(mode, 0)

    speedup = None
    if "baseline" in mode_totals and "candidate" in mode_totals:
        c_ms = float(mode_totals["candidate"]["total_denoise_ms"])
        b_ms = float(mode_totals["baseline"]["total_denoise_ms"])
        speedup = b_ms / c_ms if c_ms > 0.0 else None

    report = {
        "config": mode_config,
        "world_size": world_size,
        "modes": mode_totals,
        "joint_denoise_speedup": speedup,
        "max_active_cache_bytes_after_reset": max_cache_after_reset,
    }
    (output_dir / "timing_memory_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch 8-die MiniMax-H3 evaluator.")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--sp-size", type=int, default=2)
    parser.add_argument("--cfg-size", type=int, default=1)
    parser.add_argument("--vae-size", type=int, default=1)
    parser.add_argument("--master-addr", type=str, default="127.0.0.1:29500")
    parser.add_argument("--mode", type=str, default="both_sequential")
    parser.add_argument("--warmup-count", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--only-ids", type=str, default="")
    parser.add_argument("--dump-raw", action="store_true", default=True)
    parser.add_argument("--no-dump-raw", action="store_false", dest="dump_raw")
    parser.add_argument("--num-inference-steps", type=int, default=49)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--video-fps", type=float, default=24.0)
    parser.add_argument("--audio-sampling-rate", type=int, default=32000)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--power", type=float, default=3.0)
    parser.add_argument("--raic-gain", type=float, default=1.0)
    parser.add_argument("--raic-gain-audio", type=float, default=-1.0)
    parser.add_argument("--max-consecutive-reuse", type=int, default=0)
    parser.add_argument("--force-last-step-refresh", type=str, default="true")
    parser.add_argument("--warmup-full-steps", type=int, default=1)
    parser.add_argument("--tail-full-steps", type=int, default=1)
    parser.add_argument("--sgve-beta-video", type=float, default=1.0)
    parser.add_argument("--sgve-beta-audio", type=float, default=1.0)
    parser.add_argument("--use-denoised-x0-extrap", type=str, default="false")
    parser.add_argument("--audio-gate-weight", type=float, default=0.0)
    parser.add_argument("--alpha-max", type=float, default=4.0)
    parser.add_argument("--min-secant-norm-sq", type=float, default=1e-12)
    parser.add_argument("--use-3d-fft", type=str, default="true")
    parser.add_argument("--log-steps", type=str, default="true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    procs: list[tuple[int, subprocess.Popen[bytes], Any]] = []
    t0 = time.perf_counter()

    for rank in range(args.world_size):
        log_file = (args.output_dir / f"rank_{rank}.log").open("wb")
        env = os.environ.copy()
        env.setdefault("HCCL_CONNECT_TIMEOUT", "1800")
        env.setdefault("HCCL_EXEC_TIMEOUT", "1800")
        cmd = [
            str(args.binary),
            f"--eval_global_rank={rank}",
            f"--eval_world_size={args.world_size}",
            f"--eval_tp_size={args.tp_size}",
            f"--eval_sp_size={args.sp_size}",
            f"--eval_cfg_size={args.cfg_size}",
            f"--eval_vae_size={args.vae_size}",
            f"--eval_device_index={rank}",
            f"--eval_master_addr={args.master_addr}",
            f"--eval_model_dir={args.model_dir}",
            f"--eval_prompt_manifest={args.prompt_manifest}",
            f"--eval_output_dir={args.output_dir}",
            f"--eval_width={args.width}",
            f"--eval_height={args.height}",
            f"--eval_num_frames={args.num_frames}",
            f"--eval_video_fps={args.video_fps}",
            f"--eval_audio_sampling_rate={args.audio_sampling_rate}",
            f"--eval_num_inference_steps={args.num_inference_steps}",
            f"--eval_mode={args.mode}",
            f"--eval_warmup_count={args.warmup_count}",
            f"--eval_max_samples={args.max_samples}",
            f"--eval_only_ids={args.only_ids}",
            f"--eval_dump_raw={'true' if args.dump_raw else 'false'}",
            f"--eval_accel_threshold={args.threshold}",
            f"--eval_accel_power={args.power}",
            f"--eval_accel_raic_gain={args.raic_gain}",
            f"--eval_accel_raic_gain_audio={args.raic_gain_audio}",
            f"--eval_accel_max_consecutive_reuse={args.max_consecutive_reuse}",
            f"--eval_accel_force_last_step_refresh={args.force_last_step_refresh}",
            f"--eval_accel_warmup_full_steps={args.warmup_full_steps}",
            f"--eval_accel_tail_full_steps={args.tail_full_steps}",
            f"--eval_accel_sgve_beta_video={args.sgve_beta_video}",
            f"--eval_accel_sgve_beta_audio={args.sgve_beta_audio}",
            f"--eval_accel_use_denoised_x0_extrap={args.use_denoised_x0_extrap}",
            f"--eval_accel_audio_gate_weight={args.audio_gate_weight}",
            f"--eval_accel_alpha_max={args.alpha_max}",
            f"--eval_accel_min_secant_norm_sq={args.min_secant_norm_sq}",
            f"--eval_accel_use_3d_fft={args.use_3d_fft}",
            f"--eval_accel_log_steps={args.log_steps}",
        ]
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        procs.append((rank, proc, log_file))

    exit_codes: dict[int, int] = {}
    while len(exit_codes) < len(procs):
        for rank, proc, log_file in procs:
            if rank in exit_codes:
                continue
            rc = proc.poll()
            if rc is not None:
                exit_codes[rank] = rc
                log_file.close()
                if rc != 0:
                    print(f"[launch] ERROR rank {rank} exited with code {rc}; terminating peers", flush=True)
                    for other_rank, other_proc, other_log in procs:
                        if other_rank not in exit_codes:
                            other_proc.terminate()
                    for other_rank, other_proc, other_log in procs:
                        if other_rank not in exit_codes:
                            try:
                                exit_codes[other_rank] = other_proc.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                other_proc.kill()
                                exit_codes[other_rank] = other_proc.wait()
                            other_log.close()
                    return rc
        time.sleep(1.0)

    print(
        f"[launch] All {args.world_size} ranks exited cleanly in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    report = _build_meta_and_report(
        output_dir=args.output_dir,
        world_size=args.world_size,
        audio_sampling_rate=args.audio_sampling_rate,
        mode_config={
            "tp_size": args.tp_size,
            "sp_size": args.sp_size,
            "cfg_size": args.cfg_size,
            "vae_size": args.vae_size,
            "mode": args.mode,
            "warmup_count": args.warmup_count,
            "threshold": args.threshold,
            "power": args.power,
            "raic_gain": args.raic_gain,
            "raic_gain_audio": args.raic_gain_audio,
            "max_consecutive_reuse": args.max_consecutive_reuse,
            "force_last_step_refresh": args.force_last_step_refresh,
            "warmup_full_steps": args.warmup_full_steps,
            "tail_full_steps": args.tail_full_steps,
            "sgve_beta_video": args.sgve_beta_video,
            "sgve_beta_audio": args.sgve_beta_audio,
            "use_denoised_x0_extrap": args.use_denoised_x0_extrap,
            "audio_gate_weight": args.audio_gate_weight,
            "alpha_max": args.alpha_max,
            "min_secant_norm_sq": args.min_secant_norm_sq,
            "use_3d_fft": args.use_3d_fft,
        },
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
