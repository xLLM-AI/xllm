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
"""Generate real evidence PNG charts for accuracy, performance, memory, and ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _plot_ablation_pareto(ablation_path: Path, out_path: Path) -> None:
    data = json.loads(ablation_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    thr = data["acceptance_thresholds"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    fig.suptitle(
        "Ascend 910C (8-die) Ablations — MiniMax-H3 FL2VA Diffusion Acceleration",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Speedup vs PSNR across sample subsets.
    ax = axes[0]
    styles = {
        "114,25": ("#1f77b4", "o", "IDs 114,25"),
        "574,163": ("#d62728", "s", "Hard IDs 574,163"),
        "777,163,574": ("#9467bd", "^", "IDs 777,163,574"),
        "114,25,777,574,163": ("#2ca02c", "D", "5-Sample Set"),
    }
    seen: set[str] = set()
    for r in runs:
        ss = r["sample_set"]
        color, marker, label = styles.get(ss, ("#7f7f7f", "d", ss))
        is_champ = r["name"] == "v5_w12_t195_t1_b0_5s"
        ax.scatter(
            r["speedup"],
            r["psnr_db"],
            c="#ff006e" if is_champ else color,
            marker="*" if is_champ else marker,
            s=180 if is_champ else 58,
            alpha=0.95 if is_champ else 0.88,
            label=("Selected Champ (5-S)" if is_champ else (label if ss not in seen else None)),
            edgecolors="black" if is_champ else "white",
            linewidths=0.9 if is_champ else 0.6,
            zorder=5 if is_champ else 3,
        )
        if not is_champ:
            seen.add(ss)
        annotate_offsets = {
            "smoke_v1": (-24, 9),
            "cal_t11_g04": (6, 6),
            "cal_t10_g1": (-56, -12),
            "v5_w12_t195_t1_b0_5s": (8, 8),
            "v4_w6_t135_t1_ag05_bv0_ba1_5s": (6, -10),
            "cal_t11_p15": (6, -4),
        }
        if r["name"] in annotate_offsets:
            short = "v5_w12_t195 (Champ)" if is_champ else r["name"].replace("_fftcache", "").replace("_ag05_bv0_ba1_5s", "")
            ax.annotate(
                short,
                (r["speedup"], r["psnr_db"]),
                fontsize=6.8,
                fontweight="bold" if is_champ else "normal",
                xytext=annotate_offsets[r["name"]],
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
            )
    ax.axvline(thr["speedup_gt"], color="#2ca02c", linestyle="--", linewidth=1.2, label="Speedup > 2.1x")
    ax.axhline(thr["psnr_gt_db"], color="#ff7f0e", linestyle="--", linewidth=1.2, label="PSNR > 25.4 dB")
    ax.set_xlabel("Joint Denoising Speedup (x)")
    ax.set_ylabel("Mean PSNR (dB)")
    ax.set_title("Speedup vs PSNR")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: raic_gain sweep at thr=0.11, power=3.0 on IDs 114,25.
    ax = axes[1]
    raic_runs = sorted(
        [
            r
            for r in runs
            if r["sample_set"] == "114,25"
            and abs(r["threshold"] - 0.11) < 1e-6
            and abs(r["power"] - 3.0) < 1e-6
            and r["warmup_steps"] == 1
        ],
        key=lambda x: x["raic_gain"],
    )
    gains = [r["raic_gain"] for r in raic_runs]
    psnrs = [r["psnr_db"] for r in raic_runs]
    min_aud = [min(r["audio_snr_db"]) for r in raic_runs]
    ax.plot(gains, psnrs, "-o", color="#1f77b4", label="Video Mean PSNR (dB)")
    ax.set_xlabel("raic_gain")
    ax.set_ylabel("Video Mean PSNR (dB)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.axhline(thr["psnr_gt_db"], color="#ff7f0e", linestyle="--", linewidth=1.0)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(gains, min_aud, "--s", color="#2ca02c", label="Min Audio SNR (dB)")
    ax2.set_ylabel("Min Audio SNR (dB)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_title("RAIC Gain Trade-off (thr=0.11, power=3.0)")

    # Panel 3: Hard IDs 574,163 progression (warmup + sgve_beta).
    ax = axes[2]
    hard_order = [
        ("ab_b00_t11", "w=1\nβ=0.0"),
        ("ab_b05_t11", "w=1\nβ=0.5"),
        ("ab_b10_w10_t17", "w=10\nβ=1.0"),
        ("ab_b00_w10_t17", "w=10\nβ=0.0"),
        ("ab_b00_w12_t22_g04", "w=12\nβ=0.0"),
        ("ab_b00_w14_t28_g04", "w=14\nβ=0.0"),
    ]
    rmap = {r["name"]: r for r in runs}
    labels = []
    h_psnr = []
    h_spd = []
    for key, lbl in hard_order:
        if key in rmap:
            labels.append(lbl)
            h_psnr.append(rmap[key]["psnr_db"])
            h_spd.append(rmap[key]["speedup"])
    x = np.arange(len(labels))
    bars = ax.bar(x, h_psnr, color="#4c78a8", alpha=0.9, label="Mean PSNR (dB)")
    for b, spd in zip(bars, h_spd):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.3,
            f"{spd:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(h_psnr) + 4.5)
    ax.set_ylabel("Mean PSNR (dB)")
    ax.set_title("Hard IDs (574,163): Early Warmup & Damping")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_accuracy_distributions(report: dict, out_path: Path) -> None:
    per = report["per_sample"]
    summ = report["summary"]
    psnrs = [r["psnr"] for r in per]
    ssims = [r["ssim"] for r in per]
    lpipss = [r["lpips"] for r in per]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=160)
    fig.suptitle(
        f"VBench-{len(per)} Paired Video Accuracy (960x544, 124 frames, 49 steps)",
        fontsize=13,
        fontweight="bold",
    )
    specs = [
        (axes[0], psnrs, summ["psnr_db"], 25.4, "PSNR (dB)", "> 25.4 dB", "#1f77b4"),
        (axes[1], ssims, summ["ssim"], 0.84, "SSIM (11x11, σ=1.5)", "> 0.84", "#2ca02c"),
        (axes[2], lpipss, summ["lpips"], 0.12, "LPIPS (AlexNet v0.1)", "< 0.12", "#d62728"),
    ]
    for ax, vals, mean_v, thresh, xlabel, tlabel, color in specs:
        ax.hist(vals, bins=15, color=color, alpha=0.75, edgecolor="white")
        ax.axvline(mean_v, color="black", linestyle="-", linewidth=1.8, label=f"Mean = {mean_v:.4f}")
        ax.axvline(thresh, color="#ff7f0e", linestyle="--", linewidth=1.6, label=f"Target {tlabel}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Sample Count")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_performance_breakdown(report: dict, timing: dict, out_path: Path) -> None:
    per = report["per_sample"]
    base_ms = [r["baseline_denoise_ms"] / 1000.0 for r in per]
    cand_ms = [r["candidate_denoise_ms"] / 1000.0 for r in per]
    spds = [b / c for b, c in zip(base_ms, cand_ms)]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=160)
    fig.suptitle(
        f"Joint Denoising Performance Breakdown (Overall Speedup = {report['summary']['joint_denoise_speedup']:.4f}x)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Per-sample latency scatter/line.
    ax = axes[0]
    xs = np.arange(len(per))
    ax.plot(xs, base_ms, color="#7f7f7f", linewidth=1.5, label="Baseline (accel=off)")
    ax.plot(xs, cand_ms, color="#1f77b4", linewidth=1.5, label="Candidate (accel=on)")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Max-Rank Denoise Time (s)")
    ax.set_title("Per-Request Denoising Latency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Speedup histogram.
    ax = axes[1]
    ax.hist(spds, bins=15, color="#2ca02c", alpha=0.8, edgecolor="white")
    ax.axvline(report["summary"]["joint_denoise_speedup"], color="black", linewidth=1.8, label="Overall Ratio")
    ax.axvline(2.1, color="#ff7f0e", linestyle="--", linewidth=1.6, label="Target > 2.1x")
    ax.set_xlabel("Per-Sample Speedup (x)")
    ax.set_ylabel("Sample Count")
    ax.set_title("Speedup Distribution")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Candidate component breakdown.
    ax = axes[2]
    cm = timing["modes"]["candidate"]
    comps = [
        ("DiT Forward", cm.get("total_forward_ms", 0.0)),
        ("Spectral Gate", cm.get("total_gate_ms", 0.0)),
        ("Rank Sync", cm.get("total_sync_ms", 0.0)),
        ("SGVE/Cache", cm.get("total_estimate_ms", 0.0)),
        ("Scheduler", cm.get("total_scheduler_ms", 0.0)),
        ("RAIC Corr", cm.get("total_correction_ms", 0.0)),
    ]
    names = [k for k, _ in comps]
    vals = [v / 1000.0 for _, v in comps]
    bars = ax.barh(names[::-1], vals[::-1], color="#4c78a8")
    total_s = max(sum(vals), 1e-9)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + total_s * 0.01, b.get_y() + b.get_height() / 2.0, f"{v:.1f}s ({100*v/total_s:.2f}%)", va="center", fontsize=7.5)
    ax.set_xlabel("Total Time Across Requests (s)")
    ax.set_xlim(0, max(vals) * 1.32)
    ax.set_title("Candidate Stage Time Breakdown")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_memory_lifecycle(timing: dict, out_path: Path) -> None:
    modes = timing["modes"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)
    fig.suptitle(
        f"Peak HBM Memory & Policy Cache Lifecycle (active_after_reset = {timing['max_active_cache_bytes_after_reset']} B)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax = axes[0]
    labels = ["Max Allocated", "Max Reserved", "Max ACL Used"]
    b = modes["baseline"]
    c = modes["candidate"]
    b_vals = [b["max_allocated_bytes"] / (1024**3), b["max_reserved_bytes"] / (1024**3), b["max_acl_used_bytes"] / (1024**3)]
    c_vals = [c["max_allocated_bytes"] / (1024**3), c["max_reserved_bytes"] / (1024**3), c["max_acl_used_bytes"] / (1024**3)]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, b_vals, w, label="Baseline", color="#7f7f7f")
    ax.bar(x + w / 2, c_vals, w, label="Candidate", color="#1f77b4")
    for i, (bv, cv) in enumerate(zip(b_vals, c_vals)):
        ax.text(i - w / 2, bv + 0.5, f"{bv:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, cv + 0.5, f"{cv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GiB / die")
    ax.set_title("Peak Device Memory (Max Across 8 Dies)")
    ax.set_ylim(0, max(max(b_vals), max(c_vals)) + 5.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    ax = axes[1]
    c_labels = ["Baseline Peak", "Candidate Peak", "Post-Reset Active"]
    c_mb = [
        b.get("peak_cache_bytes", 0) / (1024**2),
        c.get("peak_cache_bytes", 0) / (1024**2),
        timing.get("max_active_cache_bytes_after_reset", 0) / (1024**2),
    ]
    bars = ax.bar(c_labels, c_mb, color=["#7f7f7f", "#2ca02c", "#d62728"])
    for bar, v in zip(bars, c_mb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.2f} MiB", ha="center", fontsize=8.5)
    ax.set_ylabel("MiB / die")
    ax.set_title("Policy Cache Footprint & Release")
    ax.set_ylim(0, max(max(c_mb), 10.0) + 8.0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_visual_audio_comparison(
    eval_dir: Path, sample_id: int, out_path: Path, frame_idx: int = 62
) -> None:
    tag = f"id_{sample_id:04d}"
    bf = np.load(eval_dir / "baseline" / tag / "frames.npy")
    cf = np.load(eval_dir / "candidate" / tag / "frames.npy")
    ba = np.load(eval_dir / "baseline" / tag / "audio.npy")
    ca = np.load(eval_dir / "candidate" / tag / "audio.npy")
    diff = np.mean(np.abs(cf[frame_idx].astype(np.float32) - bf[frame_idx].astype(np.float32)), axis=-1)

    fig = plt.figure(figsize=(14.0, 7.0), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0])
    fig.suptitle(f"Paired Raw Visual & Audio Comparison ({tag}, frame {frame_idx})", fontsize=13, fontweight="bold")

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(bf[frame_idx])
    ax0.set_title("Baseline (accel=off)")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(cf[frame_idx])
    ax1.set_title("Candidate (accel=on)")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 2])
    im = ax2.imshow(diff, cmap="inferno", vmin=0, vmax=max(25.0, float(np.percentile(diff, 99))))
    ax2.set_title("Abs Pixel Error (MAE)")
    ax2.axis("off")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(gs[1, :])
    t = np.arange(ba.shape[1]) / 32000.0
    step = max(1, ba.shape[1] // 4000)
    ax3.plot(t[::step], ba[0, ::step], alpha=0.75, linewidth=0.8, label="Baseline Ch0")
    ax3.plot(t[::step], ca[0, ::step], alpha=0.75, linewidth=0.8, linestyle="--", label="Candidate Ch0")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Amplitude")
    ax3.set_title("Stereo Audio Channel 0 Waveform Overlay (32 kHz)")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate submission PNG figures.")
    parser.add_argument("--ablation-json", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--timing-json", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--sample-id", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.ablation_json is not None:
        _plot_ablation_pareto(args.ablation_json, args.out_dir / "fig4_ablation_pareto.png")
    if args.report_json is not None:
        report = json.loads(args.report_json.read_text(encoding="utf-8"))
        _plot_accuracy_distributions(report, args.out_dir / "fig1_accuracy_distributions.png")
        if args.timing_json is not None:
            timing = json.loads(args.timing_json.read_text(encoding="utf-8"))
            _plot_performance_breakdown(report, timing, args.out_dir / "fig2_performance_breakdown.png")
            _plot_memory_lifecycle(timing, args.out_dir / "fig3_memory_lifecycle.png")
    if args.eval_dir is not None and args.sample_id is not None:
        _plot_visual_audio_comparison(
            args.eval_dir,
            args.sample_id,
            args.out_dir / f"fig5_visual_audio_id_{args.sample_id:04d}.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
