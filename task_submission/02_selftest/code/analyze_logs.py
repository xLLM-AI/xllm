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
"""Parse xLLM node logs for denoise timing, DA counts, stage timing and memory.

A request window starts at its ``[DA-MEM] phase=request_start`` line and ends
at the next one (or EOF). Every line inside a window -- ``[DA] step``,
``[DA] request=...``, ``MiniMax-H3 denoise_ms=...`` and the trailing
``[DA-MEM]`` blocks -- belongs to that request, so smoke/strict requests that
share a seed with formal ones are kept apart instead of being silently merged
by log order. Windows are then mapped to the formal request set from the
results JSONL by seed.

Rules enforced (the script exits non-zero otherwise):
  * every formal seed from the results JSONL must have exactly one window per
    log (duplicates require an explicit --dup-policy=last);
  * the accelerated path must log exactly ``steps`` [DA] step lines per formal
    request;
  * each formal request must have the full [DA-MEM] phase set;
  * the seed reported by the request summary and the denoise timing lines must
    agree.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEN_RE = re.compile(r"MiniMax-H3 denoise_ms=([0-9.]+) seed=(\d+) rank=(\d+) acceleration=(\d+)")
DA_REQ_RE = re.compile(
    r"\[DA\] request=minimax_h3_seed=(\d+) steps=(\d+) refresh=(\d+) "
    r"reuse=(\d+) error=(\d+) total_step_ms=([0-9.]+) "
    r"total_forward_ms=([0-9.]+) cache_bytes_peak=(\d+)"
)
MEM_RE = re.compile(
    r"\[DA-MEM\] phase=(\w+) rank=(\d+) hbm_free=(\d+) hbm_total=(\d+) "
    r"alloc_cur=(\d+) alloc_peak=(\d+) reserved_cur=(\d+) "
    r"reserved_peak=(\d+) active_cur=(\d+) active_peak=(\d+)"
)
STEP_RE = re.compile(
    r"\[DA\] step=(\d+) branch=(\w+) reason=(\w+) gate=([^ ]+) "
    r"spectral=([^ ]+) corr=(\w+) t_v=([^ ]+) t_a=([^ ]+) "
    r"gate_ms=([0-9.]+) fwd_ms=([0-9.]+) step_ms=([0-9.]+)"
)


class RequestWindow:
    """All log evidence belonging to a single request in one rank log."""

    def __init__(self) -> None:
        self.mem: dict[str, dict] = {}
        self.steps: list[dict] = []
        self.branches: list[str] = []
        self.req_summary: Optional[dict] = None
        self.denoise: dict[int, float] = {}  # rank -> ms

    def seed(self) -> Optional[int]:
        if self.req_summary is not None:
            return self.req_summary["seed"]
        if self.denoise:
            seeds = set(self.denoise.keys())
            if len(seeds) == 1:
                return seeds.pop()
        return None


def _finalize_window(window: Optional[RequestWindow], rank: int, out: list[RequestWindow]) -> None:
    if window is None:
        return
    seed = window.seed()
    if seed is None:
        raise RuntimeError(
            f"rank {rank}: request window has no [DA] request summary and no "
            "denoise_ms line; run with instrumentation enabled for base runs "
            "(DIT_DEBUG=true) and check for truncated logs"
        )
    out.append(window)


def parse_rank_log(path: Path, rank: int) -> list[RequestWindow]:
    windows: list[RequestWindow] = []
    cur: Optional[RequestWindow] = None
    for line in path.open(errors="replace"):
        m = MEM_RE.search(line)
        if m:
            (phase, mem_rank, hfree, htot, acur, apeak, rcur, rpeak, actcur, actpeak) = m.groups()
            d = {
                "phase": phase,
                "rank": int(mem_rank),
                "hbm_free": int(hfree),
                "hbm_total": int(htot),
                "alloc_cur": int(acur),
                "alloc_peak": int(apeak),
                "reserved_cur": int(rcur),
                "reserved_peak": int(rpeak),
                "active_cur": int(actcur),
                "active_peak": int(actpeak),
            }
            if phase == "request_start":
                _finalize_window(cur, rank, windows)
                cur = RequestWindow()
            if cur is None:
                raise RuntimeError(
                    f"rank {rank}: [DA-MEM] line before any request_start; "
                    "logs are truncated or from an unsupported format"
                )
            if phase in cur.mem:
                raise RuntimeError(f"rank {rank}: duplicate [DA-MEM] phase {phase} in one request window")
            cur.mem[phase] = d
            continue
        m = DA_REQ_RE.search(line)
        if m:
            seed, steps, refresh, reuse, err, ts, tf, cache = m.groups()
            if cur is None:
                raise RuntimeError(f"rank {rank}: [DA] request line outside a window")
            if cur.req_summary is not None:
                raise RuntimeError(f"rank {rank}: two [DA] request lines in one window")
            cur.req_summary = {
                "seed": int(seed),
                "steps": int(steps),
                "refresh": int(refresh),
                "reuse": int(reuse),
                "error": int(err),
                "total_step_ms": float(ts),
                "total_forward_ms": float(tf),
                "cache_bytes_peak": int(cache),
            }
            continue
        m = DEN_RE.search(line)
        if m:
            ms, seed, den_rank, acc = m.groups()
            if cur is None:
                raise RuntimeError(f"rank {rank}: denoise_ms line outside a window")
            if int(den_rank) != rank:
                raise RuntimeError(f"rank {rank}: denoise_ms line claims rank {den_rank}")
            if int(seed) in cur.denoise:
                raise RuntimeError(f"rank {rank}: duplicate denoise_ms for seed {seed} in one request window")
            cur.denoise[int(seed)] = float(ms)
            continue
        m = STEP_RE.search(line)
        if m:
            (step, branch, reason, gate, spectral, corr, tv, ta, gms, fms, sms) = m.groups()
            if cur is None:
                raise RuntimeError(f"rank {rank}: [DA] step line outside a window")
            cur.branches.append("F" if branch == "refresh" else "U")
            cur.steps.append(
                {
                    "step": int(step),
                    "branch": branch,
                    "gate_ms": float(gms),
                    "forward_ms": float(fms),
                    "step_ms": float(sms),
                }
            )
    _finalize_window(cur, rank, windows)
    return windows


def parse_mode(log_dir: str, results_jsonl: str, dup_policy: str = "error") -> dict:
    log_dir = Path(log_dir)
    node_logs = sorted(log_dir.glob("server_node_*.log"))
    if not node_logs:
        raise RuntimeError(f"no server_node_*.log under {log_dir}")
    rank_windows: dict[int, list[RequestWindow]] = {}
    for path in node_logs:
        rank = int(path.stem.split("_")[-1])
        rank_windows[rank] = parse_rank_log(path, rank)

    order: list[tuple[int, int]] = []
    if Path(results_jsonl).exists():
        for line in Path(results_jsonl).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("ok"):
                    order.append((int(rec["id"]), int(rec["seed"])))
    if not order:
        raise RuntimeError(f"no successful requests in {results_jsonl}")
    formal_seeds = [seed for _, seed in order]

    def pick(seed: int, rank: int) -> RequestWindow:
        wins = [w for w in rank_windows[rank] if w.seed() == seed]
        if not wins:
            raise RuntimeError(f"rank {rank}: no request window for formal seed {seed}")
        if len(wins) > 1:
            if dup_policy == "error":
                raise RuntimeError(
                    f"rank {rank}: {len(wins)} request windows share seed "
                    f"{seed}; separate smoke/strict runs from formal runs "
                    "(own RUN_DIR), or pass --dup-policy=last explicitly"
                )
            wins = wins[-1:]
        return wins[0]

    # Denoise timing across ranks.
    den_per_rank: dict[int, dict[str, dict[str, float]]] = defaultdict(dict)
    den_max: dict[int, float] = {}
    for seed in formal_seeds:
        max_ms = 0.0
        for rank in rank_windows:
            win = pick(seed, rank)
            if seed not in win.denoise:
                raise RuntimeError(f"rank {rank}: formal seed {seed} window has no denoise_ms line")
            ms = win.denoise[seed]
            den_per_rank[seed][str(rank)] = ms
            max_ms = max(max_ms, ms)
        den_max[seed] = max_ms

    # Step statistics: only formal-request step lines, aggregated per step
    # index across the 50 formal requests (rank 0 log). Native windows carry
    # no [DA] lines; completeness of the accelerated set is checked in main().
    step_stats: dict[int, dict] = defaultdict(
        lambda: {"gate_ms": 0.0, "forward_ms": 0.0, "step_ms": 0.0, "refresh": 0, "reuse": 0, "steps": 0}
    )
    da_request: dict[int, dict] = {}
    for seed in formal_seeds:
        win0 = pick(seed, 0)
        if win0.req_summary is None:
            continue
        da_request[seed] = win0.req_summary
        expected_steps = win0.req_summary["steps"]
        if len(win0.steps) != expected_steps:
            raise RuntimeError(f"seed {seed}: expected {expected_steps} [DA] step lines, got {len(win0.steps)}")
        for s in win0.steps:
            st = step_stats[s["step"]]
            st["gate_ms"] += s["gate_ms"]
            st["forward_ms"] += s["forward_ms"]
            st["step_ms"] += s["step_ms"]
            st["steps"] += 1
            if s["branch"] == "refresh":
                st["refresh"] += 1
            else:
                st["reuse"] += 1

    # Memory blocks mapped by seed (not by ordinal position).
    mem_by_id: dict[str, dict[str, dict[str, dict]]] = {}
    for sid, seed in order:
        for rank in rank_windows:
            win = pick(seed, rank)
            missing = {"request_start", "denoise_end", "forward_end"} - set(win.mem)
            if missing:
                raise RuntimeError(
                    f"rank {rank}: seed {seed} memory window missing phases "
                    f"{sorted(missing)}; run with instrumentation enabled "
                    "(DIT_DEBUG=true)"
                )
            mem_by_id.setdefault(str(sid), {})[str(rank)] = win.mem

    # Cross-rank branch consistency (accelerated windows only).
    branch_sequences: dict[int, list[str]] = {}
    formal_seed_set = set(formal_seeds)
    for rank in rank_windows:
        branch_sequences[rank] = [w.branches for w in rank_windows[rank] if w.seed() in formal_seed_set]
    ref_branches = branch_sequences[0]
    branch_consistent = True
    branch_note: dict[int, dict] = {}
    for rank, seq in branch_sequences.items():
        if rank == 0:
            continue
        same = len(seq) == len(ref_branches) and all(a == b for a, b in zip(seq, ref_branches))
        if not same:
            branch_consistent = False
            branch_note[rank] = {
                "n": len(seq),
                "ref_n": len(ref_branches),
                "diff_requests": [i for i, (a, b) in enumerate(zip(seq, ref_branches)) if a != b][:10],
            }

    return {
        "denoise_ms_max": {str(k): v for k, v in den_max.items()},
        "denoise_ms_sum": float(sum(den_max.values())),
        "denoise_ms_per_rank": {str(k): dict(v) for k, v in den_per_rank.items()},
        "da_request": {str(k): v for k, v in da_request.items()},
        "step_stats": {str(k): v for k, v in step_stats.items()},
        "branch_consistent_across_ranks": branch_consistent,
        "branch_diff_ranks": {str(k): v for k, v in branch_note.items()},
        "branch_sequences_per_request": {str(k): v for k, v in branch_sequences.items()},
        "memory_by_sample": mem_by_id,
        "request_order": [{"id": sid, "seed": seed} for sid, seed in order],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-log-dir", required=True)
    ap.add_argument("--base-results", required=True)
    ap.add_argument("--accel-log-dir", required=True)
    ap.add_argument("--accel-results", required=True)
    ap.add_argument(
        "--dup-policy",
        choices=("error", "last"),
        default="error",
        help="how to treat multiple request windows sharing one seed; 'error' (default) keeps formal runs honest",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = parse_mode(args.base_log_dir, args.base_results, args.dup_policy)
    accel = parse_mode(args.accel_log_dir, args.accel_results, args.dup_policy)
    if len(accel["da_request"]) != len(accel["request_order"]):
        raise RuntimeError(
            f"accelerated logs cover {len(accel['da_request'])} of "
            f"{len(accel['request_order'])} formal requests with [DA] "
            "request summaries; verify DA was enabled and logs are complete"
        )
    ids_base = [int(r["id"]) for r in base["request_order"]]
    ids_accel = [int(r["id"]) for r in accel["request_order"]]
    base_seeds = {int(r["seed"]) for r in base["request_order"]}
    accel_seeds = {int(r["seed"]) for r in accel["request_order"]}
    common_seeds = sorted(base_seeds & accel_seeds)
    if len(common_seeds) != len(ids_base) or len(common_seeds) != len(ids_accel):
        raise RuntimeError(
            f"formal seed sets differ: base={len(base_seeds)} accel={len(accel_seeds)} common={len(common_seeds)}"
        )
    base_sum = sum(base["denoise_ms_max"][str(s)] for s in common_seeds)
    accel_sum = sum(accel["denoise_ms_max"][str(s)] for s in common_seeds)
    speedup = base_sum / accel_sum if accel_sum > 0 else 0.0

    def mem_agg(data: dict) -> dict:
        out: dict[str, dict[str, dict]] = {}
        for sid, ranks in data["memory_by_sample"].items():
            for rank, phases in ranks.items():
                for phase, d in phases.items():
                    rec = out.setdefault(phase, {}).setdefault(
                        rank,
                        {
                            "alloc_peak_max": 0,
                            "reserved_peak_max": 0,
                            "alloc_cur_max": 0,
                            "reserved_cur_max": 0,
                            "active_cur_max": 0,
                            "active_peak_max": 0,
                            "hbm_free_min": None,
                            "n": 0,
                        },
                    )
                    rec["alloc_peak_max"] = max(rec["alloc_peak_max"], d["alloc_peak"])
                    rec["reserved_peak_max"] = max(rec["reserved_peak_max"], d["reserved_peak"])
                    rec["alloc_cur_max"] = max(rec["alloc_cur_max"], d["alloc_cur"])
                    rec["reserved_cur_max"] = max(rec["reserved_cur_max"], d["reserved_cur"])
                    rec["active_cur_max"] = max(rec["active_cur_max"], d["active_cur"])
                    rec["active_peak_max"] = max(rec["active_peak_max"], d["active_peak"])
                    rec["hbm_free_min"] = (
                        d["hbm_free"] if rec["hbm_free_min"] is None else min(rec["hbm_free_min"], d["hbm_free"])
                    )
                    rec["n"] += 1
        return out

    def leak_summary(data: dict) -> dict:
        ranks: dict[str, dict[str, list]] = {}
        for sid, rmap in data["memory_by_sample"].items():
            for rank, phases in rmap.items():
                fe = phases.get("forward_end")
                rs = phases.get("request_start")
                if fe and rs:
                    rec = ranks.setdefault(
                        rank,
                        {"forward_end_active_cur": [], "request_start_alloc_cur": [], "forward_end_reserved_peak": []},
                    )
                    rec["forward_end_active_cur"].append(fe["active_cur"])
                    rec["request_start_alloc_cur"].append(rs["alloc_cur"])
                    rec["forward_end_reserved_peak"].append(fe["reserved_peak"])
        out = {}
        for rank, rec in sorted(ranks.items(), key=lambda x: int(x[0])):
            out[rank] = {}
            for k, vals in rec.items():
                if vals:
                    out[rank][k] = {
                        "first": vals[0],
                        "last": vals[-1],
                        "min": min(vals),
                        "max": max(vals),
                        "n": len(vals),
                    }
        return out

    out = {
        "n_base_requests": len(ids_base),
        "n_accel_requests": len(ids_accel),
        "common_seeds": len(common_seeds),
        "base_denoise_ms_sum": base_sum,
        "accel_denoise_ms_sum": accel_sum,
        "denoise_speedup": speedup,
        "speedup_gt_2_1": bool(speedup > 2.1),
        "base": {
            "denoise_ms_max": base["denoise_ms_max"],
            "denoise_ms_per_rank": base["denoise_ms_per_rank"],
            "memory": mem_agg(base),
            "memory_leak_check": leak_summary(base),
            "branch_consistent_across_ranks": base["branch_consistent_across_ranks"],
        },
        "accel": {
            "denoise_ms_max": accel["denoise_ms_max"],
            "denoise_ms_per_rank": accel["denoise_ms_per_rank"],
            "da_request": accel["da_request"],
            "step_stats": accel["step_stats"],
            "memory": mem_agg(accel),
            "memory_leak_check": leak_summary(accel),
            "branch_consistent_across_ranks": accel["branch_consistent_across_ranks"],
            "branch_diff_ranks": accel["branch_diff_ranks"],
            "branch_sequences_per_request": accel["branch_sequences_per_request"],
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "n_base": len(ids_base),
                "n_accel": len(ids_accel),
                "common": len(common_seeds),
                "base_denoise_ms_sum": base_sum,
                "accel_denoise_ms_sum": accel_sum,
                "denoise_speedup": speedup,
                "speedup_gt_2_1": bool(speedup > 2.1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
