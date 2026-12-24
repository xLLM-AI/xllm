#!/usr/bin/env python3
"""Aggregate the JSONL step log emitted by the acceleration strategy.

Each line is one JSON step record written by `append_step_log_jsonl`:
  step, request_id, rank, branch, trigger_reason, parallel_fallback,
  gate_value, timings_ms {before_step, gate, sync, dit, after_step,
  scheduler, correction, verify}, ...

The script prints per-request / per-rank refresh & reuse counts, trigger
histogram, stage timing sums, reuse fraction and the nominal DiT speedup
(steps / refresh_count). It also checks that all ranks of a request recorded
the same branch sequence.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

TIMING_KEYS = (
    "before_step",
    "gate",
    "sync",
    "dit",
    "after_step",
    "scheduler",
    "correction",
    "verify",
)


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}")
    return records


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.get("request_id", ""), int(record.get("rank", 0)))].append(record)

    summary = {}
    request_rank_branches = defaultdict(dict)
    for (request_id, rank), entries in sorted(grouped.items()):
        entries.sort(key=lambda item: int(item.get("step", 0)))
        branches = [entry.get("branch", "") for entry in entries]
        triggers = Counter(entry.get("trigger_reason", "") for entry in entries)
        refresh_count = branches.count("refresh")
        reuse_count = branches.count("reuse")
        timing_sums = {key: 0.0 for key in TIMING_KEYS}
        for entry in entries:
            timings = entry.get("timings_ms", {})
            for key in TIMING_KEYS:
                timing_sums[key] += float(timings.get(key, 0.0))
        step_count = len(entries)
        key = f"{request_id}|rank{rank}"
        summary[key] = {
            "request_id": request_id,
            "rank": rank,
            "steps": step_count,
            "refresh_count": refresh_count,
            "reuse_count": reuse_count,
            "reuse_fraction": reuse_count / step_count if step_count else 0.0,
            "nominal_dit_speedup": step_count / refresh_count if refresh_count else None,
            "correction_steps": sum(
                1
                for entry in entries
                if entry.get("video_correction_applied")
                or entry.get("audio_correction_applied")
            ),
            "parallel_fallback_steps": sum(
                1 for entry in entries if entry.get("parallel_fallback")
            ),
            "sanitized_steps": sum(
                1
                for entry in entries
                if entry.get("video_state_sanitized")
                or entry.get("audio_state_sanitized")
                or not entry.get("video_velocity_valid", True)
                or not entry.get("audio_velocity_valid", True)
            ),
            "trigger_counts": dict(sorted(triggers.items())),
            "timings_ms_sum": timing_sums,
        }
        request_rank_branches[request_id][rank] = branches

    consistency = {}
    for request_id, by_rank in request_rank_branches.items():
        distinct = {tuple(branches) for branches in by_rank.values()}
        consistency[request_id] = {
            "ranks": sorted(by_rank),
            "branch_consistent_across_ranks": len(distinct) == 1,
        }
    return {"per_request_rank": summary, "rank_consistency": consistency}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="step log JSONL path")
    parser.add_argument("--output", help="optional output JSON path")
    args = parser.parse_args()

    records = load_records(args.log)
    result = summarize(records)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
