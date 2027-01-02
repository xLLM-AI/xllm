#!/usr/bin/env python3
"""CLI for the formal Diffusion Acceleration evaluation harness.

Subcommands:
  plan   write a 50-sample run plan (dataset -> native/accel sample dirs)
  run    execute an external generation command per planned sample
  score  validate outputs and compute paired PSNR/SSIM/LPIPS + speedup
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_accel import formal_eval  # noqa: E402


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_plan(args) -> int:
    plan = formal_eval.build_plan(
        args.dataset,
        args.root,
        configs=args.configs,
        require_full=not args.allow_partial,
    )
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for run in plan["runs"]:
        out = Path(run["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        sample = next(s for s in formal_eval.load_dataset(args.dataset, require_full=not args.allow_partial)["samples"] if s["id"] == run["id"])
        request = {
            "schema": "diffusion_accel_formal_request_v1",
            "config": run["config"],
            "flags": run["flags"],
            "sample": sample,
            "spec": plan["spec"],
            "dataset": plan["dataset"],
            "dataset_sha256": plan["dataset_sha256"],
            "out_dir": run["out_dir"],
        }
        _write_json(Path(run["request_json"]), request)
    plan_path = root / "plan.json"
    _write_json(plan_path, plan)
    print(f"wrote {plan_path} runs={len(plan['runs'])}")
    return 0


def cmd_run(args) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    spec = plan["spec"]
    runs = plan["runs"]
    if args.configs:
        runs = [r for r in runs if r["config"] in args.configs]
    if args.ids:
        wanted = {int(x) for x in args.ids}
        runs = [r for r in runs if int(r["id"]) in wanted]
    status_rows = []
    for run in runs:
        out_dir = Path(run["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        request_path = Path(run["request_json"])
        if not request_path.exists():
            # Rebuild request from plan if plan was copied without requests.
            request_path.write_text(
                json.dumps({"config": run["config"], "flags": run["flags"], "out_dir": run["out_dir"]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if args.dry_run:
            print(f"DRY {run['config']} sample_{run['id']:04d}: {request_path}")
            continue
        if not args.force:
            existing = formal_eval.validate_sample_output(out_dir, expected_frames=spec["frames"])
            if existing["valid_frames"] and existing["valid_audio"] and not existing["errors"]:
                status_rows.append({"config": run["config"], "id": run["id"], "status": "skipped_existing"})
                print(f"SKIP existing {run['config']} sample_{run['id']:04d}")
                continue
        values = {
            "dataset_json": plan["dataset"],
            "request_json": str(request_path),
            "out_dir": str(out_dir),
            "sample_id": run["id"],
            "id": run["id"],
            "seed": run["seed"],
            "prompt": run["prompt"],
            "config": run["config"],
            "accel_enabled": "true" if run["flags"].get("enabled") else "false",
            "width": spec["width"],
            "height": spec["height"],
            "frames": spec["frames"],
            "fps": spec["fps"],
            "steps": spec["steps"],
        }
        try:
            command = formal_eval.render_command(args.command, values)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR command template: {exc}", file=sys.stderr)
            return 2
        env = os.environ.copy()
        env.update(
            {
                "DATASET_JSON": plan["dataset"],
                "REQUEST_JSON": str(request_path),
                "OUT_DIR": str(out_dir),
                "SAMPLE_ID": str(run["id"]),
                "SEED": str(run["seed"]),
                "PROMPT": run["prompt"],
                "CONFIG": run["config"],
                "ACCEL_ENABLED": "1" if run["flags"].get("enabled") else "0",
                "WIDTH": str(spec["width"]),
                "HEIGHT": str(spec["height"]),
                "FRAMES": str(spec["frames"]),
                "FPS": str(spec["fps"]),
                "STEPS": str(spec["steps"]),
            }
        )
        if args.print_command:
            print(f"CMD {run['config']} sample_{run['id']:04d}: {command}")
        t0 = time.perf_counter()
        log_path = out_dir / "stdout.log"
        err_path = out_dir / "stderr.log"
        with log_path.open("w", encoding="utf-8") as lf, err_path.open("w", encoding="utf-8") as ef:
            if args.print_command:
                child = subprocess.Popen(["bash", "-lc", command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                out_txt, err_txt = child.communicate()
                lf.write(out_txt)
                ef.write(err_txt)
                code = child.returncode
            else:
                proc = subprocess.run(["bash", "-lc", command], stdout=lf, stderr=ef, text=True, env=env)
                code = proc.returncode
        elapsed = time.perf_counter() - t0
        check = formal_eval.validate_sample_output(out_dir, expected_frames=spec["frames"])
        row = {
            "config": run["config"],
            "id": run["id"],
            "status": "ok" if code == 0 and check["valid_frames"] and check["valid_audio"] and not check["errors"] else "failed",
            "exit_code": code,
            "elapsed_s": round(elapsed, 3),
            "validation": check,
        }
        status_rows.append(row)
        _write_json(out_dir / "harness_status.json", row)
        print(f"{row['status'].upper()} {run['config']} sample_{run['id']:04d} rc={code} {elapsed:.1f}s")
        if args.fail_fast and row["status"] != "ok":
            break
    if status_rows:
        _write_json(Path(args.plan).with_name("run_status.json"), {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": status_rows})
    return 0


def cmd_score(args) -> int:
    report = formal_eval.score_pair(
        args.native_root,
        args.accel_root,
        dataset_path=args.dataset,
        config=args.config,
        device=args.device,
        compute_lpips=not args.skip_lpips,
        require_full=not args.allow_partial,
        allow_incomplete=args.allow_incomplete,
        expected_frames=args.frames,
    )
    paths = formal_eval.write_report(report, args.out)
    agg = report["aggregate"]
    print(json.dumps({
        "formal_acceptance": report["formal_acceptance"],
        "n_total": agg["n_total"],
        "n_metric_scored": agg["n_metric_scored"],
        "n_lpips_scored": agg["n_lpips_scored"],
        "psnr_mean": agg["psnr_mean"],
        "ssim_mean": agg["ssim_mean"],
        "lpips_mean": agg["lpips_mean"],
        "speedup": agg["speedup"],
        "report": paths,
    }, ensure_ascii=False, indent=2))
    if args.require_pass and not report["formal_acceptance"]:
        return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Diffusion Acceleration formal evaluation entry")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("plan")
    pp.add_argument("--dataset", default=str(formal_eval.DEFAULT_DATASET))
    pp.add_argument("--root", required=True)
    pp.add_argument("--configs", nargs="+", default=["native", "accel"])
    pp.add_argument("--allow-partial", action="store_true")
    pp.set_defaults(func=cmd_plan)

    pr = sub.add_parser("run")
    pr.add_argument("--plan", required=True)
    pr.add_argument("--command", required=True, help="command template; placeholders are shell-quoted")
    pr.add_argument("--configs", nargs="+", default=None)
    pr.add_argument("--ids", nargs="+", default=None)
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument("--force", action="store_true")
    pr.add_argument("--print-command", action="store_true")
    pr.add_argument("--fail-fast", action="store_true")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("score")
    ps.add_argument("--native-root", required=True)
    ps.add_argument("--accel-root", required=True)
    ps.add_argument("--dataset", default=str(formal_eval.DEFAULT_DATASET))
    ps.add_argument("--config", default="accel")
    ps.add_argument("--device", default="cpu")
    ps.add_argument("--out", required=True)
    ps.add_argument("--frames", type=int, default=124)
    ps.add_argument("--skip-lpips", action="store_true")
    ps.add_argument("--allow-partial", action="store_true")
    ps.add_argument("--allow-incomplete", action="store_true")
    ps.add_argument("--require-pass", action="store_true")
    ps.set_defaults(func=cmd_score)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
