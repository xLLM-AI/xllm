# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Capture real service/engine contracts before migrating shared components."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.logger import logger


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command(args: list[str]) -> str:
    return subprocess.check_output(args, cwd=REPO_ROOT, text=True).strip()


def _percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {f"p{p}": ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)] for p in (50, 95, 99)}


def _has_content(event: dict[str, Any]) -> bool:
    if event.get("type") == "content_block_delta":
        return any(event.get("delta", {}).get(field) for field in ("text", "thinking", "partial_json"))
    return any(
        choice.get("delta", {}).get(field)
        for choice in event.get("choices", [])
        for field in ("content", "reasoning", "reasoning_content", "tool_calls")
    )


def _usage(body: Any) -> dict[str, Any]:
    result = {}
    events = body if isinstance(body, list) else [body]
    for event in events:
        if isinstance(event, dict):
            result.update(event.get("message", {}).get("usage", {}))
            result.update(event.get("usage") or {})
    return result


def _response_text(body: Any) -> str:
    parts = []
    for event in body if isinstance(body, list) else [body]:
        if not isinstance(event, dict):
            continue
        for choice in event.get("choices", []):
            parts.append(choice.get("text", ""))
            parts.append(choice.get("message", choice.get("delta", {})).get("content") or "")
        parts.extend(block.get("text", "") for block in event.get("content", []))
        parts.append(event.get("delta", {}).get("text", ""))
    return "".join(parts)


def _request(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    start = time.perf_counter()
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        status = response.code
        content_type = response.headers.get("Content-Type", "")
        chunks = []
        events = []
        first_content_ms = None
        if "text/event-stream" in content_type:
            data_lines = []
            for line in response:
                chunks.append(line)
                text = line.decode().rstrip("\r\n")
                if text.startswith("data:"):
                    data_lines.append(text[5:].lstrip())
                if text or not data_lines:
                    continue
                data = "\n".join(data_lines)
                data_lines.clear()
                event = data if data == "[DONE]" else json.loads(data)
                events.append(event)
                if first_content_ms is None and isinstance(event, dict) and _has_content(event):
                    first_content_ms = (time.perf_counter() - start) * 1000
            if data_lines:
                raise ValueError("SSE response ended inside an event")
            body = events
        else:
            chunks.append(response.read())
            raw = b"".join(chunks).decode()
            try:
                body = json.loads(raw) if "json" in content_type else raw
            except json.JSONDecodeError:
                # Preserve malformed responses in the report for diagnosis.
                body = raw
        usage = _usage(body)
        tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
        latency_ms = (time.perf_counter() - start) * 1000
        return {
            "status": status,
            "content_type": content_type,
            "body": body,
            "raw": b"".join(chunks).decode(),
            "usage": usage,
            "latency_ms": latency_ms,
            "ttft_ms": first_content_ms,
            "observed_tpot_ms": (latency_ms - first_content_ms) / (tokens - 1)
            if first_content_ms is not None and tokens > 1
            else None,
        }


def _check_response(case: dict[str, Any], result: dict[str, Any], target: str) -> list[str]:
    failures = []
    expected = case.get("expected_status_by_target", {}).get(target, case["expected_status"])
    if result["status"] != expected:
        failures.append(f"expected HTTP {expected}, got {result['status']}")
    if result["status"] >= 400:
        error_format = case.get("error_format_by_target", {}).get(target, "json")
        if error_format == "text" and not isinstance(result["body"], str):
            failures.append("expected legacy text error")
        elif error_format == "json" and (not isinstance(result["body"], dict) or "error" not in result["body"]):
            failures.append("missing JSON error envelope")
        return failures
    body = result["body"]
    if not isinstance(body, (dict, list)):
        return failures + ["expected a JSON object or SSE events"]
    if "expected_text" in case and case["expected_text"] not in _response_text(body):
        failures.append(f"missing expected generated text: {case['expected_text']}")
    if case.get("expected_reasoning") and not any(
        choice.get("message", {}).get("reasoning") or choice.get("message", {}).get("reasoning_content")
        for choice in body.get("choices", [])
    ):
        failures.append("missing reasoning output")
    if "expected_tool" in case:
        calls = [call for choice in body.get("choices", []) for call in choice.get("message", {}).get("tool_calls", [])]
        if not any(
            call.get("function", {}).get("name") == case["expected_tool"]["name"]
            and json.loads(call["function"]["arguments"]) == case["expected_tool"]["arguments"]
            for call in calls
        ):
            failures.append("missing expected tool call and arguments")
    if case["request"].get("stream"):
        if not isinstance(body, list):
            return failures + ["expected SSE events"]
        if case["path"] == "/v1/messages":
            if not any(isinstance(event, dict) and event.get("type") == "message_stop" for event in body):
                failures.append("missing Anthropic message_stop")
        elif "[DONE]" not in body:
            failures.append("missing OpenAI [DONE]")
        if result["ttft_ms"] is None:
            failures.append("stream contains no content delta")
        if case["request"].get("stream_options", {}).get("include_usage") and not result["usage"]:
            failures.append("stream contains no requested usage")
    elif case["path"] == "/v1/messages":
        if not body.get("content") or "usage" not in body:
            failures.append("missing Anthropic content or usage")
    elif not body.get("choices") or "usage" not in body:
        failures.append("missing OpenAI choices or usage")
    return failures


def _probe_contract(probe: dict[str, Any]) -> dict[str, Any]:
    return {
        "template_kind": probe["template_kind"],
        "cases": [
            {key: value for key, value in item.items() if key not in ("render_us", "encode_us")}
            for item in probe["cases"]
        ],
        "tokenizer_cases": probe["tokenizer_cases"],
    }


def _processes(pids: list[int]) -> list[dict[str, Any]]:
    rows = []
    for line in _command(["ps", "-e", "-o", "pid=,ppid=,rss=,args="]).splitlines():
        pid, parent, rss, command = line.split(maxsplit=3)
        rows.append({"pid": int(pid), "parent": int(parent), "rss_kib": int(rss), "command": command})
    selected = set(pids)
    while children := {row["pid"] for row in rows if row["parent"] in selected} - selected:
        selected.update(children)
    return [row for row in rows if row["pid"] in selected]


def _capture(args: argparse.Namespace) -> int:
    args.output.mkdir(parents=True, exist_ok=False)
    cases_path = args.cases.resolve()
    cases = json.loads(cases_path.read_text())
    probe_path = args.output / "probe.json"
    subprocess.run(
        [str(args.probe.resolve()), str(args.model_path.resolve()), str(cases_path), str(probe_path)], check=True
    )
    probe = json.loads(probe_path.read_text())
    for item in probe["cases"]:
        item["render_us_percentiles"] = _percentiles(item.pop("render_us"))
        item["encode_us_percentiles"] = _percentiles(item.pop("encode_us"))
    # Performance observations are kept separate from exact prompt/token contracts.
    contract = _probe_contract(json.loads(probe_path.read_text()))
    source_files = {
        name: _sha256(REPO_ROOT / name)
        for name in _command(["git", "ls-files", "--cached", "--others", "--exclude-standard"]).splitlines()
        if (REPO_ROOT / name).is_file()
    }
    source_manifest = args.output / "source_files.json"
    source_manifest.write_text(json.dumps(source_files, sort_keys=True, indent=2) + "\n")
    files = [
        p
        for p in args.model_path.iterdir()
        if p.is_file() and p.suffix in (".json", ".jinja", ".safetensors", ".model")
    ]
    logger.info("Hashing %d model/config files", len(files))
    manifest = {
        "source_revision": _command(["git", "rev-parse", "HEAD"]),
        "branch": _command(["git", "branch", "--show-current"]),
        "working_tree": _command(["git", "status", "--short", "--untracked-files=all"]),
        "submodules": _command(["git", "submodule", "status", "--recursive"]),
        "machine": platform.uname()._asdict(),
        "python": sys.version,
        "cases_sha256": _sha256(cases_path),
        "source_files_sha256": _sha256(source_manifest),
        "model_files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in sorted(files)},
        "binaries": {
            str(p): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in (args.probe, args.engine_binary, args.service_binary)
        },
    }
    if args.run_manifest:
        manifest["run"] = json.loads(args.run_manifest.read_text())
    manifest["processes_before"] = _processes(args.process_pid)
    results = []
    failures = []
    for target, base_url in (("engine", args.engine_url), ("service", args.service_url)):
        for case in cases["http_cases"]:
            payload = json.loads(json.dumps(case["request"]).replace('"__MODEL__"', json.dumps(args.model_id)))
            logger.info("Capturing %s/%s", target, case["name"])
            result = _request(base_url.rstrip("/") + case["path"], payload, args.timeout)
            problems = _check_response(case, result, target)
            failures.extend(f"{target}/{case['name']}: {problem}" for problem in problems)
            results.append({"target": target, "name": case["name"], "request": payload, "failures": problems, **result})
    benchmark = next(case for case in cases["http_cases"] if case["name"] == "chat_stream")
    payload = json.loads(json.dumps(benchmark["request"]).replace('"__MODEL__"', json.dumps(args.model_id)))
    url = args.service_url.rstrip("/") + benchmark["path"]
    for _ in range(args.warmup):
        result = _request(url, payload, args.timeout)
        failures.extend(f"warmup: {problem}" for problem in _check_response(benchmark, result, "service"))
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        measurements = list(pool.map(lambda _: _request(url, payload, args.timeout), range(args.samples)))
    elapsed = time.perf_counter() - started
    for result in measurements:
        failures.extend(f"benchmark: {problem}" for problem in _check_response(benchmark, result, "service"))
    if args.compare:
        previous = json.loads(args.compare.read_text())
        if previous["contract"] != contract:
            failures.append("prompt/token/decode contract differs from comparison baseline")
        if previous["manifest"]["model_files"] != manifest["model_files"]:
            failures.append("model/config files differ from comparison baseline")
        if previous["manifest"]["cases_sha256"] != manifest["cases_sha256"]:
            failures.append("fixture corpus differs from comparison baseline")
    report = {
        "schema_version": 1,
        "manifest": manifest,
        "contract": contract,
        "probe": probe,
        "http": results,
        "benchmark": {
            "samples": args.samples,
            "concurrency": args.concurrency,
            "warmup": args.warmup,
            "elapsed_s": elapsed,
            "requests_per_second": args.samples / elapsed,
            "latency_ms": _percentiles([item["latency_ms"] for item in measurements]),
            "ttft_ms": _percentiles([item["ttft_ms"] for item in measurements if item["ttft_ms"] is not None])
            if any(item["ttft_ms"] is not None for item in measurements)
            else {},
            "measurements": measurements,
        },
        "failures": failures,
        "passed": not failures,
        "processes_after": _processes(args.process_pid),
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    logger.info("Baseline %s; report: %s", "passed" if report["passed"] else "failed", report_path)
    for failure in failures:
        logger.error(failure)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen3-8B")
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--engine-binary", type=Path, required=True)
    parser.add_argument("--service-binary", type=Path, required=True)
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--service-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("migration_cases.json"))
    parser.add_argument("--run-manifest", type=Path)
    parser.add_argument("--process-pid", type=int, action="append", default=[])
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if args.samples <= 0 or args.concurrency <= 0 or args.warmup < 0 or args.timeout <= 0:
        parser.error("samples, concurrency and timeout must be positive; warmup must be nonnegative")
    return _capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
