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
"""Validate submission directory/ZIP against the official anti-rejection rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any
import zipfile

MAX_FILES = 200
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_NOTES_CHARS = 480
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".log",
    ".json",
    ".py",
    ".sh",
    ".h",
    ".hpp",
    ".c",
    ".cc",
    ".cpp",
    ".cmake",
    ".yaml",
    ".yml",
    ".toml",
}
SENSITIVE_RE = re.compile(
    r"(api[_-]?key|access[_-]?token|secret|password|webhook|BEGIN [A-Z ]*PRIVATE KEY"
    r"|devspace-|lizhihao|modelbest|sfsturbo"
    r"|\b(?:2614776|2681939|2684343|1098150|2680770)\b"
    r"|\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
    r"|\b192\.168\.\d{1,3}\.\d{1,3}\b"
    r"|\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b)",
    re.IGNORECASE,
)


def _is_lfs_pointer(data: bytes) -> bool:
    return data.startswith(LFS_HEADER)


def _scan_sensitive_text(label: str, raw: bytes) -> list[str]:
    if Path(label).name == "check_submission_package.py":
        return []
    if len(raw) > 2 * 1024 * 1024:
        return []
    text = raw.decode("utf-8", errors="ignore")
    # Allowlist upstream xLLM v0.12.0 CLI doc placeholder address only.
    if label.endswith("docs/src/content/docs/en/cli_reference.md") or label.endswith(
        "docs/src/content/docs/zh/cli_reference.md"
    ):
        text = text.replace("10.18.1.1:9999", "DOC_EXAMPLE_ADDR")
    hits = sorted({m.group(0) for m in SENSITIVE_RE.finditer(text)})
    if hits:
        return [f"sensitive_hit:{label}:{hits[:5]}"]
    return []


def check_directory(
    root: Path,
    require_inputs_golden: bool = False,
    check_sensitive: bool = False,
) -> dict[str, Any]:
    issues: list[str] = []
    file_count = 0
    total_bytes = 0
    empty_dirs: list[str] = []
    nested_zips: list[str] = []
    lfs_pointers: list[str] = []
    zero_byte_files: list[str] = []
    sensitive_hits: list[str] = []

    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_dir():
            if not any(p.iterdir()):
                empty_dirs.append(rel)
            continue
        if p.is_file():
            file_count += 1
            size = p.stat().st_size
            total_bytes += size
            if size == 0:
                zero_byte_files.append(rel)
            if p.suffix.lower() == ".zip":
                nested_zips.append(rel)
            if size < 512:
                head = p.read_bytes()
                if _is_lfs_pointer(head):
                    lfs_pointers.append(rel)
            if check_sensitive and (
                p.suffix.lower() in TEXT_SUFFIXES or p.name in {"CMakeLists.txt", "README"}
            ):
                sensitive_hits.extend(_scan_sensitive_text(rel, p.read_bytes()))

    if file_count > MAX_FILES:
        issues.append(f"file_count_exceeded:{file_count}>{MAX_FILES}")
    if total_bytes > MAX_TOTAL_BYTES:
        issues.append(f"size_exceeded:{total_bytes}>{MAX_TOTAL_BYTES}")
    if empty_dirs:
        issues.append(f"empty_dirs:{empty_dirs}")
    if nested_zips:
        issues.append(f"nested_zips:{nested_zips}")
    if lfs_pointers:
        issues.append(f"lfs_pointers:{lfs_pointers}")
    if sensitive_hits:
        issues.extend(sensitive_hits)

    if require_inputs_golden:
        for req_dir in ("inputs", "golden"):
            d = root / req_dir
            if not d.is_dir():
                issues.append(f"missing_dir:{req_dir}")
                continue
            files = [f for f in d.rglob("*") if f.is_file()]
            if not files:
                issues.append(f"empty_required_dir:{req_dir}")
            elif any(f.stat().st_size == 0 for f in files):
                issues.append(f"zero_byte_file_in:{req_dir}")
            if not (d / "SHA256SUMS.txt").is_file():
                issues.append(f"missing_sha256sums:{req_dir}")

    return {
        "ok": len(issues) == 0,
        "file_count": file_count,
        "total_bytes": total_bytes,
        "empty_dirs": empty_dirs,
        "nested_zips": nested_zips,
        "lfs_pointers": lfs_pointers,
        "zero_byte_files": zero_byte_files,
        "sensitive_hits": sensitive_hits,
        "issues": issues,
    }


def check_zip(
    zip_path: Path,
    require_inputs_golden: bool = False,
    check_sensitive: bool = False,
) -> dict[str, Any]:
    issues: list[str] = []
    file_count = 0
    total_bytes = 0
    nested_zips: list[str] = []
    lfs_pointers: list[str] = []
    zero_byte_files: list[str] = []
    sensitive_hits: list[str] = []
    has_inputs_file = False
    has_golden_file = False
    has_inputs_sha = False
    has_golden_sha = False

    dir_entries = 0
    bad_utf8_flags: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or name.endswith("/"):
                dir_entries += 1
                continue
            if any(ord(ch) > 127 for ch in name) and not (info.flag_bits & 0x800):
                bad_utf8_flags.append(name)
            file_count += 1
            total_bytes += info.file_size
            if info.file_size == 0:
                zero_byte_files.append(name)
            if name.lower().endswith(".zip"):
                nested_zips.append(name)
            if "/inputs/" in f"/{name}" and info.file_size > 0:
                has_inputs_file = True
                if name.endswith("inputs/SHA256SUMS.txt"):
                    has_inputs_sha = True
            if "/golden/" in f"/{name}" and info.file_size > 0:
                has_golden_file = True
                if name.endswith("golden/SHA256SUMS.txt"):
                    has_golden_sha = True
            if info.file_size < 512 and _is_lfs_pointer(zf.read(name)):
                lfs_pointers.append(name)
            if check_sensitive:
                p_name = Path(name)
                if p_name.suffix.lower() in TEXT_SUFFIXES or p_name.name == "CMakeLists.txt":
                    sensitive_hits.extend(_scan_sensitive_text(name, zf.read(name)))

    if dir_entries > 0:
        issues.append(f"zip_dir_entries:{dir_entries}")
    if bad_utf8_flags:
        issues.append(f"bad_utf8_flags:{bad_utf8_flags}")
    if file_count > MAX_FILES:
        issues.append(f"file_count_exceeded:{file_count}>{MAX_FILES}")
    if total_bytes > MAX_TOTAL_BYTES:
        issues.append(f"size_exceeded:{total_bytes}>{MAX_TOTAL_BYTES}")
    if nested_zips:
        issues.append(f"nested_zips:{nested_zips}")
    if lfs_pointers:
        issues.append(f"lfs_pointers:{lfs_pointers}")
    if zero_byte_files:
        issues.append(f"zero_byte_files:{zero_byte_files}")
    if sensitive_hits:
        issues.extend(sensitive_hits)
    if require_inputs_golden:
        if not has_inputs_file:
            issues.append("missing_nonempty_inputs")
        if not has_golden_file:
            issues.append("missing_nonempty_golden")
        if not has_inputs_sha:
            issues.append("missing_sha256sums:inputs")
        if not has_golden_sha:
            issues.append("missing_sha256sums:golden")

    return {
        "ok": len(issues) == 0,
        "file_count": file_count,
        "dir_entries": dir_entries,
        "bad_utf8_flags": bad_utf8_flags,
        "total_bytes": total_bytes,
        "nested_zips": nested_zips,
        "lfs_pointers": lfs_pointers,
        "zero_byte_files": zero_byte_files,
        "sensitive_hits": sensitive_hits,
        "issues": issues,
    }


def check_notes_file(notes_path: Path) -> dict[str, Any]:
    raw = notes_path.read_bytes()
    text = raw.decode("utf-8")
    char_len = len(text.strip())
    issues: list[str] = []
    if char_len > MAX_NOTES_CHARS:
        issues.append(f"notes_too_long:{char_len}>{MAX_NOTES_CHARS}")
    issues.extend(_scan_sensitive_text(str(notes_path), raw))
    return {"ok": len(issues) == 0, "chars": char_len, "issues": issues}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check submission package against red lines.")
    parser.add_argument("target", type=Path)
    parser.add_argument("--require-inputs-golden", action="store_true")
    parser.add_argument("--check-sensitive", action="store_true")
    parser.add_argument("--notes-file", type=Path, default=None)
    args = parser.parse_args()

    result = (
        check_zip(
            args.target,
            require_inputs_golden=args.require_inputs_golden,
            check_sensitive=args.check_sensitive,
        )
        if args.target.is_file() and args.target.suffix.lower() == ".zip"
        else check_directory(
            args.target,
            require_inputs_golden=args.require_inputs_golden,
            check_sensitive=args.check_sensitive,
        )
    )
    if args.notes_file is not None:
        notes_res = check_notes_file(args.notes_file)
        result["notes"] = notes_res
        if not notes_res["ok"]:
            result["issues"].extend(notes_res["issues"])
            result["ok"] = False
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
