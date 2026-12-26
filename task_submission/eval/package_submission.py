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
"""Build a self-contained, red-line-compliant outer ZIP for EcoDevHub#86."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from check_submission_package import check_directory, check_zip  # noqa: E402

INCLUDE_SOURCE_PATHS = [
    "xllm/core/framework/dit_cache/CMakeLists.txt",
    "xllm/core/framework/dit_cache/diffusion_accel_config.h",
    "xllm/core/framework/dit_cache/diffusion_accel_policy.h",
    "xllm/core/framework/dit_cache/diffusion_accel_policy.cpp",
    "xllm/core/common/global_flags.h",
    "xllm/core/framework/config/dit_config.h",
    "xllm/core/framework/config/dit_config.cpp",
    "xllm/models/dit/pipelines/pipeline_minimax_h3.h",
    "xllm/models/dit/schedulers/minimax_h3_scheduler.h",
    "tests/core/framework/CMakeLists.txt",
    "tests/core/framework/dit_cache/CMakeLists.txt",
    "tests/core/framework/dit_cache/diffusion_accel_policy_test.cpp",
    "tests/models/dit/CMakeLists.txt",
    "tests/models/dit/minimax_h3_vbench50_eval.cpp",
    "tests/models/dit/torch_npu_210_post7_compat.cpp",
    "docs/src/content/docs/en/cli_reference.md",
    "docs/src/content/docs/zh/cli_reference.md",
]

TAR_EXCLUDE_TOP_DIRS = {
    ".git",
    ".agents",
    ".claude",
    ".cursor",
    ".github",
    ".pytest_cache",
    "assets",
    "cibuild",
    "docker",
    "docs",
    "examples",
    "task_submission",
    "third_party",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(directory: Path) -> None:
    lines: list[str] = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(directory).as_posix()
        lines.append(f"{_sha256_file(p)}  {rel}")
    (directory / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_no_unlisted_changes(repo_root: Path) -> None:
    """Fail closed if git status (with core.quotepath=false) shows unlisted changes."""
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", "-C", str(repo_root), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        check=True,
    )
    allowed = set(INCLUDE_SOURCE_PATHS)
    missing: list[str] = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:]
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if rel.startswith("task_submission/"):
            continue
        if rel not in allowed:
            missing.append(rel)
    if missing:
        raise RuntimeError(f"Unlisted modified/untracked files outside task_submission/: {missing}")


def _write_full_src_tarball(repo_root: Path, out_tar_gz: Path) -> None:
    """Archive the complete buildable xLLM source tree (single .tar.gz, no nested .zip)."""
    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if not parts:
            return info
        top = parts[0]
        if top in TAR_EXCLUDE_TOP_DIRS:
            return None
        if "__pycache__" in parts or info.name.endswith((".pyc", ".zip")):
            return None
        return info

    with tarfile.open(out_tar_gz, "w:gz", compresslevel=6) as tf:
        for item in sorted(repo_root.iterdir()):
            if item.name in TAR_EXCLUDE_TOP_DIRS:
                continue
            tf.add(item, arcname=item.name, filter=_filter)


def _stage_source_files(
    repo_root: Path,
    stage_root: Path,
    include_full_src_tarball: bool = True,
) -> None:
    """Copy modified/added buildable C++ source, tests, docs, and task_submission."""
    _verify_no_unlisted_changes(repo_root)
    for rel in INCLUDE_SOURCE_PATHS:
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing source file: {src}")
        dst = stage_root / "src_patch" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    (stage_root / "src_patch" / "README.md").write_text(
        "# Build & Integration Notes\n\n"
        "- Base repo: `xLLM-AI/xllm` tag `v0.12.0` (`a5576fca9227af24f145190bf9e5adc8568b2814`).\n"
        "- Plaintext files under `src_patch/` are the complete modified/added source, CMake, tests, and CLI docs.\n"
        "- `../xllm_v0.12.0_h3_accel_src.tar.gz` (when present) bundles the full buildable top-level xLLM source tree "
        "(excluding `.git/`, `third_party/`, `docs/`, `examples/`, and `task_submission/`) as a single `.tar.gz`. "
        "Modified docs (`docs/src/content/docs/{en,zh}/cli_reference.md`) are included in plaintext right here under `src_patch/`.\n"
        "- To build in a full `xllm@v0.12.0` checkout with submodules, copy `src_patch/*` over the repo root "
        "and follow `../docs/design.md` Section 6 (set `FLA_NPU_DISABLE_PTH=1` if `fla_npu_opp_env.pth` is present).\n",
        encoding="utf-8",
    )

    if include_full_src_tarball:
        tar_path = stage_root / "xllm_v0.12.0_h3_accel_src.tar.gz"
        _write_full_src_tarball(repo_root, tar_path)

    ts_src = repo_root / "task_submission"
    for p in sorted(ts_src.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".zip"):
            continue
        rel = p.relative_to(ts_src)
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)


def _populate_inputs_and_golden(
    eval_dir: Path,
    prompt_dir: Path,
    stage_root: Path,
    sample_ids: list[int],
    frame_indices: list[int],
) -> None:
    """Copy real non-empty binary prompt embeds, sample frames, and waveforms."""
    inputs_dir = stage_root / "inputs"
    golden_dir = stage_root / "golden"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((prompt_dir / "manifest.json").read_text(encoding="utf-8"))
    subset_samples = []
    id_set = set(sample_ids)
    for s in manifest["samples"]:
        if int(s["id"]) in id_set:
            src_bin = prompt_dir / Path(s["file"]).name
            if not src_bin.is_file():
                src_bin = prompt_dir / s["file"]
            shutil.copy2(src_bin, inputs_dir / src_bin.name)
            subset_samples.append(s)
    if not subset_samples:
        raise ValueError(f"No matching prompt embeds found for IDs {sample_ids}")
    (inputs_dir / "manifest_subset.json").write_text(
        json.dumps(
            {
                "vbench_sha256": manifest.get("vbench_sha256"),
                "samples": subset_samples,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    for vid in sample_ids:
        tag = f"id_{vid:04d}"
        for mode in ("baseline", "candidate"):
            src_dir = eval_dir / mode / tag
            dst_dir = golden_dir / mode / tag
            dst_dir.mkdir(parents=True, exist_ok=True)
            frames = np.load(src_dir / "frames.npy")
            sel = frames[frame_indices].astype(np.uint8)
            np.save(dst_dir / "keyframes_rgb_u8.npy", sel)
            audio = np.load(src_dir / "audio.npy").astype(np.float32)
            np.save(dst_dir / "audio_32khz_f32.npy", audio)
            shutil.copy2(src_dir / "meta.json", dst_dir / "meta.json")

    _write_sha256sums(golden_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble compliant submission ZIP.")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument("--sample-ids", type=str, default="25,114,574")
    parser.add_argument("--frame-indices", type=str, default="0,62,123")
    parser.add_argument("--no-full-src-tarball", action="store_true")
    parser.add_argument("--notes-file", type=Path, default=None)
    args = parser.parse_args()

    if args.stage_dir.exists():
        shutil.rmtree(args.stage_dir)
    args.stage_dir.mkdir(parents=True, exist_ok=True)

    _stage_source_files(
        args.repo_root,
        args.stage_dir,
        include_full_src_tarball=not args.no_full_src_tarball,
    )
    (args.stage_dir / "inputs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.dataset_json, args.stage_dir / "inputs" / args.dataset_json.name)

    sample_ids = [int(x) for x in args.sample_ids.split(",") if x.strip()]
    frame_indices = [int(x) for x in args.frame_indices.split(",") if x.strip()]
    _populate_inputs_and_golden(
        eval_dir=args.eval_dir,
        prompt_dir=args.prompt_dir,
        stage_root=args.stage_dir,
        sample_ids=sample_ids,
        frame_indices=frame_indices,
    )
    _write_sha256sums(args.stage_dir / "inputs")

    dir_check = check_directory(
        args.stage_dir,
        require_inputs_golden=True,
        check_sensitive=True,
    )
    print("[stage_check]", json.dumps(dir_check, ensure_ascii=False))
    if not dir_check["ok"]:
        return 1

    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    if args.output_zip.exists():
        args.output_zip.unlink()
    with zipfile.ZipFile(args.output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(args.stage_dir.rglob("*")):
            if p.is_file():
                arc = p.relative_to(args.stage_dir).as_posix()
                zi = zipfile.ZipInfo(arc, date_time=(2026, 12, 26, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                # Explicitly set UTF-8 filename flag (0x800) and zero directory entries.
                if any(ord(ch) > 127 for ch in arc):
                    zi.flag_bits |= 0x800
                zi.external_attr = 0o644 << 16
                zf.writestr(zi, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    zip_check = check_zip(
        args.output_zip,
        require_inputs_golden=True,
        check_sensitive=True,
    )
    if args.notes_file is not None:
        from check_submission_package import check_notes_file

        notes_res = check_notes_file(args.notes_file)
        zip_check["notes"] = notes_res
        if not notes_res["ok"]:
            zip_check["issues"].extend(notes_res["issues"])
            zip_check["ok"] = False
    print("[zip_check]", json.dumps(zip_check, ensure_ascii=False))
    print(f"[output_zip] {args.output_zip} ({args.output_zip.stat().st_size / (1024**2):.2f} MiB)")
    return 0 if zip_check["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
