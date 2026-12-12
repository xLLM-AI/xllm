# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile the Triton binaries consumed by the native NPU adapters."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from scripts.logger import logger

# Prebuilt caches can also contain kernels from older native adapters.
NPU_TRITON_KERNELS = {
    "l2norm_fwd_kernel2_loop",
    "fused_recurrent_gated_delta_rule_fwd_kernel",
    "fused_recurrent_gated_delta_rule_spec_fwd_kernel",
    "fused_sigmoid_gating_delta_rule_update_kernel",
    *(f"fused_qkvzba_split_reshape_cat_gqa_r{ratio}_kernel" for ratio in (1, 2, 3, 4)),
}


def _fingerprint(source_dir: Path, versions: dict[str, str]) -> str:
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for source in sorted(source_dir.rglob("*.py")):
        digest.update(str(source.relative_to(source_dir)).encode())
        digest.update(source.read_bytes())
    digest.update(json.dumps(versions, sort_keys=True).encode())
    return digest.hexdigest()


def _stage_kernel_binaries(cache_dir: Path, binary_dir: Path) -> int:
    kernels: dict[str, tuple[Path, Path]] = {}
    for binary in sorted(cache_dir.rglob("*.npubin")):
        metadata = binary.with_suffix(".json")
        kernel_name = json.loads(metadata.read_text())["kernel_name"]
        if kernel_name in kernels:
            raise ValueError(f"Multiple Triton binaries export {kernel_name}")
        kernels[kernel_name] = binary, metadata
    if kernels.keys() != NPU_TRITON_KERNELS:
        raise ValueError(
            f"Native NPU Triton kernel mismatch in {cache_dir}. "
            f"Missing {sorted(NPU_TRITON_KERNELS - kernels.keys())}, "
            f"unexpected {sorted(kernels.keys() - NPU_TRITON_KERNELS)}"
        )

    binary_dir.parent.mkdir(parents=True, exist_ok=True)
    # Build the complete replacement before discarding the previous bundle.
    with tempfile.TemporaryDirectory(prefix="npu-triton-bundle-", dir=binary_dir.parent) as directory:
        bundle_dir = Path(directory) / "binary"
        bundle_dir.mkdir()
        for kernel_name, (binary, metadata) in kernels.items():
            shutil.copy2(binary, bundle_dir / f"{kernel_name}.npubin")
            shutil.copy2(metadata, bundle_dir / f"{kernel_name}.json")
        if binary_dir.exists():
            shutil.rmtree(binary_dir)
        bundle_dir.replace(binary_dir)
    return len(kernels)


def main() -> None:
    import torch_npu  # noqa: F401 - register the Ascend backend
    from triton.runtime import driver

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--binary-dir", type=Path, required=True)
    args = parser.parse_args()
    target = driver.active.get_current_target()
    source_dir = args.source_dir.resolve()
    binary_dir = args.binary_dir.resolve()
    versions = {name: version(name) for name in ("torch", "torch-npu", "triton")}
    versions["python"] = platform.python_version()
    versions["target"] = str(target)
    fingerprint = _fingerprint(source_dir, versions)
    marker = binary_dir / ".cache_fingerprint"
    if marker.is_file() and marker.read_text().strip() == fingerprint and any(binary_dir.glob("*.npubin")):
        logger.info("Native NPU Triton binaries are up to date: %s", binary_dir)
        return

    binary_dir.parent.mkdir(parents=True, exist_ok=True)
    # An isolated cache prevents another compiler invocation's variants from
    # entering this bundle and leaves the user's shared Triton cache intact.
    with tempfile.TemporaryDirectory(prefix="npu-triton-", dir=binary_dir.parent) as cache_dir:
        environment = os.environ.copy()
        environment["TRITON_CACHE_DIR"] = cache_dir
        subprocess.run(
            [sys.executable, str(source_dir / "compile_kernels.py"), "--target", str(target.arch)],
            cwd=source_dir,
            env=environment,
            check=True,
        )
        count = _stage_kernel_binaries(Path(cache_dir), binary_dir)
    marker.write_text(f"{fingerprint}\n")
    logger.info("Staged %d native NPU Triton kernels into %s", count, binary_dir)


if __name__ == "__main__":
    main()
