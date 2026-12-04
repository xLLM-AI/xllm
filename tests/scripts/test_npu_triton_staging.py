# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Verify native Triton artifacts retain their exported kernel names."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_support.npu_triton import _fingerprint, _stage_kernel_binaries


class NpuTritonStagingTest(unittest.TestCase):
    def test_stages_binaries_under_the_exported_kernel_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache" / "compiler-hash"
            cache.mkdir(parents=True)
            binary = cache / "generated-name.npubin"
            binary.write_bytes(b"compiled kernel")
            binary.with_suffix(".json").write_text(json.dumps({"kernel_name": "l2norm_fwd_kernel"}))

            count = _stage_kernel_binaries(root / "cache", root / "bundle")

            self.assertEqual(count, 1)
            self.assertEqual((root / "bundle/l2norm_fwd_kernel.npubin").read_bytes(), b"compiled kernel")
            self.assertEqual(
                json.loads((root / "bundle/l2norm_fwd_kernel.json").read_text()),
                {"kernel_name": "l2norm_fwd_kernel"},
            )

    def test_rejects_ambiguous_or_missing_kernel_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No Triton NPU binaries"):
                _stage_kernel_binaries(root / "empty", root / "bundle")
            for name in ("variant-one", "variant-two"):
                cache = root / name
                cache.mkdir()
                (cache / "kernel.npubin").write_bytes(name.encode())
                (cache / "kernel.json").write_text(json.dumps({"kernel_name": "same_export"}))
            with self.assertRaisesRegex(ValueError, "Multiple Triton binaries"):
                _stage_kernel_binaries(root, root / "bundle")
            self.assertFalse((root / "bundle").exists())

    def test_source_and_toolchain_changes_invalidate_the_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "kernel.py"
            source.write_text("kernel source")
            first = _fingerprint(root, {"triton": "one"})
            self.assertEqual(first, _fingerprint(root, {"triton": "one"}))
            self.assertNotEqual(first, _fingerprint(root, {"triton": "two"}))
            source.write_text("updated kernel source")
            self.assertNotEqual(first, _fingerprint(root, {"triton": "one"}))


if __name__ == "__main__":
    unittest.main()
