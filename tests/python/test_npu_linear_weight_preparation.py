# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0.
"""Compare weight preparation to real format casts in a clean CANN process."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu

from xllm.python.kernels_npu.linear import prepare_row_parallel_weight


def _native_comparison(output: Path) -> None:
    # The real legacy API initializes TBE. Keep its reference process separate
    # from the test runner, whose conftest already initializes TileLang kernels.
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    torch.manual_seed(91002)
    rows = []
    original = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    try:
        for enabled in (False, True):
            torch.npu.config.allow_internal_format = enabled
            for dtype in (torch.bfloat16, torch.float16):
                for shape in ((32, 16), (17, 15), (4096, 4096), (4096, 12288), (4096, 14336)):
                    weight = torch.randn(shape, device="npu:0", dtype=dtype)
                    reference = torch_npu.npu_format_cast(weight.transpose(0, 1).contiguous(), 29)
                    actual, transposed = prepare_row_parallel_weight(weight)
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                    assert transposed and actual.is_contiguous()
                    assert actual.shape == reference.shape and actual.stride() == reference.stride()
                    assert torch_npu.get_npu_format(actual) == (29 if enabled else 2)
                    assert actual.data_ptr() != weight.data_ptr()
                    inputs = torch.randn((3, shape[1]), device="npu:0", dtype=dtype)
                    expected_product = torch.matmul(inputs, reference)
                    actual_product = torch.matmul(inputs, actual)
                    torch.testing.assert_close(actual_product, expected_product, atol=0, rtol=0)
                    rows.append(
                        {
                            "internal_format": enabled,
                            "dtype": str(dtype),
                            "weight_shape": shape,
                            "reference_format": torch_npu.get_npu_format(reference),
                            "actual_format": torch_npu.get_npu_format(actual),
                            "weight_max_abs": float((actual.float() - reference.float()).abs().max()),
                            "matmul_max_abs": float((actual_product.float() - expected_product.float()).abs().max()),
                        }
                    )
    finally:
        torch.npu.config.allow_internal_format = original == b"enable"
    output.write_text(json.dumps({"status": "passed", "native_reference_cases": rows}, indent=2))


def test_weight_preparation_against_native_api(tmp_path: Path) -> None:
    environment = dict(os.environ, FLA_NPU_DISABLE_PTH="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    report = tmp_path / "linear_weight_checks.json"
    with (tmp_path / "native_reference.log").open("w") as log:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--output", str(report)],
            cwd=tmp_path,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    assert result.returncode == 0, (tmp_path / "native_reference.log").read_text()
    assert len(json.loads(report.read_text())["native_reference_cases"]) == 20

    # Exercise the disabled-layout path after the real full runtime is already
    # initialized by conftest; this must not enter the conflicting TBE compiler.
    original = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    try:
        torch.npu.config.allow_internal_format = False
        weight = torch.randn((32, 16), device="npu:0", dtype=torch.bfloat16)
        actual, transposed = prepare_row_parallel_weight(weight)
        torch.testing.assert_close(actual, weight.t().contiguous(), atol=0, rtol=0)
        assert transposed and torch_npu.get_npu_format(actual) == 2
    finally:
        torch.npu.config.allow_internal_format = original == b"enable"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with torch.inference_mode():
        _native_comparison(parser.parse_args().output)
