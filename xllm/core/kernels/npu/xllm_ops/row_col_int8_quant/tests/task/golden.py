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

"""Independent NumPy reference and the public task's deterministic inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class InputDesc(TypedDict):
    shape: list[int]


class Case(TypedDict):
    case_name: str
    input_desc: list[InputDesc]
    kind: str
    performance: bool


Matrix = NDArray[np.float16]
Stats = NDArray[np.float32]
Quantized = NDArray[np.int8]
Expected = tuple[Quantized, Quantized, Stats, Stats]

_ROOT = Path(__file__).resolve().parent
CASES: list[Case] = json.loads((_ROOT / "case.json").read_text())
COVERAGE = json.loads((_ROOT / "coverage_requirements.json").read_text())
PERFORMANCE_CASES = [case for case in CASES if case["performance"]]


def generate(case: Case) -> Matrix:
    key = ("20261014/" + case["case_name"]).encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    shape = case["input_desc"][0]["shape"]
    x = rng.normal(size=shape).astype(np.float32).astype(np.float16)
    kind = case["kind"]
    if kind == "zeros":
        x.fill(0)
    elif kind == "zero_axes":
        x[0, :] = 0
        x[:, 0] = 0
    elif kind in ("subnormal", "extreme"):
        x.fill(np.nextafter(np.float16(0), np.float16(1)))
        if kind == "subnormal":
            x[:, ::2] *= -1
        else:
            x[0, 0], x[-1, -1] = -65504, 65504
    elif kind in ("ties_row", "ties_col"):
        ties = np.array([127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0], dtype=np.float16)
        x[:] = ties if kind == "ties_row" else ties[:, None]
    elif kind == "signed_zero":
        x.fill(0)
        x[:, ::2] = np.float16(-0.0)
    elif kind != "random":
        raise ValueError(f"unknown case kind {kind}")
    return x


def scaled(x: Matrix, maxima: Stats) -> Stats:
    ratio = np.zeros_like(maxima)
    np.divide(np.float32(127), maxima, out=ratio, where=maxima != 0)
    return x.astype(np.float32) * ratio


def calculate(x: Matrix) -> Expected:
    absolute = np.abs(x.astype(np.float32))
    rows = absolute.max(axis=1)
    cols = absolute.max(axis=0)
    qr = np.clip(np.rint(scaled(x, rows[:, None])), -127, 127).astype(np.int8)
    qc = np.clip(np.rint(scaled(x, cols[None, :])), -127, 127).astype(np.int8)
    return qr, qc, rows, cols


def calc_expect_func(
    input_data: list[Matrix], output_desc: object = None, attr: object = None
) -> list[Quantized | Stats]:
    """Adapter for the expect_func field in case.json."""
    return list(calculate(input_data[0]))


def check_quantized(actual: Quantized, expected: Quantized, values: Stats, *, exact: bool) -> int:
    """Allow a one-step difference only at FP32 half-integer boundaries."""
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    mismatches = int(np.count_nonzero(delta))
    if mismatches:
        near_half = np.abs(values - np.floor(values) - np.float32(0.5)) <= np.float32(2e-5)
        if exact or np.any(actual == -128) or np.any((delta != 0) & ((delta > 1) | ~near_half)):
            raise AssertionError(f"{mismatches} differing INT8 values, outside tolerance")
    return mismatches
