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

"""Run explicitly with pytest on Ascend 910C after building the operator."""

from __future__ import annotations

import gc
import json
import statistics
import time
from collections.abc import Callable

import numpy as np
import pytest
import torch
import torch_npu
from row_col_task import solution
from task import golden

_ENTRY_POINTS = [solution.prepare, solution.run_direct, solution.run]
_CASES = {case["case_name"]: case for case in golden.CASES}
_STREAM_CASES = [_CASES[name] for name in golden.COVERAGE["stream_case_ids"]]


def _device_input(x: golden.Matrix) -> torch.Tensor:
    # Transfer the raw FP16 encoding, including signed zeros and subnormals.
    return torch.from_numpy(x.view(np.int16)).to("npu").view(torch.float16)


def _check_outputs(
    x: torch.Tensor | None,
    original: golden.Matrix,
    outputs: solution.Outputs,
    expected: golden.Expected,
    kind: str,
) -> None:
    assert len(outputs) == 4
    tensors = outputs if x is None else (x, *outputs)
    assert all(t.device.type == "npu" and t.device.index == torch.npu.current_device() for t in tensors)
    assert len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)
    for index, (tensor, reference) in enumerate(zip(outputs, expected, strict=True)):
        assert tensor.is_contiguous()
        assert tensor.shape == reference.shape
        actual = tensor.cpu().numpy()
        assert actual.dtype == reference.dtype
        if index >= 2:
            np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))
        else:
            maxima = expected[2][:, None] if index == 0 else expected[3][None, :]
            differences = golden.check_quantized(
                actual,
                reference,
                golden.scaled(original, maxima),
                exact=kind.startswith("ties") or kind in {"zeros", "signed_zero"},
            )
            if differences:
                print(json.dumps({"output": index, "near_half_differences": differences}))
    if x is not None:
        np.testing.assert_array_equal(x.view(torch.int16).cpu().numpy(), original.view(np.int16))


@pytest.mark.parametrize("case", golden.CASES, ids=list(_CASES))
def test_public_case(case: golden.Case) -> None:
    original = golden.generate(case)
    x = _device_input(original)
    expected = golden.calculate(original)
    for entry in (solution.run, solution.run_direct):
        _check_outputs(x, original, entry([x], {}), expected, case["kind"])


@pytest.mark.parametrize("name", golden.COVERAGE["extra_input_case_ids"])
def test_nonzero_storage_offset(name: str) -> None:
    case = _CASES[name.split("__extra_seed_")[0]]
    original = golden.generate({**case, "case_name": name, "kind": "random", "performance": False})
    padded = torch.empty(original.size + 16, dtype=torch.float16, device="npu")
    x = padded[1 : 1 + original.size].view(original.shape)
    x.copy_(_device_input(original))
    expected = golden.calculate(original)
    for entry in (solution.run, solution.run_direct):
        _check_outputs(x, original, entry([x], {}), expected, "random")


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_invalid_inputs(entry: Callable[..., object]) -> None:
    x = _device_input(golden.generate(golden.PERFORMANCE_CASES[0]))

    def empty(*shape: int) -> torch.Tensor:
        return torch.empty(shape, device=x.device, dtype=x.dtype)

    invalid = {
        "input_count": ([], {}),
        "attributes_type": ([x], []),
        "unknown_attribute": ([x], {"unknown": 1}),
        "cpu_input": ([x.cpu()], {}),
        "bf16": ([x.bfloat16()], {}),
        "float32": ([x.float()], {}),
        "rank": ([empty(2, 2, 2)], {}),
        "empty_m": ([empty(0, 2)], {}),
        "empty_n": ([empty(2, 0)], {}),
        "odd_n": ([empty(2, 3)], {}),
        "large_m": ([empty(4097, 2)], {}),
        "large_n": ([empty(2, 4098)], {}),
        "noncontiguous": ([empty(4, 8)[:, ::2]], {}),
    }
    assert set(invalid) == set(golden.COVERAGE["negative_scenarios"])
    for inputs, attributes in invalid.values():
        with pytest.raises(
            (TypeError, ValueError, RuntimeError),
            match="one input|dictionary|no attributes|on an NPU|contiguous FP16|even 2",
        ):
            entry(inputs, attributes)


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_contiguous_fractal_nz_is_rejected(entry: Callable[..., object]) -> None:
    # The torch_npu 2.10 config property is write-only.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        x = torch.ones((32, 32), dtype=torch.float16, device="npu")
        packed = torch_npu.npu_format_cast(x, 29)
        assert packed.is_contiguous()
        assert torch_npu.get_npu_format(packed) == 29
        with pytest.raises((ValueError, RuntimeError), match="ND storage"):
            entry([packed], {})
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.mark.parametrize("shape", [(1, 32), (2, 16), (4, 8), (8, 4), (16, 2), (32, 1)])
def test_prepared_input_reshaped(shape: tuple[int, int]) -> None:
    x = torch.ones((8, 4), dtype=torch.float16, device="npu")
    plan = solution.prepare([x], {})
    if shape == (8, 4):
        x.transpose_(0, 1)
    else:
        x.resize_(shape)
    with pytest.raises((ValueError, RuntimeError), match="input changed|contiguous|even"):
        plan.run()


def test_validator_rejects_invalid_outputs() -> None:
    original = golden.generate(golden.CASES[2])
    x = _device_input(original)
    expected = golden.calculate(original)
    outputs = solution.run([x], {})
    backing = torch.empty(x.numel() + 1, device=x.device, dtype=torch.int8)
    invalid = (
        tuple(t.cpu() for t in outputs),
        (x, *outputs[1:]),
        (backing[:-1].view_as(x), backing[1:].view_as(x), *outputs[2:]),
    )
    for result in invalid:
        with pytest.raises(AssertionError):
            _check_outputs(x, original, result, expected, "random")


def test_prepared_streams() -> None:
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    pending = []
    for case, stream in zip(_STREAM_CASES, streams, strict=True):
        original = golden.generate(case)
        with torch.npu.stream(stream):
            x = _device_input(original)
            plan = solution.prepare([x], {})
            buffers = [t.data_ptr() for t in plan.outputs]
            for _ in range(golden.COVERAGE["min_prepared_calls_per_stream"]):
                outputs = plan.run()
                assert [t.data_ptr() for t in outputs] == buffers
            pending.append((original, x, outputs, solution.run([x], {})))
    torch.npu.synchronize()
    for original, x, outputs, native in pending:
        expected = golden.calculate(original)
        for result in (outputs, native):
            _check_outputs(x, original, result, expected, "random")


def test_input_released_on_another_stream() -> None:
    original = golden.generate(_STREAM_CASES[0])
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    with torch.npu.stream(producer):
        x = _device_input(original)
    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        outputs = solution.run([x], {})
    del x
    with torch.npu.stream(producer):
        for _ in range(30):
            torch.empty(original.shape, device="npu", dtype=torch.float16).fill_(7)
    torch.npu.synchronize()
    _check_outputs(None, original, outputs, golden.calculate(original), "random")


def test_fresh_outputs_survive_allocator_pressure() -> None:
    original = golden.generate(golden.PERFORMANCE_CASES[2])
    x = _device_input(original)
    kept = [solution.run([x], {}) for _ in range(8)]
    assert len({t.untyped_storage().data_ptr() for result in kept for t in result}) == 32
    for _ in range(32):
        solution.run([x], {})
        pressure = [torch.empty_like(t).fill_(7) for t in kept[0]]
        del pressure
    torch.npu.synchronize()
    expected = golden.calculate(original)
    for result in kept:
        _check_outputs(x, original, result, expected, "random")


@pytest.mark.parametrize("case", golden.PERFORMANCE_CASES, ids=golden.COVERAGE["performance_case_ids"])
def test_workspace_and_repeated_allocations(case: golden.Case) -> None:
    x = _device_input(golden.generate(case))
    m, n = x.shape
    partial = 4 * ((m + 63) // 64) * ((n + 255) // 256) * (64 + 256)
    output_bytes = 2 * m * n + 4 * (m + n)
    for entry in (solution.run, solution.run_direct):
        entry([x], {})
        torch.npu.synchronize()
        gc.collect()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        result = entry([x], {})
        torch.npu.synchronize()
        delta = torch.npu.max_memory_allocated() - before
        bound = partial
        if entry is solution.run:
            bound += 16 * 1024 * 1024
            assert 0 < solution.aclnn_workspace_bytes() <= bound
        assert delta <= output_bytes + bound + 16 * 1024
        del result
        for _ in range(20):
            entry([x], {})
            torch.npu.synchronize()
        gc.collect()
        torch.npu.synchronize()
        assert torch.npu.memory_allocated() == before


def _measure(fn: Callable[[], solution.Outputs]) -> list[float]:
    for _ in range(50):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(200):
            fn()
        torch.npu.synchronize()
        times.append((time.perf_counter_ns() - start) / 200 / 1000)
    return times


@pytest.mark.parametrize("case", golden.PERFORMANCE_CASES, ids=golden.COVERAGE["performance_case_ids"])
def test_latency(case: golden.Case) -> None:
    original = golden.generate(case)
    x = _device_input(original)
    expected = golden.calculate(original)

    def fp32() -> solution.Outputs:
        a = x.float()
        absolute = a.abs()
        rows, cols = absolute.amax(dim=1), absolute.amax(dim=0)

        def quantize(scale: torch.Tensor) -> torch.Tensor:
            safe = torch.where(scale == 0, torch.ones_like(scale), scale)
            return (a * (127.0 / safe)).round().clamp(-127, 127).to(torch.int8)

        return quantize(rows[:, None]), quantize(cols[None, :]), rows, cols

    def dynamic() -> solution.Outputs:
        qr, _ = torch_npu.npu_dynamic_quant(x)
        qc, _ = torch_npu.npu_dynamic_quant(x.t().contiguous())
        absolute = x.float().abs()
        return qr, qc.t().contiguous(), absolute.amax(dim=1), absolute.amax(dim=0)

    def custom() -> solution.Outputs:
        return solution.run([x], {})

    _check_outputs(x, original, custom(), expected, "random")
    times = {"custom": _measure(custom)}
    for baseline in (fp32, dynamic):
        try:
            _check_outputs(x, original, baseline(), expected, "random")
        except AssertionError:
            continue
        times[baseline.__name__] = _measure(baseline)
    print(json.dumps({"case": case["case_name"], "wall_us_rounds": times}))
    assert len(times) > 1, "no numerically valid baseline"
    fastest = min(statistics.median(t) for name, t in times.items() if name != "custom")
    limit = 1.0 if x.shape == (4096, 4096) else 1 / 1.3
    assert statistics.median(times["custom"]) / fastest <= limit
