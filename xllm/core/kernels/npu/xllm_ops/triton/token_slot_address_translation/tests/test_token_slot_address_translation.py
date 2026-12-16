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

"""NPU tests for the token slot address translation operator."""

from __future__ import annotations

import pytest
import torch
import torch_npu
from solution import prepare, run


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="NPU is required")


def _reference(slots: torch.Tensor, mapping: torch.Tensor, block_size: int) -> torch.Tensor:
    """Independent CPU reference: integer division and remainder, no floats."""
    ids = slots.tolist()
    tables = mapping.tolist()
    rows = [tables] if mapping.dim() == 1 else tables
    result = []
    for table in rows:
        row = []
        for slot in ids:
            if slot < 0:
                row.append(-1)
            else:
                row.append(table[slot // block_size] * block_size + slot % block_size)
        result.append(row)
    tensor = torch.tensor(result, dtype=torch.int32)
    return tensor.reshape(-1) if mapping.dim() == 1 else tensor


def _make_inputs(tokens: int, layers: int, blocks: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    slots = torch.randint(-3, blocks * 4, (tokens,), generator=generator, dtype=torch.int32)
    slots = torch.where(slots < 0, torch.full_like(slots, -1), slots.clamp(0, blocks - 1))
    mapping = torch.randint(0, blocks, (layers, blocks), generator=generator, dtype=torch.int32)
    return slots, mapping


CASES = [
    (8, 1, 4, 4),
    (3, 1, 4, 4),
    (0, 2, 4, 4),
    (33, 3, 17, 1),
    (257, 3, 129, 17),
    (2, 2, 4, 128),
    (257, 1, 257, 128),
    (512, 8, 4096, 16),
    (8192, 4, 1024, 32),
]


@pytest.mark.parametrize("tokens,layers,blocks,block_size", CASES)
def test_matches_reference(tokens: int, layers: int, blocks: int, block_size: int) -> None:
    slots, mapping = _make_inputs(tokens, layers, blocks, seed=tokens + block_size)
    if layers == 1:
        mapping = mapping.reshape(blocks)
    expected = _reference(slots, mapping, block_size)
    actual = run([slots.npu(), mapping.npu()], {"block_size": block_size}).cpu()
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_high_int32_mapping_stays_exact() -> None:
    slots = torch.tensor([0, 1, -1], dtype=torch.int32, device="npu")
    mapping = torch.tensor([2147483646, 2147483647], dtype=torch.int32, device="npu")
    out = run([slots, mapping], {"block_size": 1}).cpu().tolist()
    assert out == [2147483646, 2147483647, -1]


def test_output_is_independent_and_inputs_unchanged() -> None:
    slots, mapping = _make_inputs(64, 2, 128, seed=7)
    slots_npu, mapping_npu = slots.npu(), mapping.npu()
    prepared = prepare([slots_npu, mapping_npu], {"block_size": 16})
    first, second = prepared.run(), prepared.run()
    assert torch.equal(slots_npu.cpu(), slots)
    assert torch.equal(mapping_npu.cpu(), mapping)
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()


def test_rebinding_after_set_() -> None:
    slots, mapping = _make_inputs(16, 1, 32, seed=11)
    slots_npu, mapping_npu = slots.npu(), mapping.npu()
    prepared = prepare([slots_npu, mapping_npu], {"block_size": 8})
    expected = _reference(slots, mapping, 8)
    assert torch.equal(prepared.run().cpu(), expected)
    storage = torch.empty(slots.numel() + 1, dtype=torch.int32, device="npu")
    view = storage[1:]
    view.copy_(slots_npu)
    slots_npu.set_(view)
    assert torch.equal(prepared.run().cpu(), expected)


def test_rejects_bad_arguments() -> None:
    slots = torch.zeros(4, dtype=torch.int32, device="npu")
    mapping = torch.zeros(8, dtype=torch.int32, device="npu")
    with pytest.raises(TypeError):
        prepare([slots.to(torch.int64), mapping], {"block_size": 4})
    with pytest.raises(TypeError):
        prepare([slots, mapping.to(torch.float32)], {"block_size": 4})
    with pytest.raises(ValueError):
        prepare([slots.cpu(), mapping], {"block_size": 4})
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": 0})
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": -4})
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": True})
    with pytest.raises(ValueError):
        prepare([slots], {"block_size": 4})
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": 4, "unknown": 1})


def test_rejects_out_of_range_values() -> None:
    slots = torch.tensor([0, 32], dtype=torch.int32, device="npu")
    mapping = torch.zeros(8, dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": 4})
    negative = torch.tensor([-1, 0, 1], dtype=torch.int32, device="npu")
    bad_mapping = torch.tensor([0, -1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        prepare([negative, bad_mapping], {"block_size": 4})


def test_rejects_non_nd_format(monkeypatch: pytest.MonkeyPatch) -> None:
    # The device cannot build an int32 internal-format tensor here, so cover the
    # guard by reporting FRACTAL_NZ for the mapping while keeping the storage real.
    slots = torch.zeros(4, dtype=torch.int32, device="npu")
    mapping = torch.zeros(8, dtype=torch.int32, device="npu")
    real = torch_npu.get_npu_format

    def fake(tensor: torch.Tensor) -> int:
        return real(tensor) if tensor is slots else torch_npu.Format.FRACTAL_NZ

    monkeypatch.setattr(torch_npu, "get_npu_format", fake)
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": 4})


def test_rejects_mapping_value_overflow() -> None:
    # A one-row table can still hold a page id whose translated address exceeds
    # INT32, so the bound must be checked against the values, not the table width.
    slots = torch.tensor([0], dtype=torch.int32, device="npu")
    mapping = torch.tensor([1073741824], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        prepare([slots, mapping], {"block_size": 4})


def test_runs_on_non_current_device() -> None:
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPUs")

    torch.npu.set_device(0)
    slots, mapping = _make_inputs(32, 2, 64, seed=5)
    slots_npu, mapping_npu = slots.to("npu:1"), mapping.to("npu:1")
    out = run([slots_npu, mapping_npu], {"block_size": 8})
    assert out.device.index == 1
    assert torch.equal(out.cpu(), _reference(slots, mapping, 8))
