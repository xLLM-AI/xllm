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

"""NPU tests for the token slot address translation Triton kernel."""

from __future__ import annotations

import pytest
import torch


def _translate(slots: torch.Tensor, mapping: torch.Tensor, block_size: int) -> torch.Tensor:
    # 与 tests/python/test_dcp_packed_a2a.py 一致：在用例内惰性导入，保证无 NPU
    # 或无 triton-ascend 的环境里 skipif 先生效，不会因导入失败而收集报错。
    from xllm.python.kernels_npu.triton.token_slot_address_translation import (
        token_slot_address_translation,
    )

    return token_slot_address_translation(slots, mapping, block_size)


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
    slots = torch.randint(
        -3,
        blocks * 4,
        (tokens,),
        generator=generator,
        dtype=torch.int32,
    )
    slots = torch.where(
        slots < 0,
        torch.full_like(slots, -1),
        slots.clamp(0, blocks - 1),
    )
    mapping = torch.randint(
        0,
        blocks,
        (layers, blocks),
        generator=generator,
        dtype=torch.int32,
    )
    return slots, mapping


SINGLE_LAYER: list[tuple[int, int, int, int]] = [
    (8, 1, 8, 4),
    (3, 1, 3, 4),
    (257, 1, 129, 17),
]

MULTI_LAYER: list[tuple[int, int, int, int]] = [
    (8, 2, 8, 4),
    (33, 3, 17, 1),
    (257, 3, 129, 17),
    (257, 1, 257, 128),
    (512, 8, 4096, 16),
    (8192, 4, 1024, 32),
]


@pytest.mark.parametrize("tokens,layers,blocks,block_size", SINGLE_LAYER + MULTI_LAYER)
def test_matches_reference(tokens: int, layers: int, blocks: int, block_size: int) -> None:
    slots, mapping = _make_inputs(tokens, layers, blocks, seed=tokens + block_size)
    if layers == 1:
        mapping = mapping.reshape(blocks)
    slots_npu = slots.npu()
    mapping_npu = mapping.npu()
    expected = _reference(slots, mapping, block_size)
    actual = _translate(slots_npu, mapping_npu, block_size).cpu()
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_preserves_inputs_and_returns_fresh_output() -> None:
    slots, mapping = _make_inputs(64, 2, 128, seed=7)
    slots_npu, mapping_npu = slots.npu(), mapping.npu()
    first = _translate(slots_npu, mapping_npu, 16)
    second = _translate(slots_npu, mapping_npu, 16)
    assert torch.equal(slots_npu.cpu(), slots)
    assert torch.equal(mapping_npu.cpu(), mapping)
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()


def test_empty_slots() -> None:
    slots = torch.empty(0, dtype=torch.int32, device="npu")
    mapping = torch.zeros((2, 4), dtype=torch.int32, device="npu")
    assert _translate(slots, mapping, 4).shape == (2, 0)
    single = torch.zeros((4,), dtype=torch.int32, device="npu")
    assert _translate(slots, single, 4).shape == (0,)


def test_high_int32_mapping_stays_exact() -> None:
    slots = torch.tensor([0, 1, -1], dtype=torch.int32, device="npu")
    mapping = torch.tensor([2147483646, 2147483647], dtype=torch.int32, device="npu")
    assert _translate(slots, mapping, 1).cpu().tolist() == [
        2147483646,
        2147483647,
        -1,
    ]


def test_rejects_bad_arguments() -> None:
    slots = torch.zeros(4, dtype=torch.int32, device="npu")
    mapping = torch.zeros(8, dtype=torch.int32, device="npu")
    with pytest.raises(TypeError):
        _translate(slots.to(torch.int64), mapping, 4)
    with pytest.raises(TypeError):
        _translate(slots, mapping.to(torch.float32), 4)
    with pytest.raises(ValueError):
        _translate(slots.cpu(), mapping, 4)
    with pytest.raises(ValueError):
        _translate(slots, mapping, 0)
    with pytest.raises(ValueError):
        _translate(slots, mapping, -4)
    with pytest.raises(ValueError):
        _translate(slots, mapping, True)
