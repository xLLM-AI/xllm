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

"""NPU tests for the token-offset tile flag operator."""

from __future__ import annotations

import random

import pytest
import torch
from solution import prepare, run


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="NPU is required")


def _tensor(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="npu")


def _inputs(values: list[list[int]]) -> list[torch.Tensor]:
    return [_tensor(column) for column in values]


def _run(values: list[list[int]], attributes: dict[str, int]) -> list[int]:
    return run(_inputs(values), attributes).cpu().tolist()


def _reference(
    offsets: list[int],
    indptr: list[int],
    lengths: list[int],
    tileptr: list[int],
    tile_size: int,
    max_tiles: int,
) -> list[int]:
    """Independent scalar oracle over Python ints; exact at INT32_MAX."""
    result = [0] * (len(lengths) * max_tiles)
    for request, length in enumerate(lengths):
        for tile in range(max_tiles):
            begin = tile * tile_size
            if begin + tile_size > length:
                continue
            data = offsets[indptr[request] + begin : indptr[request] + begin + tile_size]
            aligned = data[0] % tile_size == 0
            consecutive = all(data[lane] - data[lane - 1] == 1 for lane in range(1, tile_size))
            result[tileptr[request] + tile] = int(aligned and consecutive)
    return result


LITERAL_CASES: list[tuple[str, list[list[int]], dict[str, int], list[int]]] = [
    (
        "aligned_unaligned_and_broken_tiles",
        [
            [0, 1, 2, 3, 1, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2],
            [0, 4, 8, 12, 15],
            [4, 4, 4, 3],
            [0, 2, 4, 6, 8],
        ],
        {"tile_size": 4, "max_tiles_per_seq": 2},
        [1, 0, 0, 0, 0, 0, 0, 0],
    ),
    (
        "empty_requests",
        [[], [0], [], [0]],
        {"tile_size": 4, "max_tiles_per_seq": 2},
        [],
    ),
    (
        "empty_offsets",
        [[], [0, 0, 0], [0, 0], [0, 2, 4]],
        {"tile_size": 4, "max_tiles_per_seq": 2},
        [0, 0, 0, 0],
    ),
    (
        "segment_padding_ignored",
        [[0, 1, 2, 3, 999, 999, 8, 9, 10, 11], [0, 6, 10], [4, 4], [0, 2, 4]],
        {"tile_size": 4, "max_tiles_per_seq": 2},
        [1, 0, 1, 0],
    ),
    (
        "padding_tail_and_interior_break",
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13, 15, 16], [0, 10, 18], [6, 8], [0, 3, 6]],
        {"tile_size": 4, "max_tiles_per_seq": 3},
        [1, 0, 0, 1, 0, 0],
    ),
    (
        "near_int32_limit",
        [
            [2147483643, 2147483644, 2147483645, 2147483646, 2147483647, 0, 2147483644, 2147483645, 2147483646],
            [0, 9],
            [9],
            [0, 3],
        ],
        {"tile_size": 3, "max_tiles_per_seq": 3},
        [1, 0, 0],
    ),
]


@pytest.mark.parametrize("name,values,attributes,expected", LITERAL_CASES, ids=[case[0] for case in LITERAL_CASES])
def test_literal_layouts(name: str, values: list[list[int]], attributes: dict[str, int], expected: list[int]) -> None:
    assert _run(values, attributes) == expected


def _make_layout(requests: int, tile_size: int, max_tiles: int, seed: int) -> list[list[int]]:
    """Deterministic CSR metadata mixing aligned, misaligned and broken tiles."""
    rng = random.Random(seed)
    offsets: list[int] = []
    indptr = [0]
    lengths: list[int] = []
    for request in range(requests):
        value = request * max_tiles * tile_size + rng.randrange(tile_size)
        segment: list[int] = []
        for _ in range(max_tiles):
            aligned_start = value - value % tile_size
            mode = rng.randrange(4)
            if mode == 0:
                start = aligned_start + 1
            elif mode == 3:
                start = aligned_start + rng.randrange(tile_size)
            else:
                start = aligned_start
            tile = [start + lane for lane in range(tile_size)]
            if mode == 1 and tile_size > 1:
                tile[rng.randrange(tile_size)] += 1
            segment.extend(tile)
            value = tile[-1] + rng.choice((1, 1, 2, 5))
        length = rng.randrange(len(segment) + 1)
        offsets.extend(segment[:length])
        indptr.append(len(offsets))
        lengths.append(length)
    return [offsets, indptr, lengths, [request * max_tiles for request in range(requests + 1)]]


GENERATED_CASES: list[tuple[int, int, int, int]] = [
    (5, 1, 17, 11),
    (5, 3, 5, 12),
    (5, 128, 3, 13),
    (2, 4096, 2, 22),
    (8, 128, 17, 15),
    (9, 255, 19, 16),
    (9, 257, 19, 17),
    (32, 128, 65, 18),
]


@pytest.mark.parametrize("requests,tile_size,max_tiles,seed", GENERATED_CASES)
def test_matches_reference(requests: int, tile_size: int, max_tiles: int, seed: int) -> None:
    values = _make_layout(requests, tile_size, max_tiles, seed)
    attributes = {"tile_size": tile_size, "max_tiles_per_seq": max_tiles}
    expected = _reference(*values, tile_size, max_tiles)
    assert _run(values, attributes) == expected


def test_output_is_independent_and_inputs_unchanged() -> None:
    values = _make_layout(3, 16, 4, seed=21)
    inputs = _inputs(values)
    before = [tensor.cpu().clone() for tensor in inputs]
    prepared = prepare(inputs, {"tile_size": 16, "max_tiles_per_seq": 4})
    first, second = prepared.run(), prepared.run()
    for tensor, original in zip(inputs, before):
        assert torch.equal(tensor.cpu(), original)
    assert torch.equal(first, second)
    assert first.dtype == torch.uint8
    assert first.shape == (3 * 4,)
    assert first.is_contiguous()
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()


def test_rebinding_after_set_() -> None:
    values = _make_layout(2, 16, 4, seed=11)
    inputs = _inputs(values)
    prepared = prepare(inputs, {"tile_size": 16, "max_tiles_per_seq": 4})
    expected = _reference(*values, 16, 4)
    assert prepared.run().cpu().tolist() == expected
    storage = torch.empty(len(values[0]) + 1, dtype=torch.int32, device="npu")
    view = storage[1:]
    view.copy_(inputs[0])
    inputs[0].set_(view)
    assert prepared.run().cpu().tolist() == expected


def test_rejects_bad_arguments() -> None:
    values = _make_layout(1, 128, 2, seed=5)
    offsets, indptr, lengths, tileptr = _inputs(values)
    attributes = {"tile_size": 128, "max_tiles_per_seq": 2}
    with pytest.raises(TypeError):
        prepare([offsets.to(torch.int64), indptr, lengths, tileptr], attributes)
    with pytest.raises(TypeError):
        prepare([offsets, indptr.to(torch.float32), lengths, tileptr], attributes)
    with pytest.raises(ValueError):
        prepare([offsets.cpu(), indptr, lengths, tileptr], attributes)
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths], attributes)
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 128, "max_tiles_per_seq": 2, "unknown": 1})
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 0, "max_tiles_per_seq": 2})
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 4097, "max_tiles_per_seq": 2})
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": True, "max_tiles_per_seq": 2})
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 128, "max_tiles_per_seq": 0})


def test_rejects_noncontiguous_inputs() -> None:
    values = _make_layout(1, 128, 2, seed=6)
    indptr, lengths, tileptr = (_tensor(values[index]) for index in (1, 2, 3))
    offsets = torch.zeros(2 * len(values[0]), dtype=torch.int32, device="npu")[::2]
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 128, "max_tiles_per_seq": 2})


def test_rejects_inconsistent_metadata() -> None:
    values = _make_layout(1, 128, 2, seed=7)
    offsets, indptr, lengths, tileptr = _inputs(values)
    attributes = {"tile_size": 128, "max_tiles_per_seq": 2}
    sparse_tileptr = _tensor([0, 0, 2])
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, sparse_tileptr], attributes)
    oversize_lengths = _tensor([len(values[0]) + 1])
    with pytest.raises(ValueError):
        prepare([offsets, indptr, oversize_lengths, tileptr], attributes)
    truncated_indptr = _tensor([0, len(values[0]) - 1])
    with pytest.raises(ValueError):
        prepare([offsets, truncated_indptr, lengths, tileptr], attributes)
    with pytest.raises(ValueError):
        prepare([offsets, _tensor([0]), lengths, tileptr], attributes)
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 128, "max_tiles_per_seq": 1})


def test_rejects_negative_offsets() -> None:
    offsets = _tensor([-4, -3, -2, -1])
    indptr = _tensor([0, 4])
    lengths = _tensor([4])
    tileptr = _tensor([0, 1])
    with pytest.raises(ValueError):
        prepare([offsets, indptr, lengths, tileptr], {"tile_size": 4, "max_tiles_per_seq": 1})
