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

"""Token-offset tile flags for paged KV cache layout checks (Triton Ascend)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_MAX_TILE_SIZE = 4096
_TILE_BUDGET = 4096
_MAX_TILES_PER_PROGRAM = 16


@triton.jit
def _token_offset_tile_flag_kernel(
    offsets,
    indptr,
    lengths,
    tileptr,
    output,
    max_tiles,
    offset_count,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    """Flag TILES consecutive tiles of one request; lane padding never decides."""
    request = tl.program_id(0)
    group = tl.program_id(1)
    tile_ids = group * TILES + tl.arange(0, TILES)
    # Clamp the metadata on the device: run() must not read it back.
    start = tl.minimum(tl.maximum(tl.load(indptr + request), 0), offset_count)
    end = tl.minimum(tl.maximum(tl.load(indptr + request + 1), 0), offset_count)
    length = tl.minimum(tl.maximum(tl.load(lengths + request), 0), tl.maximum(end - start, 0))
    output_count = tl.num_programs(0) * max_tiles
    out_base = tl.minimum(tl.maximum(tl.load(tileptr + request), 0), output_count - max_tiles)
    lane = tl.arange(0, BLOCK)
    complete = (tile_ids < max_tiles) & ((tile_ids + 1) * TILE <= length)
    first = tl.load(offsets + start + tile_ids * TILE, complete, other=0)
    address = start + tile_ids[:, None] * TILE + lane[None, :]
    data = tl.load(offsets + address, complete[:, None] & (lane[None, :] < TILE), other=0)
    # Compare through the difference: first + lane would wrap at INT32_MAX.
    mismatch = tl.sum(
        tl.where(lane[None, :] < TILE, ((data - first[:, None]) != lane[None, :]).to(tl.int32), 0),
        axis=1,
    )
    flag = complete & (first % TILE == 0) & (mismatch == 0)
    tl.store(output + out_base + tile_ids, flag.to(tl.uint8), tile_ids < max_tiles)


def _validate(inputs, attributes) -> int:
    """Check inputs and attributes once and return the request count."""
    if not isinstance(inputs, (tuple, list)) or len(inputs) != 4:
        raise ValueError("expected offsets, indptr, lengths and tileptr")
    if not isinstance(attributes, dict) or set(attributes) != {"tile_size", "max_tiles_per_seq"}:
        raise ValueError("tile_size and max_tiles_per_seq are required")
    tile = attributes["tile_size"]
    max_tiles = attributes["max_tiles_per_seq"]
    for value in (tile, max_tiles):
        if type(value) is not int or value < 1:
            raise ValueError("attributes must be positive integers")
    if tile > _MAX_TILE_SIZE:
        raise ValueError(f"tile_size supported range is [1, {_MAX_TILE_SIZE}]")
    offsets, indptr, lengths, tileptr = inputs
    for tensor in inputs:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise TypeError("inputs must be int32 tensors")
        if tensor.device.type != "npu":
            raise ValueError("inputs must be on NPU")
        if not tensor.is_contiguous():
            raise ValueError("inputs must be contiguous; storage offset is supported")
        if tensor.device != offsets.device:
            raise ValueError("inputs must be on the same device")
        if tensor.dim() != 1:
            raise ValueError("inputs must be 1-D vectors")
        if tensor.numel() > _INT32_MAX:
            raise ValueError("inputs must be int32-indexable")
    requests = lengths.numel()
    if indptr.numel() != requests + 1 or tileptr.numel() != requests + 1:
        raise ValueError("indptr and tileptr must have R + 1 entries")
    if requests * max_tiles > _INT32_MAX:
        raise ValueError("output must not exceed INT32_MAX elements")
    # Keeps (tile + 1) * tile_size exact inside the kernel.
    if max_tiles * tile > _INT32_MAX:
        raise ValueError("max_tiles_per_seq * tile_size must fit in INT32")
    # One-time preflight readback; excluded from prepared.run timing.
    boundaries = indptr.cpu().tolist()
    segment_lengths = lengths.cpu().tolist()
    output_offsets = tileptr.cpu().tolist()
    offset_values = offsets.cpu().tolist()
    if boundaries[0] != 0 or boundaries[-1] != offsets.numel():
        raise ValueError("indptr must start at 0 and end at offsets.numel()")
    if output_offsets != [request * max_tiles for request in range(requests + 1)]:
        raise ValueError("tileptr must be dense: [0, K, 2K, ..., R*K]")
    for request, length in enumerate(segment_lengths):
        begin = boundaries[request]
        end = boundaries[request + 1]
        if begin > end:
            raise ValueError("indptr must be non-decreasing")
        if not 0 <= length <= end - begin:
            raise ValueError("lengths must not exceed the request segment")
        if -(-length // tile) > max_tiles:
            raise ValueError("max_tiles_per_seq is smaller than the request length requires")
    if any(value < 0 for value in offset_values):
        raise ValueError("offsets must be non-negative")
    return requests


class Prepared:
    """Validated fixed-shape call; reads the current inputs on the current stream."""

    def __init__(self, inputs, attributes) -> None:
        self._inputs = tuple(inputs)
        self._tile = attributes["tile_size"]
        self._max_tiles = attributes["max_tiles_per_seq"]
        self._requests = _validate(self._inputs, attributes)
        self._shape = (self._requests * self._max_tiles,)

    def run(self) -> torch.Tensor:
        offsets, indptr, lengths, tileptr = self._inputs
        output = torch.empty(self._shape, dtype=torch.uint8, device=offsets.device)
        if self._requests == 0:
            return output
        if offsets.numel() == 0:
            # An empty offsets tensor has no storage, so no masked gather may reach it.
            return torch.zeros_like(output)
        block = triton.next_power_of_2(self._tile)
        tiles_per_program = max(1, min(_MAX_TILES_PER_PROGRAM, _TILE_BUDGET // block))
        _token_offset_tile_flag_kernel[(self._requests, triton.cdiv(self._max_tiles, tiles_per_program))](
            offsets,
            indptr,
            lengths,
            tileptr,
            output,
            self._max_tiles,
            offsets.numel(),
            TILE=self._tile,
            BLOCK=block,
            TILES=tiles_per_program,
        )
        return output


def prepare(inputs, attributes) -> Prepared:
    """Validate the inputs once and prepare a fixed-shape call."""
    return Prepared(inputs, attributes)


def run(inputs, attributes) -> torch.Tensor:
    """Validate the inputs and execute one call."""
    return prepare(inputs, attributes).run()
