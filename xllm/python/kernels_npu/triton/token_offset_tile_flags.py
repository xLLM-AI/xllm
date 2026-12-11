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

"""Token-offset tile flags for paged KV cache layout checks."""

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
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    """Flag TILES consecutive tiles of one request; lane padding never decides."""
    request = tl.program_id(0)
    group = tl.program_id(1)
    tile_ids = group * TILES + tl.arange(0, TILES)
    start = tl.load(indptr + request)
    length = tl.load(lengths + request)
    out_base = tl.load(tileptr + request)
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


def _validate_layout(
    offsets_count: int,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles: int,
) -> None:
    """Check the CSR metadata values; every kernel address is bounded by them."""
    boundaries = indptr.tolist()
    segment_lengths = lengths.tolist()
    output_offsets = tileptr.tolist()
    requests = len(segment_lengths)
    if boundaries[0] != 0 or boundaries[-1] != offsets_count:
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
        if -(-length // tile_size) > max_tiles:
            raise ValueError("max_tiles_per_seq is smaller than the request length requires")


def token_offset_tile_flags(
    offsets: torch.Tensor,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles_per_seq: int,
) -> torch.Tensor:
    """Flag the tiles that are complete, aligned and consecutive in ``offsets``.

    Request ``r`` owns ``offsets[indptr[r]:indptr[r + 1]]`` and uses its first
    ``lengths[r]`` entries; ``tileptr`` is the dense output pointer
    ``[0, K, 2K, ..., R*K]``. Tile ``t`` of request ``r`` is flagged when
    ``(t + 1) * tile_size`` entries are available, its first offset is a
    multiple of ``tile_size`` and every following offset is the previous one
    plus one. Incomplete tiles and unused output positions stay zero.

    The result is a fresh contiguous ``uint8`` ``[R * K]`` tensor. ``offsets``
    values are only compared and never used as addresses, so they are not
    scanned here; callers must pass non-negative offsets.
    """
    if type(tile_size) is not int or not 1 <= tile_size <= _MAX_TILE_SIZE:
        raise ValueError(f"tile_size must be an int in [1, {_MAX_TILE_SIZE}]")
    if type(max_tiles_per_seq) is not int or not 1 <= max_tiles_per_seq <= _INT32_MAX:
        raise ValueError("max_tiles_per_seq must be a positive int")
    inputs = (offsets, indptr, lengths, tileptr)
    for tensor in inputs:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("offsets, indptr, lengths and tileptr must be tensors")
        if tensor.dtype != torch.int32:
            raise TypeError("offsets, indptr, lengths and tileptr must be int32")
        if tensor.device.type != "npu":
            raise ValueError("offsets, indptr, lengths and tileptr must be on NPU")
        if not tensor.is_contiguous():
            raise ValueError("offsets, indptr, lengths and tileptr must be contiguous")
        if tensor.dim() != 1:
            raise ValueError("offsets, indptr, lengths and tileptr must be 1-D")
        if tensor.device != offsets.device:
            raise ValueError("offsets, indptr, lengths and tileptr must be on the same device")
    if offsets.numel() > _INT32_MAX:
        raise ValueError("offsets must not exceed INT32_MAX elements")
    requests = lengths.numel()
    if indptr.numel() != requests + 1 or tileptr.numel() != requests + 1:
        raise ValueError("indptr and tileptr must have R + 1 entries")
    if requests * max_tiles_per_seq > _INT32_MAX:
        raise ValueError("output must not exceed INT32_MAX elements")
    # Keeps (tile + 1) * tile_size exact inside the kernel.
    if max_tiles_per_seq * tile_size > _INT32_MAX:
        raise ValueError("max_tiles_per_seq * tile_size must fit in INT32")
    _validate_layout(offsets.numel(), indptr, lengths, tileptr, tile_size, max_tiles_per_seq)
    output = torch.empty(requests * max_tiles_per_seq, dtype=torch.uint8, device=offsets.device)
    if requests == 0:
        return output
    if offsets.numel() == 0:
        # An empty offsets tensor has no storage, so no masked gather may reach it.
        return torch.zeros_like(output)
    block = triton.next_power_of_2(tile_size)
    tiles_per_program = max(1, min(_MAX_TILES_PER_PROGRAM, _TILE_BUDGET // block))
    _token_offset_tile_flag_kernel[(requests, triton.cdiv(max_tiles_per_seq, tiles_per_program))](
        offsets,
        indptr,
        lengths,
        tileptr,
        output,
        max_tiles_per_seq,
        TILE=tile_size,
        BLOCK=block,
        TILES=tiles_per_program,
    )
    return output


__all__ = ["token_offset_tile_flags"]
