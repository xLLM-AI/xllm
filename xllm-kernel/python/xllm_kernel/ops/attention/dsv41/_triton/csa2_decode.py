# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Build CSA2 decode metadata and publish compressed rows on Ascend A3."""

import torch
import triton
import triton.language as tl


@triton.jit
def _target_group_slots(
    row, pos, active, valid, table, output, STRIDE: tl.constexpr, BLOCK: tl.constexpr, RATIO: tl.constexpr
):
    # Compressed caches commit the final member of a group. A decoder SWA
    # group uses ratio one and indexes its own table at the original position.
    index = ((pos + 1) >> RATIO) - 1
    column = tl.maximum(index, 0) >> BLOCK
    block = tl.load(table + row * STRIDE + column, valid & active, -1)
    slot = (block << BLOCK) + (index & ((1 << BLOCK) - 1))
    committed = active & (block > 0) & (((pos + 1) & ((1 << RATIO) - 1)) == 0)
    tl.store(output + row, tl.where(committed, slot, -1), valid)


@triton.jit
def _target_slots_kernel(
    positions,
    swa_table,
    kv_lengths,
    table1,
    table2,
    table3,
    out0,
    out1,
    out2,
    out3,
    out_lengths,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    SWA_STRIDE: tl.constexpr,
    SWA_BLOCK: tl.constexpr,
    S1: tl.constexpr,
    B1: tl.constexpr,
    R1: tl.constexpr,
    S2: tl.constexpr,
    B2: tl.constexpr,
    R2: tl.constexpr,
    S3: tl.constexpr,
    B3: tl.constexpr,
    R3: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = row < ROWS
    length = tl.load(kv_lengths + row, valid, 0)
    pos = tl.load(positions + row, valid, 0).to(tl.int32)
    block = tl.load(swa_table + row * SWA_STRIDE + (pos >> SWA_BLOCK), valid, 0)
    active = block > 0
    original = (block << SWA_BLOCK) + (pos & ((1 << SWA_BLOCK) - 1))
    tl.store(out_lengths + row, tl.where(active, length, 0), valid)
    tl.store(out0 + row, tl.where(active, original, -1), valid)
    if GROUPS > 1:
        _target_group_slots(row, pos, active, valid, table1, out1, S1, B1, R1)
    if GROUPS > 2:
        _target_group_slots(row, pos, active, valid, table2, out2, S2, B2, R2)
    if GROUPS > 3:
        _target_group_slots(row, pos, active, valid, table3, out3, S3, B3, R3)


def target_slots(
    positions: torch.Tensor,
    kv_lengths: torch.Tensor,
    tables: list[torch.Tensor],
    blocks: tuple[int, ...],
    ratios: tuple[int, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    lengths = torch.empty_like(kv_lengths, dtype=torch.int32)
    slots = tuple(torch.empty_like(kv_lengths, dtype=torch.int32) for _ in tables)
    rows = positions.numel()
    if rows:
        # Triton Ascend takes each device pointer as a separate argument.
        groups = tuple(range(1, len(tables))) + (0,) * (4 - len(tables))
        _target_slots_kernel[(triton.cdiv(rows, 64),)](
            positions,
            tables[0],
            kv_lengths,
            *(tables[g] for g in groups),
            slots[0],
            *(slots[g] for g in groups),
            lengths,
            rows,
            len(tables),
            tables[0].stride(0),
            blocks[0],
            *(v for g in groups for v in (tables[g].stride(0), blocks[g], ratios[g])),
            64,
        )
    return lengths, slots


@triton.jit
def _store_cache_pair_kernel(
    slots,
    first,
    second,
    first_cache,
    second_cache,
    FIRST_WIDTH: tl.constexpr,
    SECOND_WIDTH: tl.constexpr,
    FIRST_STRIDE: tl.constexpr,
    SECOND_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot >= 0:
        col = tl.arange(0, FIRST_WIDTH)
        values = tl.load(first + row * FIRST_STRIDE + col)
        tl.store(first_cache + slot.to(tl.int64) * FIRST_WIDTH + col, values)
        if SECOND_WIDTH == 1:
            value = tl.load(second + row * SECOND_STRIDE)
            tl.store(second_cache + slot, value)
        else:
            col2 = tl.arange(0, SECOND_WIDTH)
            values2 = tl.load(second + row * SECOND_STRIDE + col2)
            tl.store(second_cache + slot.to(tl.int64) * SECOND_WIDTH + col2, values2)


def store_cache_pair(
    slots: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_cache: torch.Tensor,
    second_cache: torch.Tensor,
) -> None:
    a = first.view(slots.numel(), -1)
    b = second.view(slots.numel(), -1)
    _store_cache_pair_kernel[(slots.numel(),)](
        slots,
        a,
        b,
        first_cache,
        second_cache,
        a.size(1),
        b.size(1),
        a.stride(0),
        b.stride(0),
    )


@triton.jit(do_not_specialize=["num_rows"])
def _c2_metadata_kernel(
    lengths,
    slots,
    table,
    rows,
    starts,
    owners,
    committed,
    park_slots,
    previous_rows,
    num_rows,
    ROPE_ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COLUMNS: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < num_rows
    length = tl.load(lengths + i, valid, 0).to(tl.int64)
    pos = length - 1
    group = pos >> 1
    commit = (length > 0) & ((pos & 1) == 1)
    slot = tl.load(slots + i, valid, -1)
    previous_pos = tl.maximum(pos - 1, 0)
    column = (previous_pos // BLOCK_SIZE) % COLUMNS
    block = tl.load(table + i * STRIDE + column, valid, 0).to(tl.int64)
    old_slot = tl.maximum(block, 0) * BLOCK_SIZE + previous_pos % BLOCK_SIZE

    # The preceding lane can belong to another request or another ring page.
    preceding = tl.maximum(i - 1, 0)
    prev_length = tl.load(lengths + preceding, valid, 0).to(tl.int64)
    prev_slot = tl.load(slots + preceding, valid, -1)
    fresh = commit & (i > 0) & (prev_length > 0) & (prev_length - 1 == previous_pos) & (prev_slot == old_slot)
    tl.store(rows + i, group, valid)
    tl.store(starts + i, tl.minimum(tl.maximum(group * 2, 0), ROPE_ROWS - 1), valid)
    tl.store(owners + i, i, valid)
    tl.store(committed + i, commit, valid)
    tl.store(park_slots + i, tl.where((length > 0) & ~commit, slot, -1), valid)
    tl.store(previous_rows + i, tl.where(fresh, -i, old_slot), valid)


def c2_metadata(
    lengths: torch.Tensor, slots: torch.Tensor, table: torch.Tensor, block_size: int, rope_rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = lengths.numel()
    rows = torch.empty_like(lengths, dtype=torch.int64)
    starts = torch.empty_like(rows)
    owners = torch.empty_like(rows)
    committed = torch.empty_like(lengths, dtype=torch.bool)
    park_slots = torch.empty_like(slots)
    previous_rows = torch.empty_like(lengths, dtype=torch.int32)
    _c2_metadata_kernel[(triton.cdiv(n, 64),)](
        lengths,
        slots,
        table,
        rows,
        starts,
        owners,
        committed,
        park_slots,
        previous_rows,
        n,
        rope_rows,
        block_size,
        table.size(1),
        table.stride(0),
        64,
    )
    return rows, starts, owners, committed, park_slots, previous_rows


@triton.jit(do_not_specialize=["num_rows"])
def _rope_coefficients_kernel(positions, table, cos, signed_sin, num_rows, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 64)
    pos = tl.load(positions + row, row < num_rows, 0).to(tl.int64)
    src = pos[:, None] * 64 + (lane[None, :] // 2)
    dst = row[:, None] * 64 + lane[None, :]
    c = tl.load(table + src)
    s = tl.load(table + src + 32)
    tl.store(cos + dst, c, row[:, None] < num_rows)
    tl.store(signed_sin + dst, tl.where((lane[None, :] & 1) == 0, -s, s), row[:, None] < num_rows)


def rope_coefficients(positions: torch.Tensor, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = positions.numel()
    cos = table.new_empty((rows, 64))
    signed_sin = torch.empty_like(cos)
    _rope_coefficients_kernel[(triton.cdiv(rows, 4),)](positions, table, cos, signed_sin, rows, 4)
    return cos, signed_sin
