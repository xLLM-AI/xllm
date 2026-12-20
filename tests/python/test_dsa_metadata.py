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

"""Unit tests for the Python DSA metadata builder.

Validates the faithful port of ``DSAMetadataBuilder`` (core/layers/common/
dsa_metadata_builder.cpp) against the cache-spec and slot-expansion rules the
C++ implementation enforces. These tests are pure Python: they do not load the
compiled NPU operators, so they run anywhere.
"""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.dsa_metadata import (
    DSA_CACHE_SLIDING_WINDOW,
    DSA_CACHE_TOKEN,
    READ_TABLE_LAYOUT_RING,
    DsaMetadataBuilder,
    build_cache_specs,
    build_deepseek_v41_cache_config,
    last_ring_writes,
)


@pytest.mark.parametrize("enable_graph", [False, True])
@pytest.mark.parametrize("ratios", [[128, 128, 4], [4, 128, 128]])
def test_v4_uses_exported_history_tables(enable_graph: bool, ratios: list[int]) -> None:
    builder = DsaMetadataBuilder(*build_cache_specs(ratios, block_size=128, n_layers=3))
    dsa = builder.build(
        multi_block_tables=[torch.tensor([[block]], dtype=torch.int32) for block in (10, 41, 3)],
        kv_seq_lens=[128],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([127], dtype=torch.int64),
        enable_graph=enable_graph,
    )

    for layer, ratio in enumerate(ratios):
        if ratio == 128:
            assert dsa.block_tables[layer][0].tolist() == [[3]]
            assert dsa.slot_mappings[layer][0].tolist() == [3 * 128]
    c4 = ratios.index(4)
    for cache in (0, 1, 7):
        assert dsa.block_tables[c4][cache].tolist() == [[41]]
        assert dsa.slot_mappings[c4][cache].tolist() == [41 * 128 + 31]
    assert dsa.slot_mappings[c4][2].tolist() == [10 * 128 + 127]


@pytest.mark.parametrize("ratio", [4, 128])
def test_single_history_table_follows_swa(ratio: int) -> None:
    caches, groups = build_cache_specs([0, ratio, ratio], block_size=64, n_layers=3)
    assert [(group.cache_type, group.ratio, group.block_size) for group in groups] == [
        (DSA_CACHE_SLIDING_WINDOW, 1, 64),
        (DSA_CACHE_TOKEN, ratio, 64),
    ]
    assert caches[1][0].group_id == 1


def test_unused_ratio_does_not_create_a_history_table() -> None:
    caches, groups = build_cache_specs([128, 128, 4], block_size=128, n_layers=2)
    assert [group.ratio for group in groups] == [1, 128]
    assert caches[0][0].group_id == 1


def test_reject_missing_history_table() -> None:
    with pytest.raises(ValueError, match="C128"):
        build_cache_specs([128], block_size=128, n_layers=1, history_ratios=[4])


def test_build_cache_specs_does_not_silently_accept_unknown_ratio() -> None:
    with pytest.raises(ValueError, match="unsupported DeepSeek-V4 compression ratio"):
        build_cache_specs([2], 128, 1)


@pytest.mark.parametrize("history_ratios", [[128, 4], [4, 4], [2]])
def test_v4_rejects_invalid_exported_history_tables(history_ratios: list[int]) -> None:
    with pytest.raises(ValueError, match="DeepSeek-V4 history table order"):
        build_cache_specs([4], block_size=128, n_layers=1, history_ratios=history_ratios)


@pytest.mark.parametrize("history_ratios", [[1], [1, 1, 2], [2, 1]])
def test_v41_rejects_invalid_exported_history_tables(history_ratios: list[int]) -> None:
    with pytest.raises(ValueError, match="DeepSeek-V4.1 history tables"):
        build_deepseek_v41_cache_config([2, 1], [0, 1], 128, 2, history_ratios=history_ratios)


def test_v41_rejects_unsupported_source_ratio() -> None:
    with pytest.raises(ValueError, match="kv source layer 0"):
        build_deepseek_v41_cache_config([4], [0], 128, 1)


@pytest.mark.parametrize("ratio", [1, 2])
def test_v41_single_history_table_supplies_key_and_index(ratio: int) -> None:
    config = build_deepseek_v41_cache_config([0, ratio], [1], 128, 2, history_ratios=[ratio])
    builder = DsaMetadataBuilder(*config, read_table_layout=READ_TABLE_LAYOUT_RING)
    dsa = builder.build(
        multi_block_tables=[torch.tensor([[block]], dtype=torch.int32) for block in (10, 41)],
        kv_seq_lens=[128],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([127], dtype=torch.int64),
    )

    for cache in (0, 1):
        assert dsa.slot_mappings[1][cache].tolist() == [41 * 128 + 128 // ratio - 1]
    assert dsa.slot_mappings[1][2].tolist() == [10 * 128 + 127]


def test_v41_uses_exported_history_and_decoder_window_tables() -> None:
    config = build_deepseek_v41_cache_config(
        compress_ratios=[2, 4, 1],
        kv_source_layer_ids=[2, 0],
        sliding_window=128,
        n_layers=3,
        decoder_swa_start_layer=2,
        history_ratios=[1, 2],
    )
    builder = DsaMetadataBuilder(*config, read_table_layout=READ_TABLE_LAYOUT_RING)
    dsa = builder.build(
        multi_block_tables=[torch.tensor([[block]], dtype=torch.int32) for block in (10, 41, 3, 7)],
        kv_seq_lens=[128],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([127], dtype=torch.int64),
    )

    assert dsa.slot_mappings[0][0].tolist() == [3 * 128 + 63]
    assert dsa.slot_mappings[1][0].tolist() == [10 * 128 + 127]
    assert dsa.slot_mappings[2][0].tolist() == [41 * 128 + 127]
    assert dsa.slot_mappings[2][2].tolist() == [7 * 128 + 127]


def _make_builder() -> DsaMetadataBuilder:
    return DsaMetadataBuilder(*build_cache_specs([0, 4, 128, 4], 128, 4))


def test_build_seq_lengths_and_start_pos() -> None:
    """start_pos = kv_len - q_len per sequence."""
    builder = _make_builder()
    # batch=2, decode (q_len=1 each).
    dsa = builder.build(
        multi_block_tables=[],
        kv_seq_lens=[6, 8],
        q_cu_seq_lens=[0, 1, 3],
        positions=torch.tensor([5, 6, 7], dtype=torch.int64),
        max_seq_len=32,
    )
    assert dsa.seq_lens.tolist() == [6, 8]
    assert dsa.start_pos.tolist() == [5, 6]
    assert dsa.actual_seq_lengths_query.tolist() == [0, 1, 3]
    assert dsa.kv_cu_seq_lens.tolist() == [0, 6, 14]
    assert dsa.max_seq_len == 32


def test_build_token_group_slot_committed_rows() -> None:
    """Decode writes the current SWA token and one shared TOKEN4 row."""
    builder = _make_builder()
    swa_bt = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32)
    token4_bt = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt],
        kv_seq_lens=[8],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([7], dtype=torch.int64),
    )
    assert dsa.slot_mappings[0][0].tolist() == [10 * 128 + 7]
    assert dsa.slot_mappings[1][0].tolist() == [20 * 128 + 1]
    # TOKEN4 caches 0/1/7 and SWA caches 2/3 share their group storage.
    assert dsa.slot_mappings[1][0].data_ptr() == dsa.slot_mappings[1][1].data_ptr()
    assert dsa.slot_mappings[1][0].data_ptr() == dsa.slot_mappings[1][7].data_ptr()
    assert dsa.slot_mappings[1][2].data_ptr() == dsa.slot_mappings[1][3].data_ptr()


def test_build_token_group_slot_empty_between_boundaries() -> None:
    """Eager decode uses an actual empty tensor when no row is committed."""
    builder = _make_builder()
    swa_bt = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32)
    token4_bt = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt],
        kv_seq_lens=[129],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([128], dtype=torch.int64),
    )

    assert dsa.slot_mappings[1][0].numel() == 0


def test_build_swa_group_uses_scheduler_resolved_slots_for_verify() -> None:
    builder = _make_builder()
    swa_bt = torch.tensor([[10], [11]], dtype=torch.int32)
    token4_bt = torch.tensor([[20], [21]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt],
        kv_seq_lens=[8, 8],
        q_cu_seq_lens=[0, 2, 4],
        positions=torch.tensor([6, 7, 6, 7], dtype=torch.int64),
        new_cache_slots=[301, 302, 401, 402],
    )

    assert dsa.slot_mappings[0][0].tolist() == [301, 302, 401, 402]


def test_build_graph_compressed_rope_positions() -> None:
    builder = _make_builder()
    dsa = builder.build(
        multi_block_tables=[],
        kv_seq_lens=[257],
        q_cu_seq_lens=[0, 6],
        positions=torch.arange(251, 257, dtype=torch.int64),
        enable_graph=True,
    )

    assert dsa.compressed_positions[4].tolist() == [248, 252]
    assert dsa.compressed_positions[128].tolist() == [128]


@pytest.mark.parametrize(
    "graph_cols,expected",
    [
        (0, [[-1, -1, 8, 9], [-1, 11, 10, -1]]),
        (5, [[8, 9, 8, 9, 8], [10, 11, 10, 11, 10]]),
    ],
)
def test_swa_read_table_uses_semantic_width_for_each_request(graph_cols: int, expected: list[list[int]]) -> None:
    cache_config = build_cache_specs([1], 128, 1)
    builder = (
        DsaMetadataBuilder(*cache_config, read_table_layout=READ_TABLE_LAYOUT_RING)
        if graph_cols
        else DsaMetadataBuilder(*cache_config)
    )
    dsa = builder.build(
        multi_block_tables=[torch.tensor([[8, 9], [10, 11]], dtype=torch.int32)],
        kv_seq_lens=[385, 257],
        q_cu_seq_lens=[0, 1, 2],
        positions=torch.arange(2),
        enable_graph=graph_cols > 0,
        graph_block_table_capacity_cols=graph_cols,
    )
    assert dsa.block_tables[0][0].tolist() == expected


def test_empty_batch_preserves_cpp_zero_length_buffers() -> None:
    builder = _make_builder()
    dsa = builder.build(
        multi_block_tables=[],
        kv_seq_lens=[],
        q_cu_seq_lens=[0],
        positions=torch.empty(0, dtype=torch.int64),
    )

    assert dsa.actual_seq_lengths_query.tolist() == [0]
    assert dsa.kv_cu_seq_lens.tolist() == [0]
    assert dsa.max_seq_len == 0
    assert not dsa.compressed_positions


def test_build_c128_slot_at_compression_boundary() -> None:
    builder = _make_builder()
    swa_bt = torch.tensor([[10, 11]], dtype=torch.int32)
    token4_bt = torch.tensor([[20, 21]], dtype=torch.int32)
    token128_bt = torch.tensor([[30, 31]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt, token128_bt],
        kv_seq_lens=[128],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([127], dtype=torch.int64),
    )

    # Layer 2 uses TOKEN(128) for cache 0. The first compressed row is offset 0.
    assert dsa.slot_mappings[2][0].tolist() == [30 * 128]
    assert dsa.compressed_positions[128].tolist() == [0]


def test_multi_batch_slots_are_concatenated_by_sequence() -> None:
    builder = _make_builder()
    swa_bt = torch.tensor([[10, 11], [12, 13]], dtype=torch.int32)
    token4_bt = torch.tensor([[20, 21], [22, 23]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt],
        kv_seq_lens=[4, 516],
        q_cu_seq_lens=[0, 1, 2],
        positions=torch.tensor([3, 515], dtype=torch.int64),
    )

    assert dsa.slot_mappings[0][0].tolist() == [10 * 128 + 3, 12 * 128 + 3]
    assert dsa.slot_mappings[1][0].tolist() == [20 * 128, 23 * 128]


def test_packed_manager_block_table_is_unpacked() -> None:
    builder = _make_builder()
    packed = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[packed],
        kv_seq_lens=[128],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([127], dtype=torch.int64),
    )

    assert dsa.block_tables[0][0].tolist() == [[10, -1]]
    assert dsa.block_tables[1][0].tolist() == [[20, 21]]
    assert dsa.block_tables[2][0].tolist() == [[30, 31]]


def test_graph_slots_and_block_tables_use_bucket_capacity() -> None:
    builder = _make_builder()
    swa_bt = torch.tensor([[10, 11]], dtype=torch.int32)
    token4_bt = torch.tensor([[20, 21]], dtype=torch.int32)
    dsa = builder.build(
        multi_block_tables=[swa_bt, token4_bt],
        kv_seq_lens=[8],
        q_cu_seq_lens=[0, 1],
        positions=torch.tensor([7, 0, 0, 0], dtype=torch.int64),
        enable_graph=True,
        graph_block_table_capacity_cols=4,
    )

    assert dsa.slot_mappings[1][0].tolist() == [20 * 128 + 1, -1, -1, -1]
    assert dsa.block_tables[1][0].tolist() == [[20, 21, -1, -1]]
    assert dsa.slot_mappings[0][0].tolist() == [10 * 128 + 7, -1, -1, -1]
    assert dsa.block_tables[0][0].tolist() == [[10, -1, -1, -1]]


def test_graph_rejects_block_table_larger_than_bucket_capacity() -> None:
    builder = _make_builder()
    block_table = torch.tensor([[10, 11, 12]], dtype=torch.int32)

    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        builder.build(
            multi_block_tables=[block_table],
            kv_seq_lens=[8],
            q_cu_seq_lens=[0, 1],
            positions=torch.tensor([7], dtype=torch.int64),
            enable_graph=True,
            graph_block_table_capacity_cols=2,
        )


@pytest.mark.parametrize(
    "slots, keep_rows",
    [
        ([4, 1, 4, -1, 1, 2], [4, 5, 2]),
        ([-1, -1], []),
        ([3], [0]),
        ([-1], []),
        ([], []),
        ([3, 1, 2], [1, 2, 0]),
        ([16777216, 16777217, 16777216, -1], [2, 1]),
    ],
)
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_last_ring_writes_keeps_latest_valid_rows(
    slots: list[int], keep_rows: list[int], slot_dtype: torch.dtype
) -> None:
    physical_slots = torch.tensor(slots, dtype=slot_dtype)
    values = torch.arange(len(slots) * 2).reshape(-1, 2)
    actual_slots, actual_values = last_ring_writes(physical_slots, values, slot_capacity=max(slots, default=-1) + 1)
    expected_rows = torch.tensor(keep_rows, dtype=torch.int64)
    assert actual_slots.dtype == slot_dtype
    assert torch.equal(actual_slots, physical_slots[expected_rows])
    assert torch.equal(actual_values, values[expected_rows])


@pytest.mark.parametrize(
    "preserve_padding,kv_lens,graph_capacity,new_slots,expected",
    [
        (True, [0, 1], 0, None, [-1, 256]),
        (True, [0, 1], 4, [99], [-1, 256, -1, -1]),
        (True, [1, 0], 4, [99, 100], [0, -1, -1, -1]),
        (False, [0, 1], 0, [99], [99]),
        (False, [1, 0], 4, [99, 100], [0, -1, -1, -1]),
    ],
)
def test_swa_query_padding_keeps_input_row_alignment(
    preserve_padding: bool,
    kv_lens: list[int],
    graph_capacity: int,
    new_slots: list[int] | None,
    expected: list[int],
) -> None:
    builder = DsaMetadataBuilder(*build_cache_specs([0], 128, 1), preserve_query_padding=preserve_padding)
    dsa = builder.build(
        multi_block_tables=[torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)],
        kv_seq_lens=kv_lens,
        q_cu_seq_lens=[0, 1, 2],
        positions=torch.arange(graph_capacity or 2),
        enable_graph=graph_capacity > 0,
        new_cache_slots=new_slots,
    )
    assert dsa.slot_mappings[0][0].tolist() == expected
