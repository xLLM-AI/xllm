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

"""Tests for the NPU ACL decode-graph runner."""

import os
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import AttentionBackend, LayerCache, detect_shared_kv_cache_layout
from xllm.python.attention.dsa_metadata import DSA_CACHE_SLIDING_WINDOW
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.model_executor.runners.acl_graph import (
    AclGraphEntry,
    AclGraphRunner,
    StaticGraphAttentionMetadata,
)
from xllm.python.model_executor.runners.decode_acl_graph import (
    DecodeAclGraphPreparation,
    DecodeAclGraphRunner,
)

_PAGE_SIZE = 4


def _runner(
    *,
    device: torch.device | None = None,
    max_batch: int = 8,
    max_model_len: int = 8,
    dp_size: int = 1,
    dp_rank: int = 0,
    num_speculative_tokens: int = 0,
    enable_graph_mode_decode_no_padding: bool = False,
    kv_capacity_mode: Literal["host", "device"] | None = None,
) -> DecodeAclGraphRunner:
    attention_backend = SimpleNamespace(
        page_size=_PAGE_SIZE,
        logical_page_size=_PAGE_SIZE,
        is_mla=False,
        create_graph_block_tables=lambda *_: (),
        prepare_metadata=Mock(),
    )
    return DecodeAclGraphRunner(
        nn.Identity(),
        attention_backend,
        device if device is not None else torch.device("cpu"),
        max_batch=max_batch,
        max_model_len=max_model_len,
        dp_size=dp_size,
        dp_rank=dp_rank,
        num_speculative_tokens=num_speculative_tokens,
        enable_graph_mode_decode_no_padding=enable_graph_mode_decode_no_padding,
        kv_capacity_mode=kv_capacity_mode,
    )


def _metadata(linear_state_indices: torch.Tensor, rows: int | None = None) -> SimpleNamespace:
    rows = rows or linear_state_indices.numel()
    lengths = torch.arange(1, rows + 1, dtype=torch.int32)
    pages = lengths * 10
    return SimpleNamespace(
        slot_mapping=torch.arange(rows, dtype=torch.int32),
        block_table=torch.stack((pages, torch.zeros_like(pages)), dim=1),
        kv_seq_lens=lengths,
        kv_seq_lens_host_values=lengths.tolist(),
        q_cu_seq_lens_host_values=list(range(rows + 1)),
        linear_state_indices=linear_state_indices,
    )


def _warmup(
    runner: DecodeAclGraphRunner, tokens: torch.Tensor, metadata: SimpleNamespace, *, is_graph_warmup: bool = False
) -> tuple[object, ...] | None:
    preparation = runner.prepare_execution(tokens, metadata, is_graph_warmup=is_graph_warmup)
    assert preparation is not None
    return runner._warmup(tokens, tokens, preparation, is_graph_warmup=is_graph_warmup)


def _capacity_metadata(rows: int, kv_length: int = 1, query_width: int = 1) -> SimpleNamespace:
    requests = rows // query_width
    metadata = _metadata(torch.arange(requests, dtype=torch.int32), rows=rows)
    metadata.q_cu_seq_lens_host_values = list(range(0, requests * query_width + 1, query_width))
    kv_length = max(query_width, kv_length)
    metadata.kv_seq_lens = torch.full((requests,), kv_length, dtype=torch.int32)
    metadata.kv_seq_lens_host_values = [kv_length] * requests
    table_width = (kv_length + _PAGE_SIZE - 1) // _PAGE_SIZE
    metadata.block_table = torch.ones(requests, table_width, dtype=torch.int32)
    return metadata


def test_dp_rejects_ragged_queries_before_graph_collectives() -> None:
    runner = _runner(dp_size=2, num_speculative_tokens=1)
    metadata = _capacity_metadata(3)
    metadata.q_cu_seq_lens_host_values = [0, 1, 3]
    with pytest.raises(RuntimeError, match="requires uniform request widths"):
        runner.prepare_execution(torch.arange(3), metadata)


@pytest.mark.parametrize("kv_capacity_mode", ["host", "device"])
@pytest.mark.parametrize(("query_width", "length"), [(1, 1), (1, 64), (4, 64)])
def test_capacity_warmup_bounds_lengths_without_mutating_source(
    kv_capacity_mode: Literal["host", "device"], query_width: int, length: int
) -> None:
    runner = _runner(max_model_len=2048, kv_capacity_mode=kv_capacity_mode, num_speculative_tokens=query_width - 1)
    metadata = _capacity_metadata(8, length, query_width)
    tokens = torch.arange(8, dtype=torch.int32)
    assert runner.prepare_execution(tokens, metadata) is None
    captured_pages: list[int] = []

    def _capture(
        _tokens: torch.Tensor,
        _positions: torch.Tensor,
        preparation: DecodeAclGraphPreparation,
        *,
        graph_key: tuple[object, ...],
        **_: object,
    ) -> None:
        decode_metadata = preparation.decode_metadata
        assert decode_metadata is not None
        kv_capacity_pages = cast("int", graph_key[-1])
        bound = kv_capacity_pages * _PAGE_SIZE
        assert decode_metadata.kv_seq_lens.tolist() == decode_metadata.kv_seq_lens_host_values
        assert decode_metadata.kv_seq_lens_host_values == [min(length, bound)] * (8 // query_width)
        captured_pages.append(kv_capacity_pages)
        runner._graphs[graph_key] = AclGraphEntry()

    with patch.object(runner, "_prepare_graph_entry", side_effect=_capture):
        _warmup(runner, tokens, metadata, is_graph_warmup=True)
        assert runner.execute(tokens, tokens, metadata, torch.ones(8, 4)) is None
        assert captured_pages == ([4, 32, 256, 513] if kv_capacity_mode == "device" else [513])
    assert metadata.kv_seq_lens_host_values == [length] * (8 // query_width)
    assert metadata.kv_seq_lens.tolist() == metadata.kv_seq_lens_host_values


def test_failed_decode_startup_capture_does_not_admit_shape() -> None:
    runner = _runner(max_batch=4, max_model_len=512, kv_capacity_mode="device")
    tokens = torch.arange(4, dtype=torch.int32)
    metadata = _capacity_metadata(4)

    def _prepare_entry(*_args: object, graph_key: tuple[object, ...], **_: object) -> None:
        if graph_key[-1] == 32:
            raise RuntimeError("capture failed")
        runner._graphs[graph_key] = AclGraphEntry()

    with (
        patch.object(runner, "_prepare_graph_entry", side_effect=_prepare_entry),
        pytest.raises(RuntimeError, match="capture failed"),
    ):
        _warmup(runner, tokens, metadata, is_graph_warmup=True)
    assert runner._graphs
    assert runner.prepare_execution(tokens, metadata) is None


def _non_causal_metadata(block_table: torch.Tensor, query_width: int = 2) -> SimpleNamespace:
    sequence_count, block_cols = block_table.shape
    token_count = sequence_count * query_width
    return SimpleNamespace(
        is_causal=False,
        q_cu_seq_lens_host_values=list(range(0, token_count + 1, query_width)),
        block_table=block_table,
        slot_mapping=torch.arange(token_count, dtype=torch.int32),
        kv_seq_lens=torch.full((sequence_count,), block_cols * 4, dtype=torch.int32),
        kv_seq_lens_host_values=[block_cols * 4] * sequence_count,
    )


@pytest.mark.parametrize("width", [3, 5])
def test_fixed_draft_graph_uses_host_offsets_without_reading_device_lengths(width: int) -> None:
    backend = SimpleNamespace(logical_page_size=_PAGE_SIZE, is_mla=False)
    backend.private_swa_window = True
    backend.group_infos = (SimpleNamespace(cache_type=DSA_CACHE_SLIDING_WINDOW),)
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=2 * width,
        max_model_len=16,
        num_speculative_tokens=width,
    )
    table = torch.tensor([[2, 3], [5, 7]], dtype=torch.int32)
    metadata = _non_causal_metadata(table, width)
    metadata.block_table = None
    metadata.slot_mapping = None
    # A window-only draft may receive the target's complete table tuple.
    metadata.multi_block_tables = (table, torch.full_like(table, -1), table + 10)
    # A meta tensor has a shape but cannot service item() or tolist().
    metadata.q_cu_seq_lens = torch.empty(3, dtype=torch.int32, device="meta")
    tokens = torch.arange(2 * width, dtype=torch.int32)

    metadata.q_cu_seq_lens_host_values = [0, width - 1, 2 * width]
    assert runner.prepare_execution(tokens, metadata) is None
    metadata.q_cu_seq_lens_host_values = [0, width, 2 * width]
    preparation = runner.prepare_execution(tokens, metadata)
    assert preparation is not None
    assert preparation.padded_batch_size == tokens.numel()
    assert runner.prepare_execution(tokens[:-1], metadata) is None
    entry = runner._allocate_entry(tokens, preparation)
    runner._fill_entry(entry, tokens, tokens, preparation)
    assert entry.static_metadata.block_table.tolist() == [[2, 3, 0, 0], [5, 7, 0, 0]]
    # Reuse the same graph when committed history wraps the two-column ring.
    metadata.kv_seq_lens_host_values = [16, 8]
    metadata.kv_seq_lens[0] = 16
    entry.static_metadata.block_table.fill_(-1)
    runner._fill_entry(entry, tokens, tokens, preparation)
    history_pages = (16 - width + 3) // 4
    assert entry.static_metadata.block_table[0, :history_pages].tolist() == [2, 3, 2, 3][:history_pages]
    assert entry.static_metadata.q_cu_seq_lens.tolist() == [0, width, 2 * width]

    idle = _non_causal_metadata(torch.zeros(1, 1, dtype=torch.int32), query_width=1)
    idle.q_cu_seq_lens_host_values = [0]
    idle.kv_seq_lens_host_values = [1]
    idle.kv_seq_lens.fill_(1)
    block = tokens[:width]
    preparation = runner.prepare_execution(block, idle)
    assert preparation is not None
    idle_entry = runner._allocate_entry(block, preparation)
    runner._fill_entry(idle_entry, block, block, preparation)
    torch.testing.assert_close(idle_entry.static_metadata.kv_seq_lens, torch.zeros(1, dtype=torch.int32))


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_block_draft_dp_prewarm_keeps_collectives_aligned_for_unequal_capacities(dp_rank: int) -> None:
    runner = _runner(max_batch=2, max_model_len=16384, dp_size=2, dp_rank=dp_rank)
    runner.attention_backend.logical_page_size = 128
    metadata = _non_causal_metadata(torch.zeros(1, 128, dtype=torch.int32))
    length = 8193 if dp_rank == 0 else 2
    metadata.kv_seq_lens.fill_(length)
    metadata.kv_seq_lens_host_values = [length]
    metadata.dp_execution_token_counts = (2, 2)
    metadata.dp_sequence_counts = (1, 1)
    tokens = torch.arange(2, dtype=torch.int32)
    captured = []

    def presence(count: torch.Tensor, *, group_name: str) -> None:
        assert group_name == "dp"
        count.mul_(2)

    def prepare(*_args: object, graph_key: tuple[object, ...], **_: object) -> None:
        assert graph_key not in runner._graphs
        captured.append(graph_key)
        runner._graphs[graph_key] = object()

    with (
        patch("xllm.python.model_executor.runners.decode_acl_graph.dist.is_initialized", return_value=True),
        patch(
            "xllm.python.distributed.all_gather",
            side_effect=[torch.tensor([1, 1])] * 3 + [torch.tensor([2, 1])] * 3,
        ) as gather,
        patch("xllm.python.distributed.all_reduce_", side_effect=presence) as reduce,
        patch.object(runner, "_prepare_graph_entry", side_effect=prepare),
    ):
        key = _warmup(runner, tokens, metadata, is_graph_warmup=True)
        assert _warmup(runner, tokens, metadata) == key
        reduce.side_effect = None
        assert _warmup(runner, tokens, metadata) == key
    assert captured.pop() == key
    assert gather.call_count == reduce.call_count == 6
    assert [key[2] for key in captured] == [128, 64, 32, 128 if dp_rank == 0 else 32]
    assert [key[-1] for key in captured] == [(1, 1)] * 3 + [(2, 1)]
    assert key == captured[-1]


def test_windowed_block_draft_reuses_one_source_capacity_across_contexts() -> None:
    backend = Mock(spec=NpuPagedAttentionBackend, logical_page_size=128, is_mla=False, sliding_window=2048)
    runner = DecodeAclGraphRunner(
        nn.Identity(), cast("AttentionBackend", backend), torch.device("cpu"), max_batch=2, max_model_len=65537
    )
    tokens = torch.arange(2, dtype=torch.int32)

    def prepare_entry(*_args: object, graph_key: tuple[object, ...], **_: object) -> None:
        runner._graphs[graph_key] = object()

    with patch.object(runner, "_prepare_graph_entry", side_effect=prepare_entry) as prepare:
        for length in (16, 4097, 16385, 32769, 65537, 16):
            columns = (length + 127) // 128
            metadata = _non_causal_metadata(torch.zeros(1, columns, dtype=torch.int32))
            metadata.kv_seq_lens_host_values[:] = [length]
            metadata.kv_seq_lens.fill_(length)
            key = _warmup(runner, tokens, metadata, is_graph_warmup=True)
            assert key[2] == 513
    assert prepare.call_count == 1


@pytest.mark.parametrize("same_stream", [False, True])
def test_taskless_metadata_fill_waits_only_when_stream_changes(same_stream: bool) -> None:
    runner = _runner()
    runner._stream = Mock()
    previous = Mock(npu_stream=1)
    current = Mock(npu_stream=1 if same_stream else 2)
    runner._taskless_replay_stream = previous
    metadata = _metadata(torch.zeros(1, dtype=torch.int32))
    input_ids = torch.zeros(1, dtype=torch.int32)
    preparation = runner.prepare_execution(input_ids, metadata)
    assert preparation is not None
    key = runner._resolve_graph_key(preparation)
    entry = SimpleNamespace(static_metadata=metadata, eplb=None)
    runner._graphs[key] = entry

    def fill_entry(*_args: object, **_kwargs: object) -> None:
        if same_stream:
            current.wait_stream.assert_not_called()
        else:
            current.wait_stream.assert_called_once_with(previous)

    with (
        patch.object(torch.npu, "current_stream", return_value=current),
        patch.object(runner, "_prepare_attention"),
        patch.object(runner, "_fill_entry", side_effect=fill_entry),
    ):
        assert runner._prepare_graph_entry(input_ids, input_ids, preparation, graph_key=key) is entry


def test_device_length_graph_refreshes_fixed_buffers() -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    device = torch.device("npu")
    runner = _runner(device=device, max_batch=8, max_model_len=32, kv_capacity_mode="device")
    tokens = torch.arange(8, dtype=torch.int64, device=device)
    preparation = runner.prepare_execution(tokens, _capacity_metadata(8, 12), is_graph_warmup=True)
    assert preparation is not None
    entry = runner._allocate_entry(tokens, preparation)
    static = entry.static_metadata
    pointers = (entry.static_input_ids.data_ptr(), entry.static_positions.data_ptr(), static.kv_seq_lens.data_ptr())

    for step, rows in enumerate((8, 3, 1, 8)):
        metadata = _capacity_metadata(rows, 12 + step)
        for name in ("slot_mapping", "kv_seq_lens", "linear_state_indices", "block_table"):
            setattr(metadata, name, getattr(metadata, name).to(device))
        input_ids = tokens[:rows] + step * 10
        # The destination copy casts strided int64 positions directly to int32.
        position_storage = torch.arange(rows * 2, dtype=torch.int64, device=device) + step
        positions = position_storage[::2]
        preparation = runner.prepare_execution(input_ids, metadata, is_graph_warmup=True)
        assert preparation is not None
        runner._fill_entry(entry, input_ids, positions, preparation)

        assert entry.static_input_ids.tolist() == input_ids.tolist() + [0] * (8 - rows)
        assert entry.static_positions.tolist() == positions.tolist() + [0] * (8 - rows)
        assert static.slot_mapping.tolist() == list(range(rows)) + [-1] * (8 - rows)
        assert static.kv_seq_lens.tolist() == [12 + step] * rows + [1] * (8 - rows)
        assert pointers == (
            entry.static_input_ids.data_ptr(),
            entry.static_positions.data_ptr(),
            static.kv_seq_lens.data_ptr(),
        )


def test_decode_graph_replay_clears_stale_page_table_tail() -> None:
    runner = _runner(max_batch=4, max_model_len=32, kv_capacity_mode="device")
    input_ids = torch.arange(4, dtype=torch.int32)

    def _metadata_for(block_table: torch.Tensor) -> SimpleNamespace:
        rows, columns = block_table.shape
        metadata = _metadata(torch.arange(rows, dtype=torch.int32))
        metadata.block_table = block_table
        metadata.kv_seq_lens.fill_(columns * runner.attention_backend.page_size)
        metadata.kv_seq_lens_host_values = metadata.kv_seq_lens.tolist()
        return metadata

    first_metadata = _metadata_for(torch.arange(10, 22, dtype=torch.int32).reshape(4, 3))
    second_metadata = _metadata_for(torch.tensor([[30], [40], [50]], dtype=torch.int32))
    first = runner.prepare_execution(input_ids, first_metadata, is_graph_warmup=True)
    second = runner.prepare_execution(input_ids[:3], second_metadata, is_graph_warmup=True)
    assert first is not None and second is not None
    graph_key = runner._resolve_graph_key(first)
    assert graph_key == runner._resolve_graph_key(second)
    assert graph_key[-1] == 4

    entry = runner._allocate_entry(input_ids, first)
    static_table = entry.static_metadata.block_table
    table_ptr = static_table.data_ptr()
    with patch(
        "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata",
        create=True,
    ):
        runner._fill_entry(entry, input_ids, input_ids, first)
        assert static_table.tolist() == [[10, 11, 12, 0], [13, 14, 15, 0], [16, 17, 18, 0], [19, 20, 21, 0]]

        runner._fill_entry(entry, input_ids[:3], input_ids[:3], second)

    assert entry.static_metadata.block_table.data_ptr() == table_ptr
    assert static_table.tolist() == [[30, 0, 0, 0], [40, 0, 0, 0], [50, 0, 0, 0], [0, 0, 0, 0]]


def test_accepted_counts_refresh_in_stable_graph_buffer() -> None:
    runner = _runner(dp_size=2, num_speculative_tokens=1)
    runner._has_linear_cache = True
    input_ids = torch.arange(4, dtype=torch.int32)
    metadata = _capacity_metadata(4, query_width=2)
    metadata.linear_state_indices = torch.tensor([1, 2], dtype=torch.int32)
    metadata.dp_execution_token_counts = (4, 8)
    metadata.num_accepted_tokens = torch.tensor([1, 2], dtype=torch.int32)
    metadata.num_accepted_tokens_host_values = (1, 2)
    preparation = runner.prepare_execution(input_ids, metadata)
    assert preparation is not None
    entry = runner._allocate_entry(input_ids, preparation)
    counts = entry.static_metadata.num_accepted_tokens
    assert counts is not None
    with patch(
        "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata",
        create=True,
    ) as update:
        metadata.num_accepted_tokens = torch.ones(3, dtype=torch.int32)
        with pytest.raises(ValueError, match="sequence-scoped"):
            runner._fill_entry(entry, input_ids, input_ids, preparation)
        update.assert_not_called()
        metadata.num_accepted_tokens = torch.tensor([1, 2], dtype=torch.int32)
        runner._fill_entry(entry, input_ids, input_ids, preparation)
        assert counts.tolist() == [1, 2, 1, 1]
        metadata.num_accepted_tokens = torch.tensor([2, 1], dtype=torch.int32)
        metadata.num_accepted_tokens_host_values = (2, 1)
        runner._fill_entry(entry, input_ids, input_ids, preparation)
        assert counts.tolist() == [2, 1, 1, 1]
        metadata.num_accepted_tokens = None
        metadata.num_accepted_tokens_host_values = ()
        runner._fill_entry(entry, input_ids, input_ids, preparation)
    assert entry.static_metadata.num_accepted_tokens is counts
    assert counts.tolist() == [1, 1, 1, 1]
    assert entry.static_metadata.linear_state_indices.tolist() == [1, 2, 0, 0]
    assert entry.static_metadata.q_cu_seq_lens.tolist() == [0, 2, 4, 6, 8]


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_ids", [(1,), (0,) * 64, (2, 0, 2, 1, 0), tuple(range(64))])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_capture_preserves_gdn_live_checkpoints(
    index_dtype: torch.dtype, state_ids: tuple[int, ...], capture_fails: bool
) -> None:
    runner = _runner(max_batch=max(8, len(state_ids)), max_model_len=64)
    indices = torch.tensor(state_ids, dtype=index_dtype)
    slots = max(3, max(state_ids) + 1)
    conv = torch.arange(slots * 20, dtype=torch.float32).reshape(slots, 10, 2)
    ssm = torch.arange(slots * 32, dtype=torch.float32).reshape(slots * 8, 1, 2, 2)
    original_conv, original_ssm = conv.clone(), ssm.clone()
    runner.bind_layer_caches([LayerCache(key=None, value=None, conv=conv, ssm=ssm)])
    runner.attention_backend.prepare = Mock()
    runner.attention_backend.prepare_graph_replay = Mock()
    metadata = _metadata(indices)
    input_ids = torch.arange(indices.numel(), dtype=torch.int32)

    def capture(entry: AclGraphEntry) -> None:
        selected = entry.static_metadata.linear_state_indices.long()
        checkpoints = (selected[:, None] * 8 + torch.arange(8)).reshape(-1)
        conv.index_fill_(0, selected, -1)
        ssm.index_fill_(0, checkpoints, -1)
        if capture_fails:
            raise RuntimeError("capture failed")

    with (
        patch.object(AclGraphRunner, "_capture", side_effect=capture),
        patch.object(torch.npu, "current_stream", return_value=Mock()),
        patch.object(torch.npu, "Stream", return_value=Mock()),
        patch(
            "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata",
            create=True,
        ),
    ):
        failure = pytest.raises(RuntimeError, match="capture failed") if capture_fails else nullcontext()
        with failure:
            _warmup(runner, input_ids, metadata)

    torch.testing.assert_close(conv[1:], original_conv[1:])
    torch.testing.assert_close(ssm[8:], original_ssm[8:])
    torch.testing.assert_close(metadata.linear_state_indices, torch.tensor(state_ids, dtype=index_dtype))


@pytest.mark.parametrize("capture_fails", [False, True])
def test_shared_capture_only_writes_reserved_physical_scratch(capture_fails: bool) -> None:
    runner = _runner(num_speculative_tokens=1)
    arena = torch.ones(8 * 1024, dtype=torch.uint8)
    key = arena.view(torch.bfloat16)[: 57 * 64].reshape(57, 1, 1, 64)
    value = arena[128:].view(torch.bfloat16)[: 57 * 64].reshape(57, 1, 1, 64)
    conv = arena.view(torch.bfloat16)[: 29 * 128].reshape(29, 1, 1, 128)
    ssm = arena[256:].view(torch.float32)[: 58 * 32].reshape(58, 1, 1, 32)
    caches = [
        LayerCache(key=key, value=value),
        LayerCache(key=None, value=None, conv=conv, ssm=ssm, linear_state_slots=torch.arange(8, dtype=torch.int32)),
    ]
    layout = detect_shared_kv_cache_layout(caches)
    assert layout is not None
    runner.attention_backend.shared_kv_layout = layout
    runner.bind_layer_caches(caches)
    runner.attention_backend.prepare = Mock()
    runner.attention_backend.prepare_graph_replay = Mock()
    indices = torch.tensor([1, 2], dtype=torch.int32)
    metadata = _metadata(indices)
    input_ids = torch.arange(2, dtype=torch.int32)
    live_pages = arena[layout.slot_bytes :].clone()

    def capture(entry: AclGraphEntry) -> None:
        selected = entry.static_metadata.linear_state_indices
        conv_rows = layout.linear_state_indices(selected, role="conv").long()
        ssm_rows = layout.linear_state_indices(selected, role="ssm").long()
        checkpoints = ssm_rows[:, None] + torch.arange(layout.checkpoint_stride)
        conv.index_fill_(0, conv_rows, -1)
        ssm.index_fill_(0, checkpoints.reshape(-1), -1)
        if capture_fails:
            raise RuntimeError("capture failed")

    with (
        patch.object(AclGraphRunner, "_capture", side_effect=capture),
        patch.object(torch.npu, "current_stream", return_value=Mock()),
        patch.object(torch.npu, "Stream", return_value=Mock()),
        patch(
            "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata",
            create=True,
        ),
    ):
        failure = pytest.raises(RuntimeError, match="capture failed") if capture_fails else nullcontext()
        with failure:
            _warmup(runner, input_ids, metadata)

    torch.testing.assert_close(arena[layout.slot_bytes :], live_pages)
    torch.testing.assert_close(metadata.linear_state_indices, indices)

    verify = _capacity_metadata(4, query_width=2)
    tokens = torch.arange(4, dtype=torch.int32)
    assert runner.prepare_execution(tokens, verify) is None
    runner.execution_metadata_builders = (Mock(decode_graph_checkpoint_stride=layout.checkpoint_stride),)
    runner.bind_layer_caches(caches)
    assert runner.prepare_execution(tokens, verify) is not None


@pytest.mark.parametrize(
    ("width", "is_mla"),
    [(width, False) for width in (1, 2, 3, 4, 9, 17)] + [(3, True)],
)
@pytest.mark.parametrize("no_padding", [False, True])
@pytest.mark.parametrize("device_kind", ["cpu", "npu"])
def test_capture_preserves_live_state_until_first_replay(
    width: int,
    is_mla: bool,
    no_padding: bool,
    device_kind: str,
    request: pytest.FixtureRequest,
) -> None:
    if device_kind == "npu":
        device_name = os.getenv("XLLM_KDA_TEST_NPU_DEVICE")
        if not device_name:
            pytest.skip("NPU device not configured")
        pytest.importorskip("torch_npu")
        device = torch.device(device_name)
        previous_device = torch.npu.current_device()
        request.addfinalizer(lambda: torch.npu.set_device(previous_device))
        torch.npu.set_device(device)
    else:
        device = torch.device("cpu")
    runner = _runner(
        device=device,
        max_batch=max(8, 2 * width),
        max_model_len=max(8, 2 * width),
        num_speculative_tokens=width - 1,
        enable_graph_mode_decode_no_padding=no_padding,
    )
    runner.attention_backend.is_mla = is_mla
    slots = torch.tensor([1, 3], dtype=torch.int32)
    rows = slots.numel() * width

    class NativeMetadata(SimpleNamespace):
        def __copy__(self) -> None:
            raise TypeError("native metadata views cannot be copied")

    metadata = NativeMetadata(**vars(_capacity_metadata(rows, query_width=width)))
    metadata.linear_state_indices = slots
    page_size = runner.attention_backend.page_size
    block_cols = (rows + page_size - 1) // page_size
    metadata.block_table = torch.arange(1, slots.numel() * block_cols + 1, dtype=torch.int32).reshape(
        slots.numel(), block_cols
    )
    metadata.num_accepted_tokens = torch.tensor([width, 1], dtype=torch.int32) if width > 1 else None
    metadata.num_accepted_tokens_host_values = (width, 1) if width > 1 else ()
    for name, value in vars(metadata).items():
        if isinstance(value, torch.Tensor) and not name.endswith("_host"):
            setattr(metadata, name, value.to(device))
    conv = torch.arange(8, dtype=torch.float32, device=device).reshape(8, 1)
    ssm = torch.arange(8 * width, dtype=torch.float32, device=device).reshape(8 * width, 1)
    original_conv, original_ssm = conv.clone(), ssm.clone()
    runner.bind_layer_caches([LayerCache(key=None, value=None, conv=conv, ssm=ssm)])
    output = torch.empty(rows, 1, device=device)
    prepared: list[StaticGraphAttentionMetadata] = []
    pointers: list[int] = []

    def prepare(static: StaticGraphAttentionMetadata, **_: object) -> None:
        prepared.append(static)
        pointers.append(static.linear_state_indices.data_ptr())

    def advance() -> torch.Tensor:
        static = prepared[-1]
        indices = static.linear_state_indices.long()
        checkpoints = indices[:, None] * width + torch.arange(width, device=device)
        accepted = static.num_accepted_tokens
        columns = accepted.long() - 1 if accepted is not None else torch.zeros_like(indices)
        values = ssm[checkpoints[torch.arange(indices.numel(), device=device), columns]].flatten() + 1
        conv.index_copy_(0, indices, conv[indices] + 1)
        ssm.index_copy_(0, checkpoints.flatten().long(), values.repeat_interleave(width).view(-1, 1))
        output.copy_(values[: slots.numel()].repeat_interleave(width).view(-1, 1))
        return output

    def capture(entry: AclGraphEntry) -> None:
        assert not entry.static_metadata.linear_state_indices.any()
        for _ in range(3):
            advance()
        torch.testing.assert_close(conv[1:], original_conv[1:])
        torch.testing.assert_close(ssm[width:], original_ssm[width:])
        entry.static_output = output
        entry.graph_tasks = []
        entry.graph = Mock()
        entry.graph.replay.side_effect = advance

    runner.attention_backend.prepare = prepare
    runner.attention_backend.prepare_graph_replay = prepare
    input_ids = torch.arange(rows, dtype=torch.int32, device=device)
    with ExitStack() as stack:
        if device_kind == "cpu":
            stack.enter_context(patch.object(AclGraphRunner, "_capture", side_effect=capture))
            stack.enter_context(patch.object(torch.npu, "current_stream", return_value=Mock()))
            stack.enter_context(patch.object(torch.npu, "stream", side_effect=lambda _: nullcontext()))
            stack.enter_context(patch.object(torch.npu, "Stream", return_value=Mock()))
            stack.enter_context(
                patch(
                    "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata",
                    create=True,
                )
            )
        else:
            stack.enter_context(patch.object(runner, "_forward_static", side_effect=lambda _: advance()))
        result = runner.execute(input_ids, input_ids, metadata)
    slots = slots.to(device)
    columns = torch.tensor([width - 1, 0], device=device)
    expected = original_ssm[slots.long() * width + columns].flatten() + 1
    torch.testing.assert_close(result.flatten(), expected.repeat_interleave(width))
    torch.testing.assert_close(conv[slots.long()], original_conv[slots.long()] + 1)
    checkpoints = slots.long()[:, None] * width + torch.arange(width, device=device)
    torch.testing.assert_close(ssm[checkpoints].squeeze(-1), expected[:, None].expand_as(checkpoints))
    assert len(set(pointers)) == 1
    torch.testing.assert_close(metadata.linear_state_indices, slots)
    if width > 1:
        assert metadata.num_accepted_tokens.tolist() == [width, 1]


@pytest.mark.parametrize(
    "capacity,peer_rows,padded_rows",
    [(8, 5, 8), (8, 8, 8), (7, 5, 7), (8, 9, None)],
    ids=["peer-bucket", "at-capacity", "partial-bucket", "over-capacity"],
)
def test_dp_empty_rank_uses_group_wide_acl_graph_bucket(capacity: int, peer_rows: int, padded_rows: int | None) -> None:
    runner = _runner(max_batch=capacity, dp_size=2, dp_rank=1)
    metadata = _metadata(torch.zeros(1, dtype=torch.int32))
    metadata.dp_execution_token_counts = (peer_rows, 1)
    metadata.dp_sequence_counts = (peer_rows, 0)
    metadata.q_cu_seq_lens_host_values = [0]
    input_ids = torch.zeros(1, dtype=torch.int32)
    preparation = runner.prepare_execution(input_ids, metadata)

    assert (None if preparation is None else preparation.padded_batch_size) == padded_rows


def test_dp_graph_variant_ids_distinguish_mtp_input_signatures() -> None:
    runner = _runner(dp_size=2)
    ids = torch.ones(1, dtype=torch.int32)
    topk = torch.ones((1, 1, 4), dtype=torch.int32)
    metadata = _metadata(ids)
    metadata.dp_execution_token_counts = (1, 2)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("xllm.python.distributed.all_gather") as gather,
        patch("xllm.python.distributed.all_reduce_"),
    ):
        keys = []
        for indices, variants in ((None, (1, 7)), (topk, (2, 11)), (topk[..., :2], (3, 11)), (None, (1, 13))):
            gather.return_value = torch.tensor(variants, dtype=torch.int32)
            preparation = runner.prepare_execution(ids, metadata, mtp_topk_indices=indices)
            assert preparation is not None
            keys.append(runner._resolve_graph_key(preparation))
        assert keys[0][:-1] == keys[3][:-1]
        assert keys[0] != keys[3]
    assert [int(call.args[0].item()) for call in gather.call_args_list] == [1, 2, 3, 1]


def test_loaded_mc2_window_bounds_request_graph_on_all_dp_ranks() -> None:
    runner = _runner(max_batch=64, dp_size=2)
    small_rank = _non_causal_metadata(torch.ones(1, 2, dtype=torch.int32), query_width=5)
    small_rank.dp_sequence_counts = [1, 5]
    small_rank.dp_execution_token_counts = [5, 25]
    tokens = torch.arange(5)
    for limit, admitted in ((40, True), (39, False)):
        runner.model.graph_capture_token_limit = limit
        runner.bind_layer_caches([])
        assert (runner.prepare_execution(tokens, small_rank) is not None) is admitted


@pytest.mark.parametrize("cache_slot", ["conv", "ssm"])
@pytest.mark.parametrize("invalid_field", ["has_initial_state", "linear_state_indices"])
def test_hybrid_mla_rejects_mismatched_recurrent_metadata(cache_slot: str, invalid_field: str) -> None:
    runner = _runner()
    runner.attention_backend.is_mla = True
    runner.bind_layer_caches([LayerCache(torch.zeros(1), torch.zeros(1), **{cache_slot: torch.zeros(1)})])
    metadata = _metadata(torch.arange(4, dtype=torch.int32))
    setattr(metadata, invalid_field, torch.zeros(1, dtype=torch.int32))

    assert runner.prepare_execution(torch.arange(4, dtype=torch.int32), metadata) is None


def test_full_kv_graph_rejects_visual_embeddings() -> None:
    runner = _runner()
    runner.attention_backend.uses_full_kv_graph_tables = True
    tokens = torch.zeros(1, dtype=torch.long)
    metadata = _metadata(tokens)
    assert runner.prepare_execution(tokens, metadata) is not None
    assert runner.prepare_execution(tokens, metadata, input_embedding=torch.ones(1, 8)) is None
