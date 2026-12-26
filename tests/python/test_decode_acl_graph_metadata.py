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

"""Per-execution preparation and metadata reuse in ACL decode runners."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache
from xllm.python.model_executor.executor import ModelExecutor
from xllm.python.model_executor.forward_context import AclGraphExecutionState, get_forward_context
from xllm.python.model_executor.runners.acl_graph import AclGraphEntry, AclGraphRunner
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner


def _metadata() -> SimpleNamespace:
    return SimpleNamespace(
        block_table=torch.tensor([[11, 0], [21, 22]], dtype=torch.int64),
        kv_seq_lens=torch.tensor([2, 5], dtype=torch.int64),
        kv_seq_lens_host_values=[2, 5],
        q_cu_seq_lens_host_values=[0, 1, 2],
        slot_mapping=torch.tensor([1, 4], dtype=torch.int32),
    )


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> DecodeAclGraphRunner:
    backend = SimpleNamespace(
        logical_page_size=4,
        is_mla=False,
        create_graph_block_tables=lambda *_: (),
        prepare_metadata=Mock(),
    )
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=getattr(request, "param", 8),
        max_model_len=8,
    )
    runner._stream = Mock()
    if not hasattr(torch, "npu"):
        monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.npu, "current_stream", Mock(return_value=Mock()), raising=False)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext(), raising=False)
    monkeypatch.setattr(runner, "_prepare_attention", Mock())

    def capture(entry: AclGraphEntry) -> None:
        entry.graph = Mock()
        entry.static_output = torch.ones((entry.batch_size, 2))

    monkeypatch.setattr(runner, "_capture", Mock(side_effect=capture))
    monkeypatch.setattr(
        "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", Mock()
    )
    return runner


@pytest.fixture
def executor(runner: DecodeAclGraphRunner) -> ModelExecutor:
    executor = object.__new__(ModelExecutor)
    executor.model = runner.model
    executor._layer_caches = [LayerCache(None, None)]
    executor._serving_acl_graph_logged = False
    executor.decode_graph_runner = runner
    executor.inductor_runner = None
    executor.eager_runner = Mock(execution_metadata_builders=())
    return executor


@pytest.mark.parametrize("no_padding,expected", [(False, 160), (True, 120)])
def test_no_padding_keeps_dp_ranks_on_a_shared_token_shape(
    runner: DecodeAclGraphRunner, no_padding: bool, expected: int
) -> None:
    runner.dp_size = 2
    runner.max_batch = 160
    runner.num_speculative_tokens = 4
    runner._enable_decode_no_padding = no_padding
    for rank, requests in enumerate((23, 24)):
        runner.dp_rank = rank
        num_tokens = requests * 5
        metadata = _metadata()
        metadata.q_cu_seq_lens_host_values = list(range(0, num_tokens + 1, 5))
        metadata.dp_execution_token_counts = (115, 120)
        metadata.block_table = torch.zeros((requests, 2), dtype=torch.int32)
        metadata.kv_seq_lens = torch.full((requests,), 5, dtype=torch.int32)
        metadata.kv_seq_lens_host_values = [5] * requests
        metadata.slot_mapping = torch.arange(num_tokens, dtype=torch.int32)
        preparation = runner.prepare_execution(metadata.slot_mapping, metadata)
        assert preparation is not None
        assert preparation.padded_batch_size == expected


def test_no_padding_graph_entries_use_exact_rows_and_reuse_matching_shapes(runner: DecodeAclGraphRunner) -> None:
    runner._enable_decode_no_padding = True
    for rows in (3, 5, 3):
        input_ids = torch.arange(rows, dtype=torch.int32)
        metadata = _metadata()
        metadata.block_table = torch.full((rows, 2), 11, dtype=torch.int64)
        metadata.kv_seq_lens = torch.full((rows,), 2, dtype=torch.int64)
        metadata.kv_seq_lens_host_values = [2] * rows
        metadata.q_cu_seq_lens_host_values = list(range(rows + 1))
        metadata.slot_mapping = torch.arange(rows, dtype=torch.int32)
        output = runner.execute(input_ids, input_ids, metadata)
        assert output.shape == (rows, 2)

    assert runner._capture.call_count == 2


def test_mirrored_graph_addresses_keep_entry_owned_storage_and_clear_stale_pages(
    runner: DecodeAclGraphRunner,
) -> None:
    runner.attention_backend.shared_kv_layout = SimpleNamespace(bank_bytes=384, full_read_padding_row=6)
    metadata = _metadata()
    metadata.shared_full_block_table = torch.tensor([[16, 6], [24, 32]], dtype=torch.int32)
    metadata.shared_full_slot_mapping = torch.tensor([65, 98], dtype=torch.int32)
    metadata.shared_full_read_padding_page = 6
    input_ids = torch.arange(2, dtype=torch.int32)
    preparation = replace(runner.prepare_execution(input_ids, metadata), padded_batch_size=4, padded_num_requests=4)
    first = runner._allocate_entry(input_ids, preparation)
    second = runner._allocate_entry(input_ids, preparation)
    table = first.static_metadata.shared_full_block_table
    slots = first.static_metadata.shared_full_slot_mapping
    pointers = table.data_ptr(), slots.data_ptr()
    assert table.data_ptr() != second.static_metadata.shared_full_block_table.data_ptr()
    assert slots.data_ptr() != second.static_metadata.shared_full_slot_mapping.data_ptr()

    runner._fill_entry(first, input_ids, input_ids, preparation)
    assert table.tolist() == [[16, 6, 6], [24, 32, 6], [6, 6, 6], [6, 6, 6]]
    assert slots.tolist() == [65, 98, -1, -1]
    metadata.block_table = metadata.block_table[:, :1].contiguous()
    metadata.kv_seq_lens = torch.tensor([2, 3], dtype=torch.int64)
    metadata.kv_seq_lens_host_values = [2, 3]
    metadata.shared_full_block_table = torch.tensor([[40], [48]], dtype=torch.int32)
    metadata.shared_full_slot_mapping = torch.tensor([161, 194], dtype=torch.int32)
    preparation = runner.prepare_execution(input_ids, metadata)
    runner._fill_entry(first, input_ids, input_ids, preparation)
    assert table.tolist() == [[40, 6, 6], [48, 6, 6], [6, 6, 6], [6, 6, 6]]
    assert slots.tolist() == [161, 194, -1, -1]
    assert pointers == (table.data_ptr(), slots.data_ptr())
    assert second.static_metadata.shared_full_block_table.eq(6).all()
    assert second.static_metadata.shared_full_slot_mapping.eq(-1).all()

    metadata.shared_full_block_table = metadata.shared_full_slot_mapping = None
    with pytest.raises(ValueError, match="native final"):
        runner._fill_entry(first, input_ids, input_ids, preparation)
    metadata.q_cu_seq_lens_host_values = [0]
    runner._fill_entry(first, input_ids, input_ids, preparation)
    assert table.eq(6).all()
    assert slots.eq(-1).all()


@pytest.mark.parametrize("mode", ["global", "thread_local"])
def test_capture_passes_runner_error_mode_to_npu_graph(
    runner: DecodeAclGraphRunner, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    runner._capture_error_mode = mode
    entry = AclGraphEntry()
    entry.batch_size = 3
    entry.static_metadata = _metadata()
    entry.static_input_ids = torch.arange(3)
    entry.static_mtp_topk_indices = None
    entry.execution_state = AclGraphExecutionState({})

    def capture_scope(input_ids: torch.Tensor) -> nullcontext[None]:
        assert get_forward_context().attention_backend is runner.attention_backend
        assert input_ids is entry.static_input_ids
        return nullcontext()

    model_scope = Mock(side_effect=capture_scope)
    monkeypatch.setattr(runner.model, "acl_graph_capture_context", model_scope, raising=False)
    graph_context = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock(), raising=False)
    monkeypatch.setattr(torch.npu, "graph", graph_context, raising=False)
    monkeypatch.setattr(torch.npu, "synchronize", Mock(), raising=False)
    monkeypatch.setattr(runner, "_forward_static", Mock(return_value=torch.ones(3, 2)))
    with patch("xllm.python.model_executor.runners.acl_graph._get_graph_pool", return_value=(1, 2)):
        AclGraphRunner._capture(runner, entry)
    model_scope.assert_called_once_with(entry.static_input_ids)
    assert graph_context.call_args.kwargs["capture_error_mode"] == mode
    assert graph_context.call_args.kwargs["stream"] is runner._stream


@pytest.mark.parametrize(("runner", "query_width"), [(4, 1), (16, 4)], indirect=["runner"])
def test_uniform_decode_replays_with_request_aligned_kv_pages(runner: DecodeAclGraphRunner, query_width: int) -> None:
    runner.num_speculative_tokens = query_width - 1
    runner._enable_mega_moe_token_mask = True
    for requests in (3, 4, 3):
        tokens = torch.arange(requests * query_width, dtype=torch.int32)
        metadata = _metadata()
        metadata.q_cu_seq_lens_host_values = list(range(0, requests * query_width + 1, query_width))
        metadata.slot_mapping = tokens
        metadata.block_table = torch.full((requests, 1), 11, dtype=torch.int32)
        metadata.kv_seq_lens = torch.full((requests,), query_width + 1, dtype=torch.int32)
        metadata.kv_seq_lens_host_values = [query_width + 1] * requests
        runner.execute(tokens, tokens, metadata)
        static = next(iter(runner._graphs.values())).static_metadata
        assert static.mega_moe_token_mask.tolist() == [1] * tokens.numel() + [0] * ((4 - requests) * query_width)
        assert static.block_table.shape[0] == 4
        assert static.kv_seq_lens.numel() == 4
        if query_width > 1:
            assert static.q_cu_seq_lens.tolist() == list(range(0, 4 * query_width + 1, query_width))
    runner._capture.assert_called_once()


@pytest.mark.parametrize("dp_rank", [0, 1])
@pytest.mark.parametrize("query_width", [1, 2, 3, 5])
def test_executor_reuses_non_causal_graph_and_falls_back_on_changed_layout(
    runner: DecodeAclGraphRunner, executor: ModelExecutor, dp_rank: int, query_width: int
) -> None:
    runner.dp_size, runner.dp_rank = 2, dp_rank
    runner.max_batch, runner.max_model_len = 4 * query_width, 16
    metadata = _metadata()
    metadata.is_causal = False
    metadata.q_cu_seq_lens_host_values = [0, query_width, 2 * query_width]
    metadata.slot_mapping = torch.arange(2 * query_width, dtype=torch.int32)
    metadata.block_table = torch.arange(1, 65, dtype=torch.int32).view(2, 32)
    metadata.kv_seq_lens = torch.tensor([query_width + 1, query_width + 4], dtype=torch.int32)
    metadata.kv_seq_lens_host_values = metadata.kv_seq_lens.tolist()
    metadata.dp_execution_token_counts = tuple(count * query_width for count in ((2, 3) if dp_rank == 0 else (3, 2)))
    tokens = torch.arange(2 * query_width, dtype=torch.int32)

    with patch.object(executor.eager_runner, "execute", return_value=tokens):
        for _ in range(2):
            output = executor.execute(tokens, tokens, metadata)
            assert output.shape == (2 * query_width, 2)
            entry = next(iter(runner._graphs.values()))
            assert entry.static_metadata.dp_sequence_counts == (4, 4)
            assert entry.static_metadata.q_cu_seq_lens_host_values == range(0, 4 * query_width + 1, query_width)
            assert entry.static_metadata.slot_mapping.tolist() == list(range(2 * query_width)) + [-1] * (
                2 * query_width
            )
            assert entry.static_metadata.block_table.shape[1] < metadata.block_table.shape[1]
            assert entry.static_metadata.kv_seq_lens.tolist() == [
                *metadata.kv_seq_lens_host_values,
                query_width,
                query_width,
            ]
            for row, length in enumerate(metadata.kv_seq_lens_host_values):
                pages = (length + 3) // 4
                table = entry.static_metadata.block_table[row]
                torch.testing.assert_close(table[:pages], metadata.block_table[row, :pages])
                assert table[pages:].count_nonzero().item() == 0
            metadata.block_table.add_(10)
            metadata.kv_seq_lens.sub_(1)
            metadata.kv_seq_lens_host_values[:] = metadata.kv_seq_lens.tolist()

        assert executor.execute(tokens, tokens, metadata, mixed_dp=True) is tokens
        metadata.q_cu_seq_lens_host_values[-1] += 1
        assert executor.execute(tokens, tokens, metadata) is tokens

    assert entry.graph.replay.call_count == 2


@pytest.mark.parametrize("query_width", [1, 2])
def test_causal_and_non_causal_graph_buffer_ownership(
    runner: DecodeAclGraphRunner, executor: ModelExecutor, query_width: int
) -> None:
    runner.num_speculative_tokens = 3
    tokens = torch.arange(2, dtype=torch.int32)
    token_metadata = _metadata()
    sequences = tokens.numel() // query_width
    request_metadata = _metadata()
    request_metadata.is_causal = False
    request_metadata.q_cu_seq_lens_host_values = list(range(0, (sequences + 1) * query_width, query_width))
    request_metadata.block_table = torch.full((sequences, 2), 11, dtype=torch.int32)
    request_metadata.kv_seq_lens = torch.full((sequences,), 5, dtype=torch.int32)
    request_metadata.kv_seq_lens_host_values = [5] * sequences
    entries = {}
    for metadata in (token_metadata, request_metadata, token_metadata, request_metadata):
        output = executor.execute(tokens, tokens, metadata)
        owns_request_buffers = metadata is request_metadata
        entry = next(
            entry
            for entry in runner._graphs.values()
            if (entry.execution_state.serial_buffers is None) == owns_request_buffers
        )
        entries[not owns_request_buffers] = entry
        assert (output.data_ptr() == entry.static_output.data_ptr()) == owns_request_buffers
    assert runner._capture.call_count == 2
    token_entry = entries[True]
    request_entry = entries[False]
    assert token_entry.static_input_ids.data_ptr() != request_entry.static_input_ids.data_ptr()
    assert token_entry.static_metadata.block_table.shape[0] == 2
    assert request_entry.static_metadata.block_table.shape[0] == sequences
    executor.eager_runner.execute.assert_not_called()
