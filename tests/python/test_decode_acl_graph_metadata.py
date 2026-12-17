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
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache, execution_q_cu_seq_lens
from xllm.python.model_executor.executor import ModelExecutor
from xllm.python.model_executor.forward_context import AclGraphExecutionState, get_forward_context
from xllm.python.model_executor.runners.acl_graph import AclGraphEntry, AclGraphRunner
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphPreparation, DecodeAclGraphRunner


def _metadata() -> SimpleNamespace:
    return SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        block_table=torch.tensor([[11, 0], [21, 22]], dtype=torch.int64),
        kv_seq_lens=torch.tensor([2, 5], dtype=torch.int64),
        kv_seq_lens_host_values=[2, 5],
        kv_cu_seq_lens=None,
        q_cu_seq_lens=torch.arange(3, dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 1, 2],
        paged_kv_indptr=torch.tensor([0, 3], dtype=torch.int32),
        paged_kv_indices=torch.tensor([11, 21, 22], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([1], dtype=torch.int32),
        slot_mapping=torch.tensor([1, 4], dtype=torch.int32),
        linear_state_indices=torch.tensor([0, 1], dtype=torch.int32),
    )


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> DecodeAclGraphRunner:
    backend = SimpleNamespace(
        page_size=4,
        is_mla=False,
        create_graph_block_tables=lambda *_: (),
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
    executor.layerwise_split_size = 1
    executor.decode_graph_runner = runner
    executor.inductor_runner = None
    executor.eager_runner = Mock()
    executor.requires_input_batch_metadata = False
    executor._eager_multimodal_prefill = False
    return executor


@pytest.mark.parametrize("no_padding,expected", [(False, 160), (True, 120)])
def test_no_padding_keeps_dp_ranks_on_a_shared_token_shape(
    runner: DecodeAclGraphRunner, no_padding: bool, expected: int
) -> None:
    runner.dp_size = 2
    runner.max_batch = 160
    runner.num_decode_tokens_per_req = 5
    runner.bind_layer_caches([LayerCache(None, None, conv=torch.empty(1))])
    runner._enable_decode_no_padding = no_padding
    for rank, requests in enumerate((23, 24)):
        runner.dp_rank = rank
        num_tokens = requests * 5
        metadata = _metadata()
        metadata.q_cu_seq_lens_host_values = list(range(0, num_tokens + 1, 5))
        metadata.q_cu_seq_lens = torch.arange(0, num_tokens + 1, 5, dtype=torch.int32)
        metadata.dp_execution_token_counts = (115, 120)
        metadata.block_table = torch.zeros((requests, 2), dtype=torch.int32)
        metadata.kv_seq_lens = torch.full((requests,), 5, dtype=torch.int32)
        metadata.kv_seq_lens_host_values = [5] * requests
        metadata.slot_mapping = torch.arange(num_tokens, dtype=torch.int32)
        metadata.linear_state_indices = torch.arange(requests, dtype=torch.int32)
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
        metadata.q_cu_seq_lens = torch.arange(rows + 1, dtype=torch.int32)
        metadata.slot_mapping = torch.arange(rows, dtype=torch.int32)
        metadata.linear_state_indices = torch.arange(rows, dtype=torch.int32)
        preparation = runner.prepare_execution(input_ids, metadata)
        assert preparation is not None
        key = runner.warmup(input_ids, input_ids, metadata, preparation=preparation)
        output = runner.execute(input_ids, input_ids, metadata, graph_key=key, preparation=preparation)
        entry = runner._graphs[key]
        assert entry.batch_size == rows
        assert entry.static_input_ids.numel() == rows
        assert output.shape == (rows, 2)

    assert runner._capture.call_count == 2
    assert len(runner._graphs) == 2


def test_mirrored_graph_addresses_keep_entry_owned_storage_and_clear_stale_pages(
    runner: DecodeAclGraphRunner,
) -> None:
    runner.attention_backend.shared_kv_layout = SimpleNamespace(bank_bytes=384, full_read_padding_row=6)
    metadata = _metadata()
    metadata.shared_full_block_table = torch.tensor([[16, 6], [24, 32]], dtype=torch.int32)
    metadata.shared_full_slot_mapping = torch.tensor([65, 98], dtype=torch.int32)
    metadata.shared_full_read_padding_page = 6
    input_ids = torch.arange(2, dtype=torch.int32)
    first = runner._allocate_entry(
        input_ids,
        DecodeAclGraphPreparation(
            metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
        ),
    )
    second = runner._allocate_entry(
        input_ids,
        DecodeAclGraphPreparation(
            metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
        ),
    )
    table = first.static_metadata.shared_full_block_table
    slots = first.static_metadata.shared_full_slot_mapping
    pointers = table.data_ptr(), slots.data_ptr()
    assert table.data_ptr() != second.static_metadata.shared_full_block_table.data_ptr()
    assert slots.data_ptr() != second.static_metadata.shared_full_slot_mapping.data_ptr()

    runner._fill_entry(first, input_ids, input_ids, metadata, None, decode_metadata=runner._decode_metadata(metadata))
    assert table.tolist() == [[16, 6, 6], [24, 32, 6], [6, 6, 6], [6, 6, 6]]
    assert slots.tolist() == [65, 98, -1, -1]
    metadata.block_table = metadata.block_table[:, :1].contiguous()
    metadata.kv_seq_lens = torch.tensor([2, 3], dtype=torch.int64)
    metadata.kv_seq_lens_host_values = [2, 3]
    metadata.shared_full_block_table = torch.tensor([[40], [48]], dtype=torch.int32)
    metadata.shared_full_slot_mapping = torch.tensor([161, 194], dtype=torch.int32)
    runner._fill_entry(first, input_ids, input_ids, metadata, None, decode_metadata=runner._decode_metadata(metadata))
    assert table.tolist() == [[40, 6, 6], [48, 6, 6], [6, 6, 6], [6, 6, 6]]
    assert slots.tolist() == [161, 194, -1, -1]
    assert pointers == (table.data_ptr(), slots.data_ptr())
    assert second.static_metadata.shared_full_block_table.eq(6).all()
    assert second.static_metadata.shared_full_slot_mapping.eq(-1).all()


def test_mirrored_graph_dummy_has_explicit_finite_addresses_and_real_batch_requires_native_fields(
    runner: DecodeAclGraphRunner,
) -> None:
    runner.attention_backend.shared_kv_layout = SimpleNamespace(bank_bytes=384, full_read_padding_row=6)
    metadata = _metadata()
    input_ids = torch.arange(2, dtype=torch.int32)
    entry = runner._allocate_entry(
        input_ids,
        DecodeAclGraphPreparation(
            metadata, 4, padded_num_requests=4, decode_metadata=runner._decode_metadata(metadata)
        ),
    )
    with pytest.raises(ValueError, match="native final"):
        runner._fill_entry(
            entry, input_ids, input_ids, metadata, None, decode_metadata=runner._decode_metadata(metadata)
        )
    metadata.q_cu_seq_lens_host_values = [0]
    runner._fill_entry(entry, input_ids, input_ids, metadata, None, decode_metadata=runner._decode_metadata(metadata))
    assert entry.static_metadata.shared_full_block_table.eq(6).all()
    assert entry.static_metadata.shared_full_slot_mapping.eq(-1).all()


def test_draft_graph_ignores_target_final_addresses_without_shared_layout(runner: DecodeAclGraphRunner) -> None:
    metadata = _metadata()
    metadata.shared_full_block_table = torch.tensor([[16], [24]], dtype=torch.int32)
    metadata.shared_full_slot_mapping = torch.tensor([65, 98], dtype=torch.int32)
    input_ids = torch.arange(2, dtype=torch.int32)
    entry = runner._allocate_entry(
        input_ids,
        DecodeAclGraphPreparation(
            metadata, 2, padded_num_requests=2, decode_metadata=runner._decode_metadata(metadata)
        ),
    )
    runner._fill_entry(entry, input_ids, input_ids, metadata, None, decode_metadata=runner._decode_metadata(metadata))
    assert entry.static_metadata.shared_full_block_table is None
    assert entry.static_metadata.shared_full_slot_mapping is None


@pytest.mark.parametrize("no_padding", [False, True])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_capture_preserves_live_checkpoints_on_success_and_failure(
    runner: DecodeAclGraphRunner, no_padding: bool, capture_fails: bool
) -> None:
    from xllm.python.attention.backend import LayerCache

    runner._enable_decode_no_padding = no_padding
    indices = torch.tensor([1, 3], dtype=torch.int64)
    conv = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    ssm = torch.arange(80, dtype=torch.float32).reshape(20, 2, 2)
    original_conv, original_ssm = conv.clone(), ssm.clone()
    runner.bind_layer_caches([LayerCache(None, None, conv=conv, ssm=ssm)])
    metadata = _metadata()
    metadata.linear_state_indices = indices
    metadata.has_initial_state = torch.ones_like(indices, dtype=torch.bool)

    def capture(entry: AclGraphEntry) -> None:
        capture_indices = entry.static_metadata.linear_state_indices.long()
        assert not capture_indices.any()
        conv.index_fill_(0, capture_indices, -1)
        checkpoints = (capture_indices[:, None] * 5 + torch.arange(5)).reshape(-1)
        ssm.index_fill_(0, checkpoints, -2)
        if capture_fails:
            raise RuntimeError("capture failed")

    runner._capture.side_effect = capture
    expected = pytest.raises(RuntimeError, match="capture failed") if capture_fails else nullcontext()
    with expected:
        runner.warmup(torch.arange(2, dtype=torch.int32), torch.arange(2, dtype=torch.int32), metadata)

    torch.testing.assert_close(conv[1:], original_conv[1:])
    torch.testing.assert_close(ssm[5:], original_ssm[5:])
    torch.testing.assert_close(metadata.linear_state_indices, indices)
    assert metadata.has_initial_state.all()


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


@pytest.mark.parametrize("granularity", [0, 1])
def test_metadata_is_decoded_once_for_new_and_cached_graph_steps(
    runner: DecodeAclGraphRunner, granularity: int
) -> None:
    runner.attention_backend.graph_token_capacity_granularity = granularity
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    positions = torch.tensor([1, 4], dtype=torch.int32)
    metadata = _metadata()
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        for step in range(2):
            preparation = runner.prepare_execution(input_ids, metadata)
            assert preparation is not None
            graph_key = runner.warmup(input_ids, positions, metadata, preparation=preparation)
            output = runner.execute(input_ids, positions, metadata, graph_key=graph_key, preparation=preparation)
            entry = runner._graphs[graph_key]

            assert entry.static_metadata.dsa_graph_token_capacity == (5 + step if granularity else 0)
            assert output.shape == (2, 2)
            assert decode.call_count == step + 1
            torch.testing.assert_close(entry.static_metadata.block_table[:, :2], metadata.block_table.to(torch.int32))
            assert entry.static_metadata.kv_seq_lens_host_values == metadata.kv_seq_lens_host_values
            assert preparation.decode_metadata is not None
            assert preparation.decode_metadata.kv_seq_lens.tolist() == [2 + step, 5 + step]

            # Reuse the same metadata object with new values on the next step.
            metadata.block_table.add_(1)
            metadata.kv_seq_lens.add_(1)
            metadata.kv_seq_lens_host_values[:] = metadata.kv_seq_lens.tolist()

    assert runner._capture.call_count == (2 if granularity else 1)
    assert sum(entry.graph.replay.call_count for entry in runner._graphs.values()) == 2


def test_executor_decodes_metadata_once_per_step_with_new_and_cached_graphs(
    runner: DecodeAclGraphRunner, executor: ModelExecutor
) -> None:
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    positions = torch.tensor([1, 4], dtype=torch.int32)
    metadata = _metadata()
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        for step in range(2):
            output = executor.execute(input_ids, positions, metadata)

            assert output.shape == (2, 2)
            assert decode.call_count == step + 1
            assert len(runner._graphs) == 1
            entry = next(iter(runner._graphs.values()))
            assert entry.static_metadata.kv_seq_lens_host_values == [2 + step, 5 + step]
            torch.testing.assert_close(entry.static_metadata.block_table[:, :2], metadata.block_table.to(torch.int32))
            metadata.block_table.add_(1)
            metadata.kv_seq_lens.add_(1)
            metadata.kv_seq_lens_host_values[:] = metadata.kv_seq_lens.tolist()

    runner._capture.assert_called_once()
    assert entry.graph.replay.call_count == 2
    executor.eager_runner.execute.assert_not_called()


def test_executor_uses_eager_when_decode_admission_returns_none(
    runner: DecodeAclGraphRunner, executor: ModelExecutor
) -> None:
    runner.max_batch = 1
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        output = executor.execute(input_ids, input_ids, metadata)

    decode.assert_not_called()
    executor.eager_runner.execute.assert_called_once_with(
        input_ids, input_ids, metadata, None, None, None, eplb=None, input_batch=None
    )
    assert output is executor.eager_runner.execute.return_value
    runner._capture.assert_not_called()
    assert not runner._graphs


def test_executor_preserves_mtp_inputs_and_owned_outputs_with_metadata_reuse(
    runner: DecodeAclGraphRunner, executor: ModelExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    def capture(entry: AclGraphEntry) -> None:
        entry.static_output = (
            torch.empty_like(entry.static_input_embedding),
            None,
            torch.empty_like(entry.static_mtp_topk_indices),
        )

        def replay() -> None:
            entry.static_output[0].copy_(entry.static_input_embedding)
            entry.static_output[2].copy_(entry.static_mtp_topk_indices)

        entry.graph = Mock(replay=Mock(side_effect=replay))

    monkeypatch.setattr(runner, "_capture", Mock(side_effect=capture))
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    input_embedding = torch.arange(4, dtype=torch.float32).view(2, 2)
    topk = torch.arange(6, dtype=torch.int32).view(2, 1, 3)
    expected_hidden = input_embedding.clone()
    expected_topk = topk.clone()
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        first = executor.execute(input_ids, input_ids, metadata, input_embedding, mtp_topk_indices=topk)
        assert decode.call_count == 1
        input_embedding.add_(10)
        topk.add_(20)
        metadata.kv_seq_lens.add_(1)
        metadata.kv_seq_lens_host_values[:] = metadata.kv_seq_lens.tolist()
        second = executor.execute(input_ids, input_ids, metadata, input_embedding, mtp_topk_indices=topk)
        assert decode.call_count == 2

    torch.testing.assert_close(first[0], expected_hidden)
    torch.testing.assert_close(first[2], expected_topk)
    assert first[1] is None
    torch.testing.assert_close(second[0], input_embedding)
    torch.testing.assert_close(second[2], topk)
    assert second[1] is None
    runner._capture.assert_called_once()
    entry = next(iter(runner._graphs.values()))
    assert entry.graph.replay.call_count == 2
    executor.eager_runner.execute.assert_not_called()


def test_direct_runner_calls_decode_current_metadata_without_retained_state(runner: DecodeAclGraphRunner) -> None:
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        assert runner.prepare_execution(input_ids, metadata) is not None
        graph_key = runner.warmup(input_ids, input_ids, metadata)
        entry = runner._graphs[graph_key]
        decode.reset_mock()

        metadata.block_table.add_(10)
        metadata.kv_seq_lens.add_(1)
        metadata.kv_seq_lens_host_values[:] = [3, 6]
        runner.execute(input_ids, input_ids, metadata, graph_key=graph_key)

        decode.assert_called_once_with(metadata)
        torch.testing.assert_close(entry.static_metadata.block_table[:, :2], metadata.block_table.to(torch.int32))
        assert entry.static_metadata.kv_seq_lens_host_values == [3, 6]


def test_new_step_still_validates_metadata_after_successful_replay(runner: DecodeAclGraphRunner) -> None:
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    preparation = runner.prepare_execution(input_ids, metadata)
    assert preparation is not None
    graph_key = runner.warmup(input_ids, input_ids, metadata, preparation=preparation)
    runner.execute(input_ids, input_ids, metadata, graph_key=graph_key, preparation=preparation)

    metadata.kv_seq_lens_host_values = [2]
    assert runner.prepare_execution(input_ids, metadata) is None
    runner._graphs[graph_key].graph.replay.assert_called_once()


def test_admission_keeps_unsupported_and_invalid_input_order(runner: DecodeAclGraphRunner) -> None:
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    metadata.block_table = None
    with patch.object(runner, "_decode_metadata", wraps=runner._decode_metadata) as decode:
        assert runner.prepare_execution(input_ids.view(1, 2), metadata) is None
        metadata.is_prefill = True
        assert runner.prepare_execution(input_ids, metadata) is None
        metadata.is_prefill = False
        with pytest.raises(ValueError, match="one leading row per decode token"):
            runner.prepare_execution(input_ids, metadata, mtp_topk_indices=torch.zeros(1, 2))
        decode.assert_not_called()
        assert runner.prepare_execution(input_ids, metadata) is None
        decode.assert_called_once_with(metadata)


def test_metadata_reuse_keeps_dp_admission_errors(runner: DecodeAclGraphRunner) -> None:
    runner.dp_size = 2
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    with pytest.raises(RuntimeError, match="requires valid dp_execution_token_counts"):
        runner.prepare_execution(input_ids, metadata)

    metadata.dp_execution_token_counts = (2, 2)
    metadata.dp_is_decode = (1, 0)
    assert runner.prepare_execution(input_ids, metadata) is None
    metadata.dp_is_decode = (1, 1)
    metadata.dp_execution_token_counts = (3, 2)
    with pytest.raises(RuntimeError, match="does not match the local input"):
        runner.prepare_execution(input_ids, metadata)

    metadata.dp_execution_token_counts = (2, 2)
    metadata.kv_seq_lens_host_values = [2]
    with pytest.raises(RuntimeError, match="one host KV length per request"):
        runner.prepare_execution(input_ids, metadata)


def test_metadata_reuse_preserves_dp_capture_and_replay_coordination(
    runner: DecodeAclGraphRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.dp_size = 2
    input_ids = torch.tensor([10, 20], dtype=torch.int32)
    metadata = _metadata()
    metadata.dp_execution_token_counts = (2, 2)
    metadata.dp_is_decode = (1, 1)
    monkeypatch.setattr("xllm.python.model_executor.runners.decode_acl_graph.dist.is_initialized", lambda: True)
    gather = Mock(side_effect=lambda tensor, **_: torch.cat((tensor, tensor)))
    reduce = Mock(side_effect=lambda tensor, **_: tensor.mul_(2))
    monkeypatch.setattr("xllm.python.distributed.all_gather", gather)
    monkeypatch.setattr("xllm.python.distributed.all_reduce_", reduce)

    for _ in range(2):
        preparation = runner.prepare_execution(input_ids, metadata)
        assert preparation is not None
        graph_key = runner.warmup(input_ids, input_ids, metadata, preparation=preparation)
        runner.execute(input_ids, input_ids, metadata, graph_key=graph_key, preparation=preparation)

    runner._capture.assert_called_once()
    assert gather.call_count == 2
    assert reduce.call_count == 4


@pytest.mark.parametrize(("runner", "query_width"), [(4, 1), (16, 4)], indirect=["runner"])
def test_uniform_decode_replays_with_request_aligned_kv_pages(runner: DecodeAclGraphRunner, query_width: int) -> None:
    runner.num_decode_tokens_per_req = query_width
    for requests in (3, 4, 3):
        tokens = torch.arange(requests * query_width, dtype=torch.int32)
        metadata = _metadata()
        metadata.q_cu_seq_lens_host_values = list(range(0, requests * query_width + 1, query_width))
        metadata.slot_mapping = tokens
        metadata.linear_state_indices = torch.arange(requests, dtype=torch.int32)
        metadata.block_table = torch.full((requests, 1), 11, dtype=torch.int32)
        metadata.kv_seq_lens = torch.full((requests,), query_width + 1, dtype=torch.int32)
        metadata.kv_seq_lens_host_values = [query_width + 1] * requests
        graph_key = runner.warmup(tokens, tokens, metadata)
        runner.execute(tokens, tokens, metadata, graph_key=graph_key)
        static = runner._graphs[graph_key].static_metadata
        assert static.block_table.shape[0] == 4
        assert static.kv_seq_lens.numel() == 4
        if query_width > 1:
            assert static.q_cu_seq_lens.tolist() == list(range(0, 4 * query_width + 1, query_width))
    runner._capture.assert_called_once()


@pytest.mark.parametrize("dp_rank", [0, 1])
@pytest.mark.parametrize("query_width", [1, 2, 3, 5])
def test_executor_reuses_non_causal_graph_with_fresh_preparation_and_rejects_changed_layout(
    runner: DecodeAclGraphRunner, executor: ModelExecutor, dp_rank: int, query_width: int
) -> None:
    backend = SimpleNamespace(
        page_size=4,
        is_mla=False,
        prepare_metadata=lambda metadata, **_kwargs: SimpleNamespace(
            actual_seq_q=list(execution_q_cu_seq_lens(metadata)[1:]), query_ends=None
        ),
    )
    block_runner = DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=8 * query_width,
        max_model_len=16,
        dp_size=2,
        dp_rank=dp_rank,
    )
    # Share only the fixture's simulated device capture boundary; allocation,
    # filling, admission and executor dispatch use the real implementations.
    block_runner._stream = runner._stream
    block_runner._capture = runner._capture
    block_runner._prepare_attention = runner._prepare_attention
    executor.decode_graph_runner = block_runner
    metadata = _metadata()
    metadata.is_causal = False
    metadata.q_cu_seq_lens = torch.tensor([0, query_width, 2 * query_width], dtype=torch.int32)
    metadata.q_cu_seq_lens_host_values = [0, query_width, 2 * query_width]
    metadata.slot_mapping = torch.arange(2 * query_width, dtype=torch.int32)
    metadata.block_table = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.int32)
    metadata.kv_seq_lens = torch.tensor([query_width + 1, query_width + 4], dtype=torch.int32)
    metadata.kv_seq_lens_host_values = metadata.kv_seq_lens.tolist()
    metadata.paged_kv_indptr = None
    metadata.paged_kv_indices = None
    metadata.paged_kv_last_page_len = None
    metadata.dp_execution_token_counts = tuple(count * query_width for count in ((2, 3) if dp_rank == 0 else (3, 2)))
    metadata.dp_is_decode = (1, 1)
    tokens = torch.arange(2 * query_width, dtype=torch.int32)

    with patch.object(block_runner, "prepare_execution", wraps=block_runner.prepare_execution) as prepare:
        for step in range(2):
            output = executor.execute(tokens, tokens, metadata)
            assert output.shape == (2 * query_width, 2)
            assert prepare.call_count == step + 1
            entry = next(iter(block_runner._graphs.values()))
            assert entry.batch_size == 4 * query_width
            assert entry.static_metadata.graph_q_cu_seq_lens_host_values == range(0, 4 * query_width + 1, query_width)
            assert entry.static_metadata.slot_mapping.tolist() == list(range(2 * query_width)) + [-1] * (
                2 * query_width
            )
            assert entry.static_metadata.kv_seq_lens.tolist() == [
                query_width + 1 + step,
                query_width + 4 + step,
                query_width,
                query_width,
            ]
            for row, length in enumerate(metadata.kv_seq_lens_host_values):
                pages = (length + 3) // 4
                table = entry.static_metadata.block_table[row]
                torch.testing.assert_close(table[:pages], metadata.block_table[row, :pages])
                assert table[pages:].count_nonzero().item() == 0
            metadata.block_table.add_(10)
            metadata.kv_seq_lens.add_(1)
            metadata.kv_seq_lens_host_values[:] = metadata.kv_seq_lens.tolist()

        metadata.q_cu_seq_lens_host_values[-1] += 1
        assert executor.execute(tokens, tokens, metadata) is executor.eager_runner.execute.return_value
        assert prepare.call_count == 3

    block_runner._capture.assert_called_once()
    assert entry.graph.replay.call_count == 2
    executor.eager_runner.execute.assert_called_once()


@pytest.mark.parametrize("failure_stage", ["_fill_entry", "_prepare_attention", "_capture"])
def test_causal_preparation_failure_does_not_publish_graph(runner: DecodeAclGraphRunner, failure_stage: str) -> None:
    tokens = torch.arange(2, dtype=torch.int32)
    metadata = _metadata()
    with (
        patch.object(runner, failure_stage, side_effect=RuntimeError("preparation failed")),
        pytest.raises(RuntimeError, match="preparation failed"),
    ):
        runner.warmup(tokens, tokens, metadata)
    assert not runner._graphs


@pytest.mark.parametrize("query_width", [1, 2])
def test_causal_and_non_causal_graph_buffer_ownership(
    runner: DecodeAclGraphRunner, executor: ModelExecutor, query_width: int
) -> None:
    runner.num_decode_tokens_per_req = 4
    runner.attention_backend.prepare_metadata = lambda metadata, **_kwargs: SimpleNamespace(
        actual_seq_q=metadata.q_cu_seq_lens_host_values[1:],
        actual_seq_kv=list(metadata.kv_seq_lens_host_values),
        query_ends=metadata.q_cu_seq_lens_host_values[1:],
    )
    tokens = torch.arange(2, dtype=torch.int32)
    token_metadata = _metadata()
    sequences = tokens.numel() // query_width
    request_metadata = _metadata()
    request_metadata.is_causal = False
    request_metadata.q_cu_seq_lens = torch.arange(sequences + 1, dtype=torch.int32) * query_width
    request_metadata.q_cu_seq_lens_host_values = list(range(0, (sequences + 1) * query_width, query_width))
    request_metadata.block_table = torch.full((sequences, 2), 11, dtype=torch.int32)
    request_metadata.kv_seq_lens = torch.full((sequences,), 5, dtype=torch.int32)
    request_metadata.kv_seq_lens_host_values = [5] * sequences
    request_metadata.paged_kv_indptr = None
    request_metadata.paged_kv_indices = None
    request_metadata.paged_kv_last_page_len = None
    entries = {}
    for metadata in (token_metadata, request_metadata, token_metadata, request_metadata):
        output = executor.execute(tokens, tokens, metadata)
        preparation = runner.prepare_execution(tokens, metadata)
        assert preparation is not None
        owns_request_buffers = metadata is request_metadata
        assert (preparation.decode_metadata is None) == owns_request_buffers
        entry = next(
            entry
            for entry in runner._graphs.values()
            if (entry.execution_state.serial_buffers is None) == owns_request_buffers
        )
        entries[not owns_request_buffers] = entry
        assert (entry.execution_state.serial_buffers is None) == owns_request_buffers
        assert (output.data_ptr() == entry.static_output.data_ptr()) == owns_request_buffers
    assert runner._capture.call_count == 2
    token_entry = entries[True]
    request_entry = entries[False]
    assert token_entry.static_input_ids.data_ptr() != request_entry.static_input_ids.data_ptr()
    assert token_entry.static_metadata.block_table.shape[0] == 2
    assert request_entry.static_metadata.block_table.shape[0] == sequences
    executor.eager_runner.execute.assert_not_called()
