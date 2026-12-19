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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner


def _runner(
    dp_rank: int,
    *,
    dp_size: int = 2,
    cap: int = 32768,
    page_size: int = 128,
    num_speculative_tokens: int = 0,
) -> DecodeAclGraphRunner:
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        SimpleNamespace(page_size=page_size, is_mla=False, graph_index_history_max_kv=cap),
        torch.device("cpu"),
        max_batch=4,
        max_model_len=65536,
        dp_size=dp_size,
        dp_rank=dp_rank,
        num_speculative_tokens=num_speculative_tokens,
    )
    runner.bind_layer_caches([LayerCache(torch.empty(1), torch.empty(1), index=torch.empty(1))])
    return runner


def _metadata(global_kv_lens: tuple[int, ...], rank: int = 0, *, table_columns: int = 1) -> SimpleNamespace:
    local_kv_len = global_kv_lens[rank]
    length = local_kv_len or 1
    return SimpleNamespace(
        q_cu_seq_lens_host_values=[0, 1] if local_kv_len else [0],
        dp_execution_token_counts=(1,) * len(global_kv_lens),
        dp_sequence_counts=tuple(int(kv_len > 0) for kv_len in global_kv_lens),
        dp_global_kv_max_seq_lens=global_kv_lens,
        slot_mapping=torch.tensor([0], dtype=torch.int32),
        block_table=torch.zeros(1, table_columns, dtype=torch.int32),
        kv_seq_lens=torch.tensor([length], dtype=torch.int32),
        kv_seq_lens_host_values=[length],
    )


@pytest.mark.parametrize(
    "global_kv_lens, cap, page_size, table_columns, expected",
    [
        ((32767, 1024), 32768, 128, 256, True),
        ((1024, 32768), 32768, 128, 256, True),
        ((32769, 1024), 32768, 128, 257, False),
        ((0, 128), 128, 128, 3, True),
        ((257, 0), 256, 64, 3, False),
    ],
)
def test_history_admission_is_shared(
    global_kv_lens: tuple[int, int], cap: int, page_size: int, table_columns: int, expected: bool
) -> None:
    input_ids = torch.tensor([1], dtype=torch.int32)
    for rank in range(2):
        metadata = _metadata(global_kv_lens, rank, table_columns=table_columns)
        runner = _runner(rank, cap=cap, page_size=page_size)
        assert (runner.prepare_execution(input_ids, metadata) is not None) is expected


@pytest.mark.parametrize("global_kv_len,expected", [(253, True), (254, False)])
def test_verify_rows_count_against_the_shared_cap(global_kv_len: int, expected: bool) -> None:
    runner = _runner(0, cap=256, num_speculative_tokens=3)
    metadata = _metadata((global_kv_len, 0), table_columns=2)
    assert (runner.prepare_execution(torch.ones(1, dtype=torch.int32), metadata) is not None) is expected


def test_missing_global_history_uses_eager() -> None:
    metadata = _metadata((1, 0))
    metadata.dp_global_kv_max_seq_lens = ()
    runner = _runner(0)
    assert runner.prepare_execution(torch.ones(1, dtype=torch.int32), metadata) is None


@pytest.mark.parametrize("lengths", [(1,), (-1, 0), torch.tensor([1, 0])])
def test_invalid_shared_host_history_is_rejected(lengths: object) -> None:
    input_ids = torch.tensor([1], dtype=torch.int32)
    for rank in range(2):
        metadata = _metadata((1, 0), rank)
        metadata.dp_global_kv_max_seq_lens = lengths
        with pytest.raises(RuntimeError, match="DP index-history lengths"):
            _runner(rank).prepare_execution(input_ids, metadata)


@pytest.mark.parametrize("cap", [0, 127, 129])
def test_unsupported_page_capacity_uses_eager(cap: int) -> None:
    input_ids = torch.tensor([1], dtype=torch.int32)
    for rank in range(2):
        assert _runner(rank, cap=cap).prepare_execution(input_ids, _metadata((1, 0), rank)) is None


def test_non_index_dp_does_not_require_global_history() -> None:
    input_ids = torch.tensor([1], dtype=torch.int32)
    for rank in range(2):
        runner = _runner(rank)
        runner.bind_layer_caches([])
        metadata = _metadata((1, 0), rank)
        del metadata.dp_global_kv_max_seq_lens
        assert runner.prepare_execution(input_ids, metadata) is not None


@pytest.mark.parametrize("table_columns,expected", [(1, True), (2, False)])
def test_tp_only_preserves_local_table_rule(table_columns: int, expected: bool) -> None:
    runner = _runner(0, dp_size=1, cap=128, num_speculative_tokens=3)
    metadata = _metadata((1,), table_columns=table_columns)
    metadata.dp_global_kv_max_seq_lens = (65536,)
    assert (runner.prepare_execution(torch.tensor([1], dtype=torch.int32), metadata) is not None) is expected
