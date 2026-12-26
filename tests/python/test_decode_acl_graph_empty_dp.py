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

"""Empty-DP coverage for the NPU ACL decode-graph runner."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.csa_attention import DsaAttentionBackend
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner


def _dsa_metadata(query_width: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        kv_seq_lens=torch.ones(1, dtype=torch.int32),
        kv_seq_lens_host_values=[1],
        q_cu_seq_lens_host_values=[0, query_width] if query_width else [0],
        dp_global_kv_max_seq_lens=(1, 1),
    )


def _dsa_runner() -> DecodeAclGraphRunner:
    backend = DsaAttentionBackend(
        compress_ratios=[1, 4, 128],
        sliding_window=128,
        n_layers=3,
        num_heads=16,
        index_topk=512,
        index_n_heads=32,
        rope_head_dim=64,
        device=torch.device("cpu"),
    )
    return DecodeAclGraphRunner(
        nn.Identity(), backend, backend.device, 4, 32768, dp_size=2, dp_rank=1, enable_mega_moe_token_mask=True
    )


def test_idle_rank_clears_tables_and_slots() -> None:
    runner = _dsa_runner()
    input_ids = torch.tensor([1], dtype=torch.int32)
    metadata = _dsa_metadata()
    metadata.dp_execution_token_counts = (3, 1)
    metadata.raw_dp_execution_token_counts = (3, 0)
    preparation = runner.prepare_execution(input_ids, metadata)
    assert preparation is not None
    entry = runner._allocate_entry(input_ids, preparation)
    entry.static_metadata.new_cache_slots_host_values = [99]
    for table in entry.static_metadata.multi_block_tables:
        table.fill_(99)
    with patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True):
        runner._fill_entry(entry, input_ids, input_ids, preparation)

    assert entry.static_metadata.mega_moe_token_mask.tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert entry.static_metadata.new_cache_slots_host_values == []
    for table in entry.static_metadata.multi_block_tables:
        assert torch.all(table == 0)


def test_dsa_verify_refreshes_manager_tables_and_scheduler_slots() -> None:
    runner = _dsa_runner()
    input_ids = torch.arange(4, dtype=torch.int32)
    manager_table = torch.tensor([[3]], dtype=torch.int32)
    metadata = _dsa_metadata(4)
    metadata.multi_block_tables = (manager_table, torch.full_like(manager_table, -1), manager_table + 1)
    runner.num_speculative_tokens = 3
    metadata.dp_execution_token_counts = (4, 4)
    metadata.dp_sequence_counts = (1, 1)

    preparation = runner.prepare_execution(input_ids, metadata)
    assert preparation is not None
    entry = runner._allocate_entry(input_ids, preparation)
    with patch(
        "xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True
    ) as update:
        for slots in ([301, 302, 401, 402], []):
            metadata.new_cache_slots_host_values = slots
            runner._fill_entry(entry, input_ids, input_ids, preparation)
            assert update.call_args.args[2].tolist() == (slots or [0] * 4)
            assert entry.static_metadata.new_cache_slots_host_values == slots
    torch.testing.assert_close(entry.static_metadata.dsa_positions, input_ids.long())
    swa, c4, c128 = entry.static_metadata.multi_block_tables
    assert (swa.shape[1], c4.shape[1], c128.shape[1]) == (257, 64, 2)
    torch.testing.assert_close(swa[:, :1], manager_table)
    assert torch.all(swa[:, 1:] == -1)
    assert torch.all(c4 == -1)
    assert c128.tolist() == [[4, -1]]
