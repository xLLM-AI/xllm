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
from unittest.mock import patch

import pytest
import torch

from xllm.python.layers.moe_parallel import Eplv2CommPolicy, TokenParallelLayout
from xllm.python.model_executor.runners.eager import EagerRunner
from xllm.python.models.glm5_next import Glm5NextEplv2MetadataBuilder, _eplv2_token_layout


def test_tp_shards_reconstruct_uneven_dp_batches_with_common_dispatch_capacity() -> None:
    counts = (4, 1)
    capacities = set()
    for dp_rank, rows in enumerate(counts):
        source = torch.arange(rows * 2).reshape(rows, 2)
        shards = []
        for tp_rank in range(3):
            layout = TokenParallelLayout.from_dp(rows, 3, tp_rank, 2, dp_rank, counts)
            shard = layout.shard(source)
            shards.append(shard)
            dispatched = layout.pad_dispatch(shard)
            capacities.add(dispatched.shape[0])
            torch.testing.assert_close(dispatched[: layout.shard_tokens], shard)
            assert not dispatched[layout.shard_tokens :].any()
        torch.testing.assert_close(torch.cat(shards)[:rows], source)
    assert capacities == {2}


def test_persistent_metadata_reuses_storage_and_clears_previous_activity() -> None:
    builder = Glm5NextEplv2MetadataBuilder(2, 0)
    builder.bind_layer_caches([])
    batch = SimpleNamespace(num_tokens=4, num_tokens_after_padding=8, input_ids=torch.zeros(8, dtype=torch.long))
    persistent = builder.allocate_persistent(batch, None)
    address = persistent.local_token_mask.data_ptr()
    for valid in (4, 0, 2, 0):
        metadata = SimpleNamespace(raw_dp_execution_token_counts=(valid, 4))
        builder.update_persistent(persistent, batch, metadata)
        assert persistent.local_token_mask.data_ptr() == address
        torch.testing.assert_close(persistent.local_token_mask, torch.arange(8) < valid)
        torch.testing.assert_close(builder.build(batch, metadata).local_token_mask, torch.arange(4) < valid)


def test_comm_policy_admits_graph_only_within_mc2_capacity() -> None:
    policy = Eplv2CommPolicy.from_geometry(4096, 8, 4, 2, buffer_mb=64)
    assert policy.select(policy.mc2_capacity + 1) == "alltoall"
    with patch("xllm.python.layers.moe_parallel.in_acl_graph", return_value=True):
        assert policy.select(policy.mc2_capacity) == "mc2"
        with pytest.raises(ValueError, match="requires eager execution"):
            policy.select(policy.mc2_capacity + 1)


@pytest.mark.parametrize("rank", [0, 1])
def test_single_token_pcp_tail_and_idle_rank_share_dispatch_capacity(rank: int) -> None:
    policy = Eplv2CommPolicy(mc2_capacity=1)
    backend = SimpleNamespace(is_mla=True, prepare=lambda _: None)
    tokens = torch.zeros(1, dtype=torch.long)
    cfg = SimpleNamespace(cp_size=2, cp_rank=0, dp_size=2, dp_rank=rank, tp_size=1, tp_rank=0)
    metadata = SimpleNamespace(
        q_cu_seq_lens_host_values=[0, 1] if rank == 0 else [0],
        kv_seq_lens_host_values=[9] if rank == 0 else [],
        dp_execution_token_counts=(1, 1),
        raw_dp_execution_token_counts=(1, 0),
        dp_sequence_counts=(1, 0),
    )

    def model(ids: torch.Tensor, positions: torch.Tensor) -> None:
        hidden = torch.zeros(2 if rank == 0 else 1, 8)
        layout, mask = _eplv2_token_layout(cfg, hidden, policy)
        assert (layout.dispatch_tokens, layout.routed_backend) == (2, "alltoall")
        assert mask.sum().item() == 1 - rank

    runner = EagerRunner(model, backend, tokens.device)
    runner.cp_size = 2
    runner.execute(tokens, tokens, metadata, use_cp=True)
