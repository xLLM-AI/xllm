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


import torch

from xllm.python.layers.flash_comm1 import FlashComm1Context, FlashComm1MetadataBuilder
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.runners.acl_graph import (
    AclGraphEntry,
    AclGraphRunner,
    StaticGraphAttentionMetadata,
)
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner


def test_bind_graph_inputs_only_changes_graph_owned_fields() -> None:
    batch = InputBatch.from_runtime(
        torch.arange(6, dtype=torch.int32),
        torch.arange(6, dtype=torch.int32),
        [0, 0],
        (0, 4, 6),
    )
    is_padding = torch.tensor([False, False, False, False, False, False, True, True])

    padded = batch.bind_graph_inputs(
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int32),
        is_padding,
    )

    assert padded.num_tokens == 6
    assert padded.query_start_loc == (0, 4, 6)
    assert padded.is_padding is is_padding


def test_graph_binding_keeps_inactive_context_and_refreshes_padding() -> None:
    runner = DecodeAclGraphRunner.__new__(DecodeAclGraphRunner)
    runner.execution_metadata_builders = (FlashComm1MetadataBuilder(tp_size=2, tp_rank=0, min_prefill_tokens=0),)
    entry = AclGraphEntry()
    entry.batch_size = 8
    entry.static_input_ids = torch.zeros(8, dtype=torch.int32)
    entry.static_positions = torch.zeros(8, dtype=torch.int32)
    entry.static_metadata = StaticGraphAttentionMetadata(
        slot_mapping=torch.zeros_like(entry.static_input_ids),
        q_cu_seq_lens=torch.tensor([0, 4, 8], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 4, 8],
    )
    batch = InputBatch.from_runtime(entry.static_input_ids, entry.static_positions, [0, 0], (0, 4, 6))
    AclGraphRunner._bind_graph_input_batch(runner, entry, batch)
    padding = entry.is_padding
    assert padding.tolist() == [False] * 6 + [True] * 2
    assert entry.layer_shared_cache == {FlashComm1Context: None}

    dummy = InputBatch.from_runtime(
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        [],
        (0,),
    )
    AclGraphRunner._bind_graph_input_batch(runner, entry, dummy)
    assert entry.is_padding is padding
    assert padding.all()
    assert entry.layer_shared_cache == {FlashComm1Context: None}
