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
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python.model_executor.forward_context import EplbRuntimeState
from xllm.python.model_executor.runners.acl_graph import AclGraphEntry
from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphRunner


def _decode_runner(dp_size: int) -> DecodeAclGraphRunner:
    return DecodeAclGraphRunner(
        torch.nn.Identity(),
        SimpleNamespace(logical_page_size=4, is_mla=False),
        torch.device("cpu"),
        max_batch=4,
        max_model_len=8,
        dp_size=dp_size,
    )


def test_acl_graph_eplb_decode_mask_updates_persistent_storage() -> None:
    runner = _decode_runner(dp_size=2)
    expert_load_data = torch.zeros((2, 4), dtype=torch.int64)
    first = EplbRuntimeState(
        expert_load_data=expert_load_data,
        decode_token_mask=torch.tensor([True, False, True, True, False]),
        is_graph_warmup=True,
    )
    entry = AclGraphEntry()
    entry.batch_size = 4
    metadata = SimpleNamespace(raw_dp_execution_token_counts=(3, 2))

    runner._prepare_graph_eplb_state(entry, first, metadata)
    static_mask = entry.eplb.decode_token_mask
    assert static_mask is not None
    data_ptr = static_mask.data_ptr()
    assert static_mask.tolist() == [True, False, True, False, True, False, False, False]

    second = EplbRuntimeState(
        expert_load_data=expert_load_data,
        decode_token_mask=torch.tensor([False, True, True]),
        is_graph_warmup=False,
    )
    metadata.raw_dp_execution_token_counts = (2, 1)
    entry.graph = MagicMock()
    runner._prepare_graph_eplb_state(entry, second, metadata)

    assert static_mask.data_ptr() == data_ptr
    assert static_mask.tolist() == [False, True, False, False, True, False, False, False]


def test_acl_graph_eplb_decode_mask_ignores_empty_rank_dummy_rows() -> None:
    runner = _decode_runner(dp_size=2)
    expert_load_data = torch.zeros((2, 4), dtype=torch.int64)
    state = EplbRuntimeState(
        expert_load_data=expert_load_data,
        decode_token_mask=torch.tensor([True, False, True]),
        is_graph_warmup=False,
    )
    entry = AclGraphEntry()
    entry.batch_size = 4
    metadata = SimpleNamespace(raw_dp_execution_token_counts=(3, 0))

    runner._prepare_graph_eplb_state(entry, state, metadata)
    static_mask = entry.eplb.decode_token_mask
    assert static_mask.tolist() == [True, False, True, False, False, False, False, False]

    state.decode_token_mask = torch.tensor([False, True, True])
    metadata.raw_dp_execution_token_counts = (0, 3)
    entry.graph = MagicMock()
    runner._prepare_graph_eplb_state(entry, state, metadata)

    assert static_mask.tolist() == [False, False, False, False, False, True, True, False]


def test_acl_graph_eplb_decode_mask_supports_non_dp_padding() -> None:
    runner = _decode_runner(dp_size=1)
    state = EplbRuntimeState(
        expert_load_data=torch.zeros((1, 4), dtype=torch.int64),
        decode_token_mask=torch.tensor([True, False]),
        is_graph_warmup=False,
    )
    entry = AclGraphEntry()
    entry.batch_size = 4
    metadata = SimpleNamespace()

    runner._prepare_graph_eplb_state(entry, state, metadata)
    static_mask = entry.eplb.decode_token_mask
    data_ptr = static_mask.data_ptr()
    assert static_mask.tolist() == [True, False, False, False]

    state.decode_token_mask = torch.tensor([False, True, True])
    entry.graph = MagicMock()
    runner._prepare_graph_eplb_state(entry, state, metadata)

    assert static_mask.data_ptr() == data_ptr
    assert static_mask.tolist() == [False, True, True, False]


@pytest.mark.parametrize(
    ("source", "raw_counts", "message"),
    [
        (torch.ones(2, dtype=torch.bool), (2,), "requires 2 token counts"),
        (torch.ones(2, dtype=torch.bool), (2, 1), "does not match DP token counts"),
        (torch.ones(5, dtype=torch.bool), (5, 0), "must fit the ACL graph batch bucket"),
    ],
)
def test_acl_graph_eplb_decode_mask_rejects_invalid_dp_layout(
    source: torch.Tensor,
    raw_counts: tuple[int, ...],
    message: str,
) -> None:
    runner = _decode_runner(dp_size=2)
    state = EplbRuntimeState(
        expert_load_data=torch.zeros((2, 4), dtype=torch.int64),
        decode_token_mask=source,
        is_graph_warmup=False,
    )
    entry = AclGraphEntry()
    entry.batch_size = 4
    metadata = SimpleNamespace(raw_dp_execution_token_counts=raw_counts)

    with pytest.raises(RuntimeError, match=message):
        runner._prepare_graph_eplb_state(entry, state, metadata)
