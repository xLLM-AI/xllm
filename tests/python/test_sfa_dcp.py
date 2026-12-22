# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""CPU tests for SFA DCP graph-prepare metadata."""

from __future__ import annotations

from unittest.mock import Mock, patch

import torch

from xllm.python.distributed import finish_all_gather
from xllm.python.layers import sfa_dcp
from xllm.python.layers.sfa_dcp import AscendSFADCPImpl


def _dcp_impl(size: int = 1) -> AscendSFADCPImpl:
    group = Mock(size=lambda: size, rank=lambda: 0)
    return AscendSFADCPImpl(group, scale=0.1, page_size=4, device=torch.device("cpu"))


def test_prefill_kv_gather_selects_visible_blocks() -> None:
    impl = _dcp_impl()
    ids = torch.tensor([1], dtype=torch.int32)
    nope = torch.randn(4, 4, 1, 16)
    for rope in (None, torch.randn(4, 4, 1, 0), torch.randn(4, 4, 1, 4)):
        gathered = finish_all_gather(impl.start_gather(nope, rope, ids))
        torch.testing.assert_close(gathered, (nope if rope is None else torch.cat((nope, rope), dim=-1))[1:2])


def test_prefill_gather_ignores_padded_and_stale_pages() -> None:
    ids, table = _dcp_impl(2).compact_kv_gather_metadata(
        torch.tensor([[3, -1, 999], [5, 3, 888]], dtype=torch.int32),
        torch.tensor([7, 9], dtype=torch.int32),
    )
    assert ids.tolist() == [3, 5]
    assert table[:, :2].tolist() == [[0, 2], [1, 3]]
    assert table[1, 2:4].tolist() == [0, 2]


def test_empty_cp_query_finishes_kv_collective_before_returning() -> None:
    impl = _dcp_impl()
    cache = torch.zeros(2, 4, 1, 4)
    query = torch.empty(0, 2, 4)
    with (
        patch("xllm.python.layers.sfa_dcp.finish_all_gather", return_value=cache) as finish,
        patch.object(sfa_dcp, "sparse_flash_attention") as kernel,
    ):
        output = impl.execute(
            query,
            None,
            impl.start_gather(cache, None, torch.tensor([1])),
            torch.empty(0, 1, 4, dtype=torch.int32),
            torch.empty(0, 2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
        )
    finish.assert_called_once()
    kernel.assert_not_called()
    assert output.shape == query.shape
