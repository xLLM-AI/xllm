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

from unittest.mock import patch

import torch

from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.distributed import finish_all_gather
from xllm.python.layers import sfa_dcp
from xllm.python.layers.sfa_dcp import AscendSFADCPImpl


def _dcp_impl() -> AscendSFADCPImpl:
    return AscendSFADCPImpl(
        None,
        scale=0.1,
        index_topk=8,
        device=torch.device("cpu"),
        layout=KVShardLayout(physical_block_size=4, dcp_size=2, dcp_rank=0),
    )


def test_decode_gathers_query_before_sfa() -> None:
    impl = _dcp_impl()
    ql_nope = torch.randn(2, 4, 8)
    sfa_out = torch.randn(2, 4, 8)
    merged = torch.randn(2, 2, 8)
    topk = torch.zeros(2, 1, 8, dtype=torch.int32)
    kv = torch.randn(4, 4, 1, 8)
    with (
        patch.object(impl, "_remap_sparse_indices", side_effect=lambda indices: indices),
        patch.object(
            sfa_dcp,
            "sparse_flash_attention",
            return_value=(sfa_out, torch.zeros(2, 4)),
        ) as sparse_attn,
        patch("xllm.python.kernels_npu.triton.dcp_packed_a2a.pack_dcp_output_lse") as pack,
        patch(
            "xllm.python.kernels_npu.triton.dcp_packed_a2a.fused_dcp_lse_combine",
            return_value=merged,
        ) as combine,
        patch("xllm.python.layers.sfa_dcp.dist.all_to_all_single") as exchange,
    ):
        out = impl.execute(
            ql_nope,
            None,
            (kv, None),
            topk,
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([8], dtype=torch.int32),
        )
    assert out is merged
    torch.testing.assert_close(sparse_attn.call_args.args[0], ql_nope)
    assert sparse_attn.call_args.args[6:8] == (None, None)
    assert pack.call_args.args[0] is sfa_out
    exchange.assert_called_once()
    assert combine.call_args.args[0] is exchange.call_args.args[0]


def test_prefill_kv_gather_selects_visible_blocks() -> None:
    impl = _dcp_impl()
    ids = torch.tensor([1], dtype=torch.int32)
    nope = torch.randn(4, 4, 1, 16)
    for rope in (None, torch.randn(4, 4, 1, 0), torch.randn(4, 4, 1, 4)):
        gathered = finish_all_gather(impl.start_gather(nope, rope, ids))
        torch.testing.assert_close(gathered, (nope if rope is None else torch.cat((nope, rope), dim=-1))[1:2])


def test_prefill_gather_ignores_padded_and_stale_pages() -> None:
    ids, table = _dcp_impl().compact_kv_gather_metadata(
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
            (cache, None),
            torch.empty(0, 1, 4, dtype=torch.int32),
            torch.empty(0, 2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            impl.start_gather(cache, None, torch.tensor([1])),
        )
    finish.assert_called_once()
    kernel.assert_not_called()
    assert output.shape == query.shape
