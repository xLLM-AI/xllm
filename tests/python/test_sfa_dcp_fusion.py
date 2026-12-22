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

"""SFA DCP remap precision: CPU golden and optional TileLang kernel vs naive torch."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from xllm_kernel.ops.attention.dsa import has_sfa_dcp_remap_out, sfa_dcp_remap_out

from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.layers.sfa_dcp import AscendSFADCPImpl, _fill_wide_remap

TOPK = 2048
# GLM-5.3: index_kpool=4 with always-select-tail, so the tail is index_kpool - 1.
KPOOL_TAIL_COLS = 3


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _make_logical_slots(
    num_tokens: int,
    layout: KVShardLayout,
    *,
    device: torch.device,
    width: int = TOPK,
) -> torch.Tensor:
    torch.manual_seed(0)
    slots = torch.randint(
        0,
        8 * layout.logical_block_size,
        (num_tokens, width),
        device=device,
        dtype=torch.int32,
    )
    mask = torch.rand((num_tokens, width), device=device) < 0.25
    return torch.where(mask, torch.full_like(slots, KVShardLayout.INVALID_SLOT), slots)


def test_fill_wide_remap_matches_the_whole_row_reference() -> None:
    """The fused wide assembly has to equal packing the whole row at once.

    The AOT kernel only packs the configured prefix, so the tail is joined by
    ``_fill_wide_remap``; on CPU the packed prefix comes from the layout.
    """
    layout = KVShardLayout(physical_block_size=128, dcp_size=4, dcp_rank=0)
    slots = _make_logical_slots(4, layout, device=torch.device("cpu"), width=TOPK + KPOOL_TAIL_COLS)

    out = torch.empty_like(slots)
    _fill_wide_remap(
        out=out,
        packed_prefix=layout.pack_owned_slots(slots[..., :TOPK]),
        tail_slots=slots[..., TOPK:],
        layout=layout,
    )

    assert torch.equal(out, layout.pack_owned_slots(slots))


def test_fill_wide_remap_keeps_a_fully_owned_tail_contiguous() -> None:
    """With every slot owned there is no ``-1`` padding to hide the tail behind."""
    layout = KVShardLayout(physical_block_size=128, dcp_size=1, dcp_rank=0)
    slots = torch.arange(TOPK + KPOOL_TAIL_COLS, dtype=torch.int32).unsqueeze(0)

    out = torch.empty_like(slots)
    _fill_wide_remap(
        out=out,
        packed_prefix=layout.pack_owned_slots(slots[..., :TOPK]),
        tail_slots=slots[..., TOPK:],
        layout=layout,
    )

    assert torch.equal(out, slots)


@pytest.mark.skipif(not _npu_available(), reason="NPU is not available")
@pytest.mark.skipif(
    not has_sfa_dcp_remap_out(),
    reason="TileLang sfa_dcp_remap_out is unavailable",
)
def test_fused_remap_matches_naive() -> None:
    device = torch.device("npu")
    cases = (
        (128, 1, 0, 1),
        (128, 4, 2, 1),
        (128, 4, 2, 8),
        (64, 2, 1, 8),
        (128, 32, 7, 8),
    )
    for physical_block_size, dcp_size, dcp_rank, num_tokens in cases:
        layout = KVShardLayout(physical_block_size, dcp_size, dcp_rank)
        group = Mock()
        group.size.return_value, group.rank.return_value = dcp_size, dcp_rank
        impl = AscendSFADCPImpl(group, scale=1.0, page_size=physical_block_size, device=device)
        for width in (TOPK, TOPK + KPOOL_TAIL_COLS):
            slots = _make_logical_slots(num_tokens, layout, device=device, width=width)
            torch.testing.assert_close(impl._remap_sparse_indices(slots), layout.pack_owned_slots(slots))


@pytest.mark.skipif(not _npu_available() or not has_sfa_dcp_remap_out(), reason="requires TileLang and NPU")
@torch.inference_mode()
def test_fused_remap_replays_live_indices_into_original_buffers() -> None:
    device = torch.device("npu")
    layout = KVShardLayout(128, 4, 2)
    slots = _make_logical_slots(8, layout, device=device)
    out = torch.empty_like(slots)
    scratch = torch.empty(slots.numel(), dtype=torch.int32, device=device)

    def run() -> torch.Tensor:
        return sfa_dcp_remap_out(slots, layout.physical_block_size, layout.dcp_size, layout.dcp_rank, out, scratch)

    assert run() is out
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    assert actual is out
    for shift in (1, 5):
        slots.copy_(slots.roll(shift, dims=-1))
        graph.replay()
        expected = layout.pack_owned_slots(slots)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
