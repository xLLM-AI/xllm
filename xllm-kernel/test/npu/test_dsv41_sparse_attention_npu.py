# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise the A3 sparse kernels together with their device-generated metadata."""

import math

import pytest
import torch
from xllm_kernel.ops.attention.dsv41.indexer import (
    quant_lightning_indexer_v2,
    quant_lightning_indexer_v2_metadata,
    quant_lightning_indexer_v3,
    quant_sparse_lightning_indexer_metadata,
)
from xllm_kernel.ops.attention.dsv41.mla import sparse_flash_mla, sparse_flash_mla_metadata

pytestmark = pytest.mark.skipif(not torch.npu.get_device_name().startswith("Ascend910_93"), reason="requires Ascend A3")


def test_indexer_uses_supplied_candidate_blocks() -> None:
    heads, topk, page_size = 32, 512, 128
    query = torch.ones((1, heads, 128), dtype=torch.int8, device="npu")
    # The first half scores higher, yet only the second half is eligible.
    keys = torch.ones((8, page_size, 1, 128), dtype=torch.int8)
    keys[:4].fill_(2)
    weights = torch.ones((1, heads), dtype=torch.float16, device="npu")
    key_scale = torch.ones(keys.shape[:-1], dtype=torch.float16, device="npu")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    lengths = torch.tensor([1024], dtype=torch.int32, device="npu")
    table = torch.arange(8, dtype=torch.int32, device="npu").reshape(1, 8)
    candidates = torch.arange(64, 128, dtype=torch.int32, device="npu").reshape(1, 1, 64)
    metadata = quant_lightning_indexer_v2_metadata(offsets, lengths, None, heads, 128, topk, 1, 1024, 1)
    indices, _ = quant_lightning_indexer_v2(
        query,
        keys.npu(),
        weights,
        torch.ones_like(weights),
        key_scale,
        offsets,
        lengths,
        None,
        table,
        metadata,
        candidates,
        topk=topk,
        max_query_len=1,
        compression_ratio=1,
        candidate_mode=2,
        candidate_count=64,
        candidate_block_size=8,
    )
    torch.testing.assert_close(indices.cpu().flatten().sort().values, torch.arange(512, 1024, dtype=torch.int32))


def test_indexer_source_and_consumer_share_device_counts() -> None:
    heads, topk, page_size = 32, 512, 128
    query = torch.ones((2, heads, 128), dtype=torch.int8, device="npu")
    # Pages have unused physical padding, and logical page order is reversed.
    storage = torch.full((8, 2 * page_size, 1, 128), 63, dtype=torch.int8)
    storage[:4, :page_size].fill_(2)
    storage[4:, :page_size].fill_(1)
    keys = storage.npu()[:, :page_size]
    scales = torch.ones(storage.shape[:-1], dtype=torch.float16, device="npu")[:, :page_size]
    weights = torch.ones((2, heads), dtype=torch.float16, device="npu")
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
    lengths = torch.tensor([1024, 256], dtype=torch.int32, device="npu")
    table = torch.tensor([list(reversed(range(8)))] * 2, dtype=torch.int32, device="npu")
    common = (query, keys, weights, torch.ones_like(weights), scales, offsets, lengths, None, table)
    args = (topk, 1, 1)
    metadata = quant_lightning_indexer_v2_metadata(offsets, lengths, None, heads, 128, topk, 1, 1024, 1)
    _, candidates, counts = quant_lightning_indexer_v3(*common, metadata, None, None, *args, 1, 64, 8)
    sparse_meta = quant_sparse_lightning_indexer_metadata(offsets, lengths, None, counts, heads, 128, topk, 1, 1024, 1)
    indices, _, _ = quant_lightning_indexer_v3(*common, sparse_meta, candidates, counts, *args, 2, 64, 8)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[64], [32]], dtype=torch.int32))
    first, second = indices.cpu().reshape(2, topk)
    torch.testing.assert_close(first.sort().values, torch.arange(512, 1024, dtype=torch.int32))
    torch.testing.assert_close(second[second >= 0].sort().values, torch.arange(256, dtype=torch.int32))


def test_indexer_graph_rereads_candidate_lengths() -> None:
    heads, topk = 32, 512
    query = torch.ones((1, heads, 128), dtype=torch.int8, device="npu")
    keys = torch.ones((8, 128, 1, 128), dtype=torch.int8)
    keys[4:].fill_(2)
    keys = keys.npu()
    scales = torch.ones(keys.shape[:-1], dtype=torch.float16, device="npu")
    weights = torch.ones((1, heads), dtype=torch.float16, device="npu")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    lengths = torch.tensor([1024], dtype=torch.int32, device="npu")
    table = torch.arange(8, dtype=torch.int32, device="npu").reshape(1, 8)
    candidates = torch.arange(128, dtype=torch.int32, device="npu").reshape(1, 1, 128)
    counts = torch.tensor([[128]], dtype=torch.int32, device="npu")

    def consume() -> torch.Tensor:
        metadata = quant_sparse_lightning_indexer_metadata(offsets, lengths, None, counts, heads, 128, topk, 1, 1024, 1)
        indices, _, _ = quant_lightning_indexer_v3(
            query,
            keys,
            weights,
            weights,
            scales,
            offsets,
            lengths,
            None,
            table,
            metadata,
            candidates,
            counts,
            topk,
            1,
            1,
            2,
            128,
            8,
        )
        return indices

    consume()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        indices = consume()
    first = torch.arange(topk, dtype=torch.int32)
    last = first + topk
    empty = torch.full_like(first, -1)
    for count, expected in [(64, first), (0, empty), (128, last), (64, first)]:
        counts.fill_(count)
        graph.replay()
        torch.testing.assert_close(indices.cpu().flatten().sort().values, expected)


@pytest.mark.parametrize(("sink_logit", "expected"), [(None, 2.0), (math.log(128), 1.0)])
def test_sparse_mla_applies_window_after_page_lookup(sink_logit: float | None, expected: float) -> None:
    heads, head_dim, window = 16, 512, 128
    query = torch.zeros((1, heads, head_dim), dtype=torch.bfloat16, device="npu")
    kv = torch.full((2, window, 1, head_dim), -300, dtype=torch.bfloat16)
    # Logical tokens 0..127 live on page 1. Token 0 must fall out of the window.
    kv[1].fill_(1)
    kv[1, 0].fill_(1024)
    kv[0, 0].fill_(129)
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="npu")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    lengths = torch.tensor([129], dtype=torch.int32, device="npu")
    metadata = sparse_flash_mla_metadata(offsets, lengths, None, None, heads, head_dim, 1, 256, 0, 0, 0, window)
    sinks = None if sink_logit is None else torch.full((heads,), sink_logit, dtype=torch.float32, device="npu")
    result = sparse_flash_mla(
        query,
        kv.npu(),
        table,
        offsets,
        lengths,
        None,
        None,
        None,
        None,
        None,
        sinks,
        metadata,
        softmax_scale=head_dim**-0.5,
        cmp_ratio=0,
        window_size=window,
    )
    # Visible values sum to 256. The optional sink doubles the softmax denominator from 128 to 256.
    torch.testing.assert_close(result.cpu(), torch.full(query.shape, expected, dtype=query.dtype), rtol=0, atol=0.016)
