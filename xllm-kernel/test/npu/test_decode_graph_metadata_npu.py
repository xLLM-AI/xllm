# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import pytest
import torch
from xllm_kernel.ops.kv_cache import update_decode_graph_metadata


@pytest.mark.parametrize("query_width", [1, 4])
@torch.inference_mode()
def test_decode_metadata_replay_refreshes_inputs_and_padding(query_width: int) -> None:
    device = torch.device("npu")
    tokens = torch.empty(2 * query_width, dtype=torch.int32, device=device)
    positions = torch.empty_like(tokens)
    slots = torch.empty_like(tokens)
    kv_lens = torch.empty(2, dtype=torch.int32, device=device)
    outputs = tuple(
        torch.empty(n, dtype=torch.int32, device=device) for n in (3 * query_width, 3 * query_width, 3 * query_width, 3)
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = update_decode_graph_metadata(tokens, positions, slots, kv_lens, *outputs)

    assert result is outputs[0]
    for step in (1, 2):
        tokens.fill_(step)
        positions.fill_(step + 1)
        slots.fill_(step + 2)
        kv_lens.copy_(torch.tensor([query_width + step, query_width + step + 7]))
        graph.replay()
        assert tuple(tensor.cpu().tolist() for tensor in outputs) == (
            [step] * (2 * query_width) + [0] * query_width,
            [step + 1] * (2 * query_width) + [0] * query_width,
            [step + 2] * (2 * query_width) + [-1] * query_width,
            [query_width + step, query_width + step + 7, query_width],
        )
