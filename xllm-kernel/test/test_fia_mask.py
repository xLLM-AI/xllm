# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""FIA mask reuse across layers and graph workspaces."""

import torch
from xllm_kernel.ops.attention.fia.mask import paged_attention_mask


def test_window_mask_distinguishes_positions_from_capacity() -> None:
    query = torch.empty(1, 1, 2, 8)
    lengths = torch.tensor([5], dtype=torch.int32)
    positions = torch.tensor([1, 2, 3, 4], dtype=torch.int32).view(1, 1, 1, 4)
    cache: dict[tuple[object, ...], torch.Tensor] = {}

    dense = paged_attention_mask(query, lengths, 4, cache=cache, causal=True, sliding_window=2)
    window = paged_attention_mask(query, lengths, positions, cache=cache, causal=True, sliding_window=2)
    torch.testing.assert_close(dense[0, 0], torch.tensor([[True, True, False, False], [True, True, True, False]]))
    torch.testing.assert_close(window[0, 0], torch.tensor([[True, False, False, True], [True, True, False, False]]))

    # A different layer can have its own page mapping for the same logical window.
    packed = query.view(2, 1, 8)
    assert (
        paged_attention_mask(packed, lengths, positions.clone(), cache=cache, causal=True, sliding_window=2) is window
    )


def test_causal_decode_only_shares_serial_workspace() -> None:
    query = torch.empty(1, 1, 2, 8)
    lengths = torch.tensor([3], dtype=torch.int32)
    cache: dict[tuple[object, ...], torch.Tensor] = {}
    storage = torch.empty(8, dtype=torch.bool)
    shared = paged_attention_mask(query, lengths, 4, cache=cache, causal=True, workspace=lambda key, allocate: storage)
    assert shared.data_ptr() == storage.data_ptr()
    torch.testing.assert_close(shared[0, 0], torch.tensor([[False, False, True, True], [False, False, False, True]]))

    private = paged_attention_mask(query, lengths, 4, cache=cache, causal=True)
    assert private.data_ptr() != shared.data_ptr()
    torch.testing.assert_close(private, shared)
