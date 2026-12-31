# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""FIA mask reuse across layers and graph workspaces."""

import torch
from xllm_kernel.ops.attention.fia.mask import paged_attention_mask
from xllm_kernel.ops.attention.fia.paged import PagedFIA


def test_window_mask_distinguishes_positions_from_capacity() -> None:
    lengths = torch.tensor([5], dtype=torch.int32)
    positions = torch.tensor([1, 2, 3, 4], dtype=torch.int32).view(1, 1, 1, 4)
    cache: dict[tuple[object, ...], torch.Tensor] = {}

    dense = paged_attention_mask(2, lengths, 4, cache=cache, causal=True, sliding_window=2)
    window = paged_attention_mask(2, lengths, positions, cache=cache, causal=True, sliding_window=2)
    torch.testing.assert_close(dense[0, 0], torch.tensor([[True, True, False, False], [True, True, True, False]]))
    torch.testing.assert_close(window[0, 0], torch.tensor([[True, False, False, True], [True, True, False, False]]))

    assert paged_attention_mask(2, lengths, positions.clone(), cache=cache, causal=True, sliding_window=2) is window


def test_windowed_fia_shares_visibility_across_different_page_tables() -> None:
    def attend(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        block_table: torch.Tensor,
        kv_seq_lens: list[int],
        atten_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # With zero logits, each query returns the mean of its visible values.
        shape = (1, 1, kv_seq_lens[0], 1)
        output = torch.nn.functional.scaled_dot_product_attention(
            query.view(1, 1, 2, 1), key[block_table].view(shape), value[block_table].view(shape), attn_mask=~atten_mask
        )
        return output.flatten(), atten_mask

    fia = PagedFIA()
    query = torch.zeros(1, 1, 2, 1)
    value = torch.arange(10, dtype=torch.float32).view(5, 2, 1, 1)
    key = torch.zeros_like(value)
    lengths = torch.tensor([7], dtype=torch.int32)
    first, mask = fia(
        attend,
        query,
        key,
        value,
        block_table=torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32),
        device_kv_lengths=lengths,
        causal=True,
        sliding_window=3,
    )
    second, reused = fia(
        attend,
        query.view(2, 1, 1),
        key,
        value,
        block_table=torch.tensor([[4, 2, 0, 3, 1]], dtype=torch.int32),
        device_kv_lengths=lengths,
        causal=True,
        sliding_window=3,
    )

    assert reused is mask
    torch.testing.assert_close(first, torch.tensor([4.0, 5.0]))
    torch.testing.assert_close(second, torch.tensor([2.0, 7.0 / 3.0]))


def test_causal_decode_only_shares_serial_workspace() -> None:
    lengths = torch.tensor([3], dtype=torch.int32)
    cache: dict[tuple[object, ...], torch.Tensor] = {}
    storage = torch.empty(8, dtype=torch.bool)
    shared = paged_attention_mask(2, lengths, 4, cache=cache, causal=True, workspace=lambda key, allocate: storage)
    assert shared.data_ptr() == storage.data_ptr()
    torch.testing.assert_close(shared[0, 0], torch.tensor([[False, False, True, True], [False, False, False, True]]))

    private = paged_attention_mask(2, lengths, 4, cache=cache, causal=True)
    assert private.data_ptr() != shared.data_ptr()
    torch.testing.assert_close(private, shared)
