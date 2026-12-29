# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Verify the diffusion attention operators with independent Torch references."""

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from xllm_kernel.ops.attention.mha import fusion_attention, packed_attention
from xllm_kernel.ops.positional_encoding.npu import interleaved_rotary_mul


@pytest.mark.parametrize("kv_tokens", [77, 129])
@pytest.mark.parametrize("head_first", [False, True], ids=["sequence_first", "head_first"])
@pytest.mark.parametrize("scale", [None, 0.19], ids=["default", "custom"])
@torch.inference_mode()
def test_dense_attention_preserves_layout_and_scale(head_first: bool, kv_tokens: int, scale: float | None) -> None:
    generator = torch.Generator().manual_seed(265)
    heads = [torch.randn(2, 3, tokens, 64, generator=generator).bfloat16() for tokens in (77, kv_tokens, kv_tokens)]
    options = {} if scale is None else {"scale": scale}
    expected = scaled_dot_product_attention(*(x.float() for x in heads), scale=scale).transpose(1, 2)
    inputs = [x.npu().transpose(1, 2) for x in heads]
    if not head_first:
        inputs = [x.contiguous() for x in inputs]
    query, key, value = inputs
    actual = fusion_attention(query, key, value, **options)
    torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=0.01, rtol=0.01)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = fusion_attention(query, key, value, **options)
    # Negating V changes the output sign without changing the attention weights.
    value.neg_()
    graph.replay()
    torch.testing.assert_close(captured.cpu(), -expected.bfloat16(), atol=0.01, rtol=0.01)


def test_packed_attention_does_not_mix_segments() -> None:
    generator = torch.Generator().manual_seed(266)
    query, key, value = [torch.randn(37, 2, 64, generator=generator).bfloat16() for _ in range(3)]
    value[19:] += 3.0
    actual = packed_attention(query.npu(), key.npu(), value.npu(), [19, 37])
    for part in (slice(None, 19), slice(19, None)):
        expected = scaled_dot_product_attention(*(x[part].transpose(0, 1).float() for x in (query, key, value)))
        torch.testing.assert_close(actual[part].cpu(), expected.transpose(0, 1).bfloat16(), atol=0.02, rtol=0.01)


def test_interleaved_rotation_accumulates_in_float_before_cast() -> None:
    generator = torch.Generator().manual_seed(267)
    x = torch.randn(1, 23, 3, 128, generator=generator).bfloat16()
    phase = torch.randn(1, 23, 1, 64, generator=generator)
    cos, sin = (table.repeat_interleave(2, dim=-1) for table in (phase.cos(), phase.sin()))
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    expected = x.float() * cos + torch.stack((-odd, even), dim=-1).flatten(-2) * sin
    actual = interleaved_rotary_mul(x.npu(), (cos.npu(), sin.npu()), output_dtype=torch.float16)
    torch.testing.assert_close(actual.cpu(), expected.half(), atol=0.001, rtol=0.001)
