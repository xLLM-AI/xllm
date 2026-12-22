# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Verify Wan's FP32 RoPE rounding, SP layouts and read-only inputs."""

import pytest
import torch
from xllm_kernel.ops.positional_encoding import wan_rotary_mul


@pytest.mark.parametrize("sp_size", [2, 4, 8])
def test_rotary_packs_sp_destinations(sp_size: int) -> None:
    value = torch.randn(1, 34, 40, 128, dtype=torch.bfloat16, device="npu")[:, ::2]
    rotary = tuple(torch.randn(1, 17, 1, 128, device="npu") for _ in range(2))
    expected = torch.ops.npu.npu_rotary_mul(value.float(), *rotary, rotary_mode="interleave").bfloat16()
    packed = wan_rotary_mul(value, rotary, sp_size=sp_size)
    # all_to_all_4D scatters dim 2 and sends each destination a contiguous slice.
    send_buffer = packed.transpose(0, 2)
    assert send_buffer.is_contiguous()
    for rank, expected_heads in enumerate(expected.chunk(sp_size, dim=2)):
        torch.testing.assert_close(send_buffer[rank].view_as(expected_heads), expected_heads, rtol=0, atol=0)


def test_rotary_preserves_batched_layout() -> None:
    value = torch.randn(2, 17, 40, 128, dtype=torch.bfloat16, device="npu")
    rotary = tuple(torch.randn(1, 17, 1, 128, device="npu") for _ in range(2))
    expected = torch.ops.npu.npu_rotary_mul(value.float(), *rotary, rotary_mode="interleave").bfloat16()
    actual = wan_rotary_mul(value, rotary, sp_size=4)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="SP size"):
        wan_rotary_mul(value, rotary, sp_size=3)


@pytest.mark.parametrize(
    ("batch", "tokens", "heads", "strided"),
    [(1, 17, 40, False), (1, 8190, 40, False), (1, 8192, 20, True), (2, 7, 10, True)],
)
@pytest.mark.parametrize("scale", [1e-5, 1.0, 1000.0])
def test_matches_fp32_rotary_and_preserves_inputs(
    batch: int, tokens: int, heads: int, strided: bool, scale: float
) -> None:
    generator = torch.Generator().manual_seed(42)
    stride = 2 if strided else 1
    value = (torch.randn(batch, tokens * stride, heads, 128, generator=generator) * scale).to(
        device="npu", dtype=torch.bfloat16
    )[:, ::stride]
    # Independent adjacent coefficients catch accidental half-style rotation
    # or an assumption that the two lanes always share a coefficient.
    rotary = tuple(torch.randn(1, tokens * stride, 1, 128, generator=generator).npu()[:, ::stride] for _ in range(2))
    before = value.clone()
    tables_before = tuple(table.clone() for table in rotary)
    expected = torch.ops.npu.npu_rotary_mul(value.float(), *rotary, rotary_mode="interleave").bfloat16()
    actual = wan_rotary_mul(value, rotary)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(value, before, rtol=0, atol=0)
    for table, saved in zip(rotary, tables_before, strict=True):
        torch.testing.assert_close(table, saved, rtol=0, atol=0)
    assert actual.is_contiguous()
    assert actual.data_ptr() != value.data_ptr()


def test_padded_tokens_remain_zero() -> None:
    value = torch.randn(1, 19, 10, 128, dtype=torch.bfloat16, device="npu")
    value[:, -2:] = 0
    rotary = tuple(torch.randn(1, 19, 1, 128, device="npu") for _ in range(2))
    actual = wan_rotary_mul(value, rotary)
    assert actual[:, -2:].count_nonzero().item() == 0


def test_graph_replay_uses_fresh_inputs() -> None:
    value = torch.randn(1, 17, 10, 128, dtype=torch.bfloat16, device="npu")
    rotary = tuple(torch.randn(1, 17, 1, 128, device="npu") for _ in range(2))
    wan_rotary_mul(value, rotary)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = wan_rotary_mul(value, rotary)
    value.neg_()
    rotary[0].mul_(0.5)
    graph.replay()
    expected = torch.ops.npu.npu_rotary_mul(value.float(), *rotary, rotary_mode="interleave").bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["value_dtype", "head_dim", "table_dtype", "table_shape", "last_stride", "empty"])
def test_rejects_unsupported_input_domain(invalid: str) -> None:
    value = torch.ones(1, 3, 10, 128, dtype=torch.bfloat16, device="npu")
    rotary = tuple(torch.ones(1, 3, 1, 128, device="npu") for _ in range(2))
    if invalid == "value_dtype":
        value = value.float()
    elif invalid == "head_dim":
        value = value[..., :64]
    elif invalid == "table_dtype":
        rotary = tuple(table.bfloat16() for table in rotary)
    elif invalid == "table_shape":
        rotary = tuple(table[:, :2] for table in rotary)
    elif invalid == "last_stride":
        value = torch.ones(1, 3, 10, 256, dtype=torch.bfloat16, device="npu")[..., ::2]
    else:
        value = value[:, :0]
    with pytest.raises(ValueError, match="Wan RoPE requires"):
        wan_rotary_mul(value, rotary)
