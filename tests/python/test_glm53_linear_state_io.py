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
from typing import Any

import pytest
import torch

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.layers.attention import Attention, KdaAttention
from xllm.python.model_executor.forward_context import ForwardContext, forward_context


def _backend_for_linear_cache(conv: torch.Tensor, ssm: torch.Tensor) -> NpuPagedAttentionBackend:
    backend = NpuPagedAttentionBackend(Attention(1, 1, 2, 0, 1), conv.device, conv.dtype, is_mla=True)
    cache = torch.empty(4, 16, 1, 2)
    backend.bind_kv_caches([LayerCache(None, None, conv=conv, ssm=ssm), LayerCache(cache, cache)])
    return backend


def _step(
    backend: NpuPagedAttentionBackend,
    offsets: list[int],
    slots: list[int] | torch.Tensor,
    *,
    prefill: bool = False,
    lower_bound: float = -5.0,
    **kwargs: Any,
) -> None:
    from xllm.python.layers.kda import KdaForgetGate

    tokens = offsets[-1]
    query = torch.tensor(offsets, dtype=torch.int32)
    lengths = query.diff()
    metadata = SimpleNamespace(
        is_prefill=prefill,
        is_chunked_prefill=False,
        slot_mapping=torch.arange(tokens, dtype=torch.int32),
        block_table=torch.zeros(len(slots), 1, dtype=torch.int32),
        linear_state_indices=torch.as_tensor(slots, dtype=torch.int32),
        q_cu_seq_lens=query,
        q_cu_seq_lens_host_values=offsets,
        kv_seq_lens=lengths,
        kv_seq_lens_host_values=lengths.tolist(),
        **kwargs,
    )
    metadata.prepared_attention_state = backend.prepare_metadata(metadata)
    backend.prepare(metadata)
    layer = KdaAttention(1, 2, 0)
    layer.conv_weight_t = torch.ones(3, 6, dtype=torch.bfloat16)
    layer.forget_gate = KdaForgetGate(layer.head_dim, layer.num_heads, lower_bound)
    layer.activation = "silu"
    with forward_context(ForwardContext(backend, backend.device, metadata, backend._kv_caches)):
        backend.execute_linear(
            torch.ones(1, 6, tokens, dtype=torch.bfloat16),
            torch.ones(1, tokens, 1),
            torch.full((1, tokens, 1, 2), 0.5),
            layer,
        )


@pytest.fixture
def kda_test_environment(
    monkeypatch: pytest.MonkeyPatch, causal_conv1d_reference: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    kernel_calls: list[dict[str, Any]] = []

    def chunk_kda_fwd(
        query: torch.Tensor,
        *_args: Any,
        initial_state: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_arg = _args[2]
        kernel_calls.append({"op": "chunk", "gate": gate_arg, **kwargs})
        output = torch.zeros(1, query.shape[1], 1, 2, dtype=query.dtype)
        return output, initial_state + 200

    def recurrent_kda(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        gate_arg = args[3]
        kernel_calls.append({"op": "recurrent", "gate": gate_arg, "beta": args[4], **kwargs})
        return torch.zeros_like(args[0]), kwargs["initial_state"] + 100

    monkeypatch.setattr("xllm.python.attention.kda_linear_attention.chunk_kda_fwd", chunk_kda_fwd)
    monkeypatch.setattr("xllm.python.attention.kda_linear_attention.recurrent_kda", recurrent_kda)

    monkeypatch.setattr(
        "xllm.python.attention.kda_linear_attention.causal_conv1d_update_v2",
        lambda value, *args, **kwargs: value,
    )

    monkeypatch.setattr("xllm.python.attention.kda_linear_attention.l2_norm", lambda value: value)

    return kernel_calls


def test_prepared_mla_preserves_kda_checkpoint_slots(
    kda_test_environment: list[dict[str, Any]],
) -> None:
    conv_cache = torch.arange(4 * 3 * 6, dtype=torch.bfloat16).reshape(4, 3, 6)
    ssm_cache = torch.arange(16 * 1 * 2 * 2, dtype=torch.float32).reshape(16, 1, 2, 2)
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    _step(backend, [0, 2, 4], [1, 3], num_accepted_tokens=torch.ones(2, dtype=torch.int32))

    (call,) = kda_test_environment
    assert call["op"] == "recurrent"
    assert call["inplace_final_state"] is True
    torch.testing.assert_close(call["gate"], -5.0 * torch.full((4, 1, 2), 0.5).sigmoid())
    assert torch.equal(call["beta"], torch.ones(4, 1))
    assert call["ssm_state_indices"].tolist() == [
        [4, 5, 6, 7],
        [12, 13, 14, 15],
    ]
    assert call["q_cu_seq_lens"].tolist() == [0, 2, 4]
    assert call["num_accepted_tokens"].tolist() == [1, 1]


@pytest.mark.usefixtures("kda_test_environment")
def test_execute_linear_prefill_reads_source_and_writes_live() -> None:
    conv_cache = torch.arange(4 * 2 * 6, dtype=torch.bfloat16).reshape(4, 2, 6)
    ssm_cache = torch.arange(4 * 1 * 2 * 2, dtype=torch.float32).reshape(4, 1, 2, 2)
    original_conv = conv_cache.clone()
    original_ssm = ssm_cache.clone()
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    _step(
        backend,
        [0, 1],
        [3],
        prefill=True,
        linear_state_read_indices=torch.tensor([1], dtype=torch.int32),
        has_initial_state=torch.tensor([1]),
    )

    assert torch.equal(conv_cache[:3], original_conv[:3])
    assert torch.equal(ssm_cache[:3], original_ssm[:3])
    assert not torch.equal(conv_cache[3], original_conv[3])
    assert torch.equal(ssm_cache[3], original_ssm[1] + 200)


@pytest.mark.parametrize(("lower_bound", "fused"), [(-5.0, True), (-6.0, False)])
def test_prefill_gate_fusion_boundary(
    kda_test_environment: list[dict[str, Any]], lower_bound: float, fused: bool
) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    raw = torch.full((1, 1, 1, 2), 0.5)
    _step(backend, [0, 1], [0], lower_bound=lower_bound, prefill=True, has_initial_state=torch.tensor([False]))
    (call,) = kda_test_environment
    assert call.get("use_gate_in_kernel", False) is fused
    assert call.get("lower_bound") == (lower_bound if fused else None)
    torch.testing.assert_close(call["gate"], raw if fused else lower_bound * raw.sigmoid())


@pytest.mark.parametrize(
    ("offsets", "error", "message"),
    [([0, 1, 4], ValueError, "fixed-width"), ([0, 5, 10], RuntimeError, "conv checkpoint capacity")],
)
def test_checkpoint_rejects_invalid_layout_before_mutation(
    kda_test_environment: list[dict[str, Any]], offsets: list[int], error: type[Exception], message: str
) -> None:
    conv_cache = torch.ones(4, 2, 6, dtype=torch.bfloat16)
    ssm_cache = torch.ones(20, 1, 2, 2)
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    with pytest.raises(error, match=message):
        _step(backend, offsets, [1, 3])

    assert not kda_test_environment
    assert torch.equal(conv_cache, torch.ones_like(conv_cache))
    assert torch.equal(ssm_cache, torch.ones_like(ssm_cache))


def test_plain_decode_keeps_fused_gate(kda_test_environment: list[dict[str, Any]]) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    _step(backend, [0, 1, 2], [1, 3], has_initial_state=torch.ones(2, dtype=torch.bool))

    (call,) = kda_test_environment
    assert call["op"] == "recurrent"
    assert call["use_gate_in_kernel"] is True
    assert call["q_cu_seq_lens"].tolist() == [0, 1, 2]


def test_varlen_prefill_uses_one_native_convolution(
    kda_test_environment: list[dict[str, Any]], causal_conv1d_reference: list[dict[str, Any]]
) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    _step(backend, [0, 1, 3, 6], [0, 1, 3], prefill=True, has_initial_state=torch.zeros(3, dtype=torch.bool))

    assert len(causal_conv1d_reference) == 1
    assert causal_conv1d_reference[0]["query_start_loc"] == [0, 1, 3, 6]
    assert causal_conv1d_reference[0]["run_mode"] == 0
    (chunk,) = kda_test_environment
    assert chunk["q_cu_seq_lens"] == [0, 1, 3, 6]


@pytest.mark.usefixtures("kda_test_environment")
def test_consecutive_widths_preserve_accepted_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python.attention import kda_linear_attention as kda

    conv_cache = torch.zeros(4, 5, 6, dtype=torch.bfloat16)
    ssm_cache = torch.zeros(16, 1, 2, 2)
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    slots = torch.tensor([3, 1])
    base_indices = slots * 4
    ssm_cache[base_indices] = torch.tensor([1.0, 3.0]).view(2, 1, 1, 1)
    expected_ssm = ssm_cache[base_indices].clone()

    def recurrent_kda(
        query: torch.Tensor,
        *_args: object,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        initial_state: torch.Tensor,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        checkpoint_indices = ssm_state_indices.long()
        initial = initial_state[checkpoint_indices[torch.arange(2), num_accepted_tokens.long() - 1]]
        torch.testing.assert_close(initial, expected_ssm)
        for offset in range(width):
            initial_state.index_copy_(0, checkpoint_indices[:, offset], initial + offset + 1)
        return torch.zeros_like(query), initial_state

    monkeypatch.setattr(kda, "recurrent_kda", recurrent_kda)
    for width, count in ((2, 1), (4, 2), (4, 4)):
        offsets = [0, width, 2 * width]
        _step(backend, offsets, slots, num_accepted_tokens=torch.tensor([count, 1], dtype=torch.int32))
        expected_ssm += torch.tensor([width, 1]).view(2, 1, 1, 1)
