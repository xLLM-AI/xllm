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

import sys
import types
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch

if TYPE_CHECKING:
    from xllm.python.layers.kda import KdaForgetGate


def _backend_for_linear_cache(
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
) -> Any:
    from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend

    backend = object.__new__(NpuPagedAttentionBackend)
    backend._kv_caches = [SimpleNamespace(conv=conv_cache, ssm=ssm_cache)]
    backend._shared_kv_layout = None
    backend._kda_checkpoint_stride = ssm_cache.shape[0] // conv_cache.shape[0]
    backend._kda_checkpoint_offsets = {}
    return backend


def _kda_inputs(lower_bound: float = -5.0) -> tuple[int, torch.Tensor, "KdaForgetGate", str]:
    from xllm.python.layers.kda import KdaForgetGate

    return 0, torch.ones(3, 6, dtype=torch.bfloat16), KdaForgetGate(2, 1, lower_bound), "silu"


@pytest.fixture
def kda_test_environment(
    monkeypatch: pytest.MonkeyPatch, causal_conv1d_reference: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    torch_npu = types.ModuleType("torch_npu")
    torch_npu.npu = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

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


def test_merged_spec_verify_uses_remapped_state_indices(
    kda_test_environment: list[dict[str, Any]],
) -> None:
    conv_cache = torch.arange(4 * 3 * 6, dtype=torch.bfloat16).reshape(4, 3, 6)
    ssm_cache = torch.arange(16 * 1 * 2 * 2, dtype=torch.float32).reshape(16, 1, 2, 2)
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    backend._metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        has_initial_state=None,
        linear_state_indices=torch.tensor([1, 3], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 2, 4], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 2, 4],
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
    )

    output = backend.execute_linear(
        torch.ones(1, 6, 4, dtype=torch.bfloat16),
        torch.ones(1, 4, 1, dtype=torch.float32),
        *_kda_inputs(),
        raw_gate_proj=torch.zeros(1, 4, 1, 2, dtype=torch.float32),
    )

    assert output.shape == (1, 4, 1, 2)
    (verify_call,) = kda_test_environment
    assert verify_call["op"] == "recurrent"
    assert verify_call["inplace_final_state"] is True
    assert verify_call["use_gate_in_kernel"] is False
    assert verify_call["use_beta_sigmoid_in_kernel"] is False
    assert torch.equal(verify_call["gate"], torch.full((4, 1, 2), -2.5))
    assert torch.equal(verify_call["beta"], torch.ones(4, 1))
    assert verify_call["ssm_state_indices"].tolist() == [
        [4, 5, 6, 7],
        [12, 13, 14, 15],
    ]
    assert verify_call["cu_seqlens"].tolist() == [0, 2, 4]
    assert verify_call["num_accepted_tokens"].tolist() == [1, 1]


@pytest.mark.usefixtures("kda_test_environment")
def test_execute_linear_prefill_reads_source_and_writes_live() -> None:
    conv_cache = torch.arange(4 * 2 * 6, dtype=torch.bfloat16).reshape(4, 2, 6)
    ssm_cache = torch.arange(4 * 1 * 2 * 2, dtype=torch.float32).reshape(4, 1, 2, 2)
    original_conv = conv_cache.clone()
    original_ssm = ssm_cache.clone()
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    backend._metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        linear_state_indices=torch.tensor([3], dtype=torch.int32),
        linear_state_read_indices=torch.tensor([1], dtype=torch.int32),
        has_initial_state=torch.tensor([1], dtype=torch.int64),
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
    )

    output = backend.execute_linear(
        torch.ones(1, 6, 1, dtype=torch.bfloat16),
        torch.ones(1, 1, 1, dtype=torch.float32),
        *_kda_inputs(),
        raw_gate_proj=torch.zeros(1, 1, 1, 2, dtype=torch.float32),
    )

    assert output.shape == (1, 1, 1, 2)
    assert torch.equal(conv_cache[:3], original_conv[:3])
    assert torch.equal(ssm_cache[:3], original_ssm[:3])
    assert not torch.equal(conv_cache[3], original_conv[3])
    assert torch.equal(ssm_cache[3], original_ssm[1] + 200)


@pytest.mark.parametrize(("lower_bound", "fused"), [(-5.0, True), (-6.0, False)])
def test_prefill_gate_fusion_boundary(
    kda_test_environment: list[dict[str, Any]], lower_bound: float, fused: bool
) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    backend._metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        linear_state_indices=torch.tensor([0], dtype=torch.int32),
        has_initial_state=torch.tensor([False]),
    )
    raw = torch.full((1, 1, 1, 2), 0.5)
    backend.execute_linear(
        torch.ones(1, 6, 1, dtype=torch.bfloat16),
        torch.ones(1, 1, 1),
        *_kda_inputs(lower_bound),
        raw_gate_proj=raw,
    )
    (call,) = kda_test_environment
    assert call["use_gate_in_kernel"] is fused
    assert call.get("lower_bound") == (lower_bound if fused else None)
    torch.testing.assert_close(call["gate"], raw if fused else lower_bound * raw.sigmoid())


@pytest.mark.parametrize(
    ("offsets", "error", "message"),
    [([0, 1, 4], ValueError, "fixed-width"), ([0, 5, 10], RuntimeError, "conv checkpoint capacity")],
)
def test_verify_rejects_invalid_layout_before_mutation(
    kda_test_environment: list[dict[str, Any]], offsets: list[int], error: type[Exception], message: str
) -> None:
    conv_cache = torch.ones(4, 2, 6, dtype=torch.bfloat16)
    ssm_cache = torch.ones(20, 1, 2, 2)
    backend = _backend_for_linear_cache(conv_cache, ssm_cache)
    backend._metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        has_initial_state=None,
        linear_state_indices=torch.tensor([1, 3], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor(offsets, dtype=torch.int32),
        q_cu_seq_lens_host_values=offsets,
    )
    tokens = offsets[-1]
    with pytest.raises(error, match=message):
        backend.execute_linear(
            torch.ones(1, 6, tokens, dtype=torch.bfloat16),
            torch.ones(1, tokens, 1),
            *_kda_inputs(),
            raw_gate_proj=torch.zeros(1, tokens, 1, 2),
        )

    assert not kda_test_environment
    assert torch.equal(conv_cache, torch.ones_like(conv_cache))
    assert torch.equal(ssm_cache, torch.ones_like(ssm_cache))


def test_plain_decode_keeps_fused_gate_without_verify_state(kda_test_environment: list[dict[str, Any]]) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    backend._metadata = SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        has_initial_state=torch.ones(2, dtype=torch.bool),
        linear_state_indices=torch.tensor([1, 3], dtype=torch.int32),
        q_cu_seq_lens=torch.arange(3, dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 1, 2],
    )

    output = backend.execute_linear(
        torch.ones(1, 6, 2, dtype=torch.bfloat16),
        torch.ones(1, 2, 1),
        *_kda_inputs(),
        raw_gate_proj=torch.zeros(1, 2, 1, 2),
    )

    assert output.shape == (1, 2, 1, 2)
    (call,) = kda_test_environment
    assert call["op"] == "recurrent"
    assert call["use_gate_in_kernel"] is True
    assert call["cu_seqlens"].tolist() == [0, 1, 2]


def test_varlen_prefill_uses_one_native_convolution(
    kda_test_environment: list[dict[str, Any]], causal_conv1d_reference: list[dict[str, Any]]
) -> None:
    backend = _backend_for_linear_cache(torch.zeros(4, 2, 6, dtype=torch.bfloat16), torch.zeros(4, 1, 2, 2))
    backend._metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        linear_state_indices=torch.tensor([0, 1, 3], dtype=torch.int32),
        has_initial_state=torch.zeros(3, dtype=torch.bool),
        q_cu_seq_lens=torch.tensor([0, 1, 3, 6], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, 1, 3, 6],
    )

    output = backend.execute_linear(
        torch.ones(1, 6, 6, dtype=torch.bfloat16),
        torch.ones(1, 6, 1),
        *_kda_inputs(),
        raw_gate_proj=torch.zeros(1, 6, 1, 2),
    )

    assert output.shape == (1, 6, 1, 2)
    assert len(causal_conv1d_reference) == 1
    assert causal_conv1d_reference[0]["query_start_loc"] == [0, 1, 3, 6]
    assert causal_conv1d_reference[0]["run_mode"] == 0
    assert [call["op"] for call in kda_test_environment] == ["chunk"] * 3
    assert [call["cu_seqlens"] for call in kda_test_environment] == [[0, 1], [0, 2], [0, 3]]


@pytest.mark.usefixtures("kda_test_environment")
def test_consecutive_verify_widths_preserve_accepted_state(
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
        backend._metadata = SimpleNamespace(
            is_prefill=False,
            is_chunked_prefill=False,
            has_initial_state=None,
            linear_state_indices=slots,
            q_cu_seq_lens=torch.tensor(offsets, dtype=torch.int32),
            q_cu_seq_lens_host_values=offsets,
            num_accepted_tokens=torch.tensor([count, 1], dtype=torch.int32),
        )
        backend.execute_linear(
            torch.ones(1, 6, 2 * width, dtype=torch.bfloat16),
            torch.ones(1, 2 * width, 1),
            *_kda_inputs(),
            raw_gate_proj=torch.zeros(1, 2 * width, 1, 2),
        )
        expected_ssm += torch.tensor([width, 1]).view(2, 1, 1, 1)
