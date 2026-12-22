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

"""Initialize the real native operators and Python kernels before collection."""

import os
from importlib.util import find_spec

import pytest
import torch

from xllm import xllm_export  # noqa: F401
from xllm.python import configure_mindiesd_ops, initialize_runtime
from xllm.python.platform import current_platform

if current_platform.is_npu() and torch.npu.is_available():
    # Wan tests need the MindIE-SD tiling functions registered before CANN starts.
    if os.environ.get("XLLM_TEST_NPU") == "1" and find_spec("mindiesd") is not None:
        configure_mindiesd_ops()
    # Initialize CANN before kernel registration loads TileLang's TVM.
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.npu.init()

initialize_runtime()


@pytest.fixture
def causal_conv1d_reference(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def native_conv(
        inputs: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
        query_start_loc: list[int],
        activation_mode: int,
        run_mode: int,
    ) -> torch.Tensor:
        calls.append(
            dict(
                weight=weight,
                query_start_loc=query_start_loc,
                activation_mode=activation_mode,
                run_mode=run_mode,
            )
        )
        assert inputs.is_contiguous()
        assert weight.is_contiguous()
        assert state.is_contiguous()
        assert inputs.dtype == weight.dtype == state.dtype
        channels = inputs.shape[-1]
        flat_input = inputs.reshape(-1, channels)
        boundaries = query_start_loc or [sequence * inputs.shape[1] for sequence in range(inputs.shape[0] + 1)]
        output = torch.empty_like(flat_input)
        for sequence, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if start == end:
                continue
            window = torch.cat((state[sequence].float(), flat_input[start:end].float()), dim=0)
            convolved = (
                torch.nn.functional.conv1d(window.t().unsqueeze(0), weight.float().t().unsqueeze(1), groups=channels)
                .squeeze(0)
                .t()
            )
            if activation_mode == 1:
                convolved = torch.nn.functional.silu(convolved)
            output[start:end].copy_(convolved)
            state[sequence].copy_(window[-state.shape[1] :])
        return output.view_as(inputs)

    from xllm.python.attention import kda_linear_attention

    monkeypatch.setattr(kda_linear_attention, "causal_conv1d", native_conv)
    return calls


def _rms_norm(
    value: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """CPU reference for weighted RMSNorm over the last dimension."""
    value_fp32 = value.float()
    variance = value_fp32.square().mean(dim=-1, keepdim=True)
    normalized = value_fp32 * torch.rsqrt(variance + eps)
    return (normalized * weight.float()).to(value.dtype)


def _rms_norm_sigmoid_gated(
    value: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """CPU reference for kernels_npu rms_norm_sigmoid_gated.

    Matches the Triton kernel contract: RMSNorm over the last dim, scaled by
    ``weight`` and gated by ``sigmoid(gate)``. Used by pure-Python model
    tests (glm5_next KDA o_norm) that cannot link the NPU kernels.
    """
    input_dtype = value.dtype
    x = value.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (x * weight.to(torch.float32) * gate.sigmoid()).to(input_dtype)


def _grouped_moe_bf16_reference(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_total_experts: int,
    start_expert_id: int,
    swiglu_limit: float = 0.0,
    router_weight_before_down: bool = False,
) -> torch.Tensor:
    del num_total_experts
    dtype = hidden_states.dtype
    inter = w13.shape[-1] // 2
    gate_w = w13[:, :, :inter].transpose(1, 2).contiguous()
    up_w = w13[:, :, inter:].transpose(1, 2).contiguous()
    down_w = w2.transpose(1, 2).contiguous()
    out_dtype = torch.float32 if router_weight_before_down else dtype
    output = torch.zeros(hidden_states.shape[0], w2.shape[-1], dtype=out_dtype, device=hidden_states.device)
    for slot in range(w13.shape[0]):
        rows, slots = (topk_ids == start_expert_id + slot).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        gate = torch.nn.functional.linear(hidden_states[rows], gate_w[slot]).float()
        up = torch.nn.functional.linear(hidden_states[rows], up_w[slot]).float()
        if 0.0 < swiglu_limit < 1_000_000.0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        activated = torch.nn.functional.silu(gate) * up
        route_weight = topk_weights[rows, slots]
        if router_weight_before_down:
            contribution = torch.nn.functional.linear((activated * route_weight[:, None]).to(dtype), down_w[slot])
            output.index_add_(0, rows, contribution.float())
        else:
            contribution = torch.nn.functional.linear(activated.to(dtype), down_w[slot]).to(dtype)
            output.index_add_(0, rows, (contribution * route_weight[:, None]).to(out_dtype))
    return output


@pytest.fixture(autouse=True)
def _model_cpu_normalization(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.module.__name__.rsplit(".", 1)[-1] not in {
        "test_glm5_next_dsa",
        "test_glm53flash_rms_norm",
        "test_deepseek_v41_model",
    }:
        return
    from xllm.python import kernels

    native_rms_norm = kernels.rms_norm
    native_gated_rms_norm = kernels.rms_norm_sigmoid_gated

    def rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        operation = _rms_norm if value.device.type == "cpu" else native_rms_norm
        return operation(value, weight, eps)

    def gated_rms_norm(value: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        operation = _rms_norm_sigmoid_gated if value.device.type == "cpu" else native_gated_rms_norm
        return operation(value, gate, weight, eps)

    monkeypatch.setattr(kernels, "rms_norm", rms_norm)
    monkeypatch.setattr(kernels, "rms_norm_sigmoid_gated", gated_rms_norm)


@pytest.fixture(autouse=True)
def _v41_cpu_grouped_moe(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.module.__name__.rsplit(".", 1)[-1] != "test_deepseek_v41_model":
        return
    from xllm.python import kernels

    native = getattr(kernels, "grouped_moe_bf16", None)

    def grouped_moe_bf16(hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if hidden_states.device.type == "cpu":
            return _grouped_moe_bf16_reference(hidden_states, *args, **kwargs)
        if native is None:
            raise NotImplementedError("grouped_moe_bf16 is unavailable on this backend")
        return native(hidden_states, *args, **kwargs)

    monkeypatch.setattr(kernels, "grouped_moe_bf16", grouped_moe_bf16, raising=False)
