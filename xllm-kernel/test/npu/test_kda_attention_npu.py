# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""KDA numerical/state contracts through the package's prepared public API."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from xllm_kernel.ops.attention.kda import chunk_kda_fwd, recurrent_kda


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial: torch.Tensor,
    lengths: list[int],
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    q, k, v, gate, beta = (t.cpu().float() for t in (q, k, v, gate, beta))
    if normalize:
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
    outputs, final, checkpoints = [], [], []
    offset = 0
    for seq, length in enumerate(lengths):
        state = initial[seq].cpu().float().clone()
        history = []
        for token in range(offset, offset + length):
            state = state * gate[token].exp().unsqueeze(-2)
            delta = (v[token] - (state * k[token].unsqueeze(-2)).sum(-1)) * beta[token].unsqueeze(-1)
            state = state + delta.unsqueeze(-1) * k[token].unsqueeze(-2)
            outputs.append((state * q[token].unsqueeze(-2)).sum(-1) * q.shape[-1] ** -0.5)
            history.append(state.clone())
        final.append(state)
        checkpoints.append(torch.stack(history))
        offset += length
    return torch.stack(outputs), torch.stack(final), checkpoints


def _inputs(tokens: int, heads: int, dim: int) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(211)
    q, k, v = (torch.randn(tokens, heads, dim).bfloat16().npu() for _ in range(3))
    gate = (-torch.rand(tokens, heads, dim) * 0.1).npu()
    beta = torch.rand(tokens, heads).npu()
    return q, k, v, gate, beta


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 129])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("fused_gate", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_chunk_prefill_output_and_readonly_state(tokens: int, dim: int, fused_gate: bool, dtype: torch.dtype) -> None:
    q, k, v, gate, beta = _inputs(tokens, 2, dim)
    q = F.normalize(q.float(), dim=-1).to(dtype)
    k = F.normalize(k.float(), dim=-1).to(dtype)
    v = v.to(dtype)
    initial = (torch.randn(1, 2, dim, dim) * 0.1).npu()
    before = initial.cpu()
    a_log = torch.tensor([-0.5, 0.5]).npu()
    dt_bias = torch.linspace(-1, 1, 2 * dim).npu()
    raw = gate
    if fused_gate:
        gate = -5.0 * torch.sigmoid((raw + dt_bias.view(2, dim)) * a_log.exp().view(2, 1))
    expected, expected_state, _ = _reference(q, k, v, gate, beta, initial, [tokens], False)
    output, state = chunk_kda_fwd(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        (raw if fused_gate else gate).unsqueeze(0),
        beta.unsqueeze(0),
        dim**-0.5,
        initial_state=initial,
        q_cu_seq_lens=[0, tokens],
        a_log=a_log if fused_gate else None,
        dt_bias=dt_bias if fused_gate else None,
        use_gate_in_kernel=fused_gate,
        safe_gate=fused_gate,
    )
    torch.testing.assert_close(output.cpu().squeeze(0).float(), expected, rtol=0.04, atol=0.008)
    torch.testing.assert_close(state.cpu(), expected_state, rtol=0.04, atol=0.02)
    torch.testing.assert_close(initial.cpu(), before, rtol=0, atol=0)
    assert state.data_ptr() != initial.data_ptr()


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("fused_gate", [False, True])
def test_recurrent_varlen_preserves_initial_state(graph: bool, fused_gate: bool) -> None:
    q, k, v, gate, beta = _inputs(5, 2, 128)
    initial = (torch.randn(2, 2, 128, 128) * 0.1).npu()
    before = initial.cpu()
    cu = torch.tensor([0, 2, 5], dtype=torch.int32).npu()
    a_log = torch.tensor([-0.5, 0.5]).npu()
    dt_bias = torch.linspace(-1, 1, 256).npu()
    raw = gate
    if fused_gate:
        gate = -5.0 * torch.sigmoid((raw + dt_bias.view(2, 128)) * a_log.exp().view(2, 1))
    expected, expected_state, _ = _reference(q, k, v, gate, beta, initial, [2, 3], True)

    def _run() -> tuple[torch.Tensor, torch.Tensor]:
        return recurrent_kda(
            q,
            k,
            v,
            raw if fused_gate else gate,
            beta,
            initial_state=initial,
            q_cu_seq_lens=cu,
            a_log=a_log if fused_gate else None,
            dt_bias=dt_bias if fused_gate else None,
            use_gate_in_kernel=fused_gate,
            safe_gate=fused_gate,
        )

    _run()
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        if graph:
            captured = torch.npu.NPUGraph()
            with torch.npu.graph(captured):
                output, state = _run()
            captured.replay()
        else:
            output, state = _run()
    stream.synchronize()
    torch.testing.assert_close(output.cpu().float(), expected, rtol=0.02, atol=0.003)
    torch.testing.assert_close(state.cpu(), expected_state, rtol=0.02, atol=0.003)
    torch.testing.assert_close(initial.cpu(), before, rtol=0, atol=0)
    assert state.data_ptr() != initial.data_ptr()


@pytest.mark.parametrize("graph", [False, True])
def test_verify_replays_changed_slots_lengths_and_accepted_counts(graph: bool) -> None:
    q, k, v, gate, beta = _inputs(5, 2, 128)
    baseline = torch.randn(12, 2, 128, 128) * 0.1
    pool = baseline.npu()
    slots = torch.tensor([[8, 9, 10], [2, 3, 4]], dtype=torch.int32).npu()
    accepted = torch.tensor([2, 1], dtype=torch.int32).npu()
    cu = torch.tensor([0, 2, 5], dtype=torch.int32).npu()

    def _run() -> tuple[torch.Tensor, torch.Tensor]:
        return recurrent_kda(
            q,
            k,
            v,
            gate,
            beta,
            initial_state=pool,
            q_cu_seq_lens=cu,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted,
            inplace_final_state=True,
        )

    _run()
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        if graph:
            captured = torch.npu.NPUGraph()
            with torch.npu.graph(captured):
                output, state = _run()
        for round_index in range(3):
            lengths = [2, 3] if round_index % 2 == 0 else [3, 2]
            slot_values = [[8, 9, 10], [2, 3, 4]] if round_index % 2 == 0 else [[1, 2, 3], [7, 8, 9]]
            counts = [2, 1] if round_index % 2 == 0 else [1, 2]
            pool.copy_(baseline)
            slots.copy_(torch.tensor(slot_values, dtype=torch.int32))
            accepted.copy_(torch.tensor(counts, dtype=torch.int32))
            cu.copy_(torch.tensor([0, lengths[0], 5], dtype=torch.int32))
            selected = torch.stack([baseline[slot_values[s][counts[s] - 1]] for s in range(2)])
            expected, _, checkpoints = _reference(q, k, v, gate, beta, selected, lengths, True)
            expected_pool = baseline.clone()
            for seq, length in enumerate(lengths):
                expected_pool[slot_values[seq][:length]] = checkpoints[seq]
            if graph:
                captured.replay()
            else:
                output, state = _run()
            stream.synchronize()
            torch.testing.assert_close(output.cpu().float(), expected, rtol=0.02, atol=0.003)
            torch.testing.assert_close(pool.cpu(), expected_pool, rtol=0.02, atol=0.003)
            assert state.data_ptr() == pool.data_ptr()


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("gate_mode", ["materialized", "softplus", "safe"])
def test_large_prefill_three_stage_output_and_state(graph: bool, gate_mode: str) -> None:
    # Zero beta has a closed-form recurrence, independent of the chunk algorithm.
    tokens, heads, dim = 8192, 32, 128
    q = torch.full((1, tokens, heads, dim), dim**-0.5, dtype=torch.bfloat16).npu()
    k = q.clone()
    v = torch.zeros_like(q)
    gate_value = -0.001
    if gate_mode == "softplus":
        gate_value = math.log(math.expm1(0.001))
    elif gate_mode == "safe":
        probability = 0.001 / 5
        gate_value = math.log(probability / (1 - probability))
    gate = torch.full(q.shape, gate_value).npu()
    a_log = torch.zeros(heads).npu() if gate_mode != "materialized" else None
    dt_bias = torch.zeros(heads * dim).npu() if gate_mode != "materialized" else None
    beta = torch.zeros(1, tokens, heads).npu()
    initial = torch.full((1, heads, dim, dim), 0.01).npu()

    def _run() -> tuple[torch.Tensor, torch.Tensor]:
        return chunk_kda_fwd(
            q,
            k,
            v,
            gate,
            beta,
            dim**-0.5,
            initial_state=initial,
            q_cu_seq_lens=[0, tokens],
            a_log=a_log,
            dt_bias=dt_bias,
            use_gate_in_kernel=gate_mode != "materialized",
            safe_gate=gate_mode == "safe",
        )

    _run()
    torch.npu.synchronize()
    if graph:
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            output, state = _run()
        captured.replay()
        torch.npu.synchronize()
    else:
        output, state = _run()
    decay = torch.exp(-0.001 * torch.arange(1, tokens + 1).float())
    expected = 0.01 * q[0, 0, 0].cpu().float().sum() * dim**-0.5 * decay
    torch.testing.assert_close(output.cpu()[0, :, 0, 0].float(), expected, rtol=0.04, atol=0.0001)
    torch.testing.assert_close(state.cpu(), torch.full_like(initial.cpu(), 0.01 * decay[-1]), rtol=0.04, atol=1e-6)


def test_prefill_aclgraph_replays_changed_inputs() -> None:
    q, k, v, gate, beta = _inputs(65, 2, 128)
    q = F.normalize(q.float(), dim=-1).bfloat16()
    k = F.normalize(k.float(), dim=-1).bfloat16()
    initial = torch.randn(1, 2, 128, 128).npu() * 0.1

    def _run() -> tuple[torch.Tensor, torch.Tensor]:
        return chunk_kda_fwd(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            gate.unsqueeze(0),
            beta.unsqueeze(0),
            128**-0.5,
            initial_state=initial,
            q_cu_seq_lens=[0, 65],
        )

    _run()
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            output, state = _run()
        for _ in range(2):
            initial.mul_(-0.5)
            q.neg_()
            captured.replay()
            stream.synchronize()
            expected, expected_state, _ = _reference(q, k, v, gate, beta, initial, [65], False)
            torch.testing.assert_close(output.cpu().squeeze(0).float(), expected, rtol=0.04, atol=0.008)
            torch.testing.assert_close(state.cpu(), expected_state, rtol=0.04, atol=0.02)


def test_recurrent_rebinds_fresh_final_state_on_repeated_calls() -> None:
    q, k, v, gate, beta = _inputs(2, 2, 128)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32).npu()
    retained_states = []
    for _ in range(3):
        initial = (torch.randn(2, 2, 128, 128) * 0.1).npu()
        expected, expected_state, _ = _reference(q, k, v, gate, beta, initial, [1, 1], True)
        output, state = recurrent_kda(q, k, v, gate, beta, initial_state=initial, q_cu_seq_lens=cu)
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu().float(), expected, rtol=0.02, atol=0.003)
        torch.testing.assert_close(state.cpu(), expected_state, rtol=0.02, atol=0.003)
        assert state.data_ptr() not in {tensor.data_ptr() for tensor in retained_states}
        retained_states.append(state)
