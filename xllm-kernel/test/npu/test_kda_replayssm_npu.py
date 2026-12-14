# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""NPU numerical, ACLGraph, and guard tests for KDA ReplaySSM kernels."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from xllm_kernel.ops.attention.kda import (
    build_kda_replayssm_state_indices,
    kda_replayssm_correction_fold,
    kda_replayssm_verify_record,
    recurrent_kda,
)
from xllm_kernel.ops.attention.kda.replayssm import has_kda_replayssm

_HEADS = 8
_DIM = 128
_WINDOW = 8
_SCALE = _DIM**-0.5


@pytest.fixture(scope="module", autouse=True)
def _prepare_replayssm_ops() -> None:
    import torch_npu
    from xllm_kernel import _ascendc_opp, initialize  # noqa: F401
    from xllm_kernel.runtime import _prepared

    torch_npu.npu.init()
    if _prepared is None:
        ops = ["recurrent_kda"]
        if has_kda_replayssm():
            ops.extend(("kda_replayssm_verify_record", "kda_replayssm_correction_fold"))
        initialize(device="npu", operations=tuple(ops))


def _require_replayssm() -> None:
    if not torch.npu.get_device_name().lower().startswith("ascend910_93"):
        pytest.skip("KDA ReplaySSM kernels require Ascend 910_93")
    if not has_kda_replayssm():
        pytest.skip("KDA ReplaySSM AscendC OPP symbols are not built")


def _reference_fold(
    before: tuple[torch.Tensor, ...],
    records: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    slots: list[int],
    accepted: list[int],
) -> tuple[torch.Tensor, ...]:
    result = tuple(state.clone() for state in before)
    for state, (keys, corrections, decays) in zip(result, records, strict=True):
        for slot, count in zip(slots, accepted, strict=True):
            if 0 <= slot < state.shape[0]:
                for token in range(min(max(count, 0), _WINDOW)):
                    state[slot].mul_(decays[slot, token].unsqueeze(1))
                    state[slot].addcmul_(
                        corrections[slot, token].unsqueeze(-1),
                        keys[slot, token].unsqueeze(-2),
                    )
    return result


def test_build_kda_replayssm_state_indices_rejects_duplicate_live_slots() -> None:
    with pytest.raises(ValueError, match="duplicate ReplaySSM slot 1"):
        build_kda_replayssm_state_indices([1, 1])

    indices = build_kda_replayssm_state_indices([1, None, -1, 0])
    assert torch.equal(indices, torch.tensor([1, -1, -1, 0], dtype=torch.int32))


@pytest.mark.parametrize("graph_mode", (False, True), ids=("dense-eager", "packed-graph"))
@torch.inference_mode()
def test_verify_record_and_fold_match_recurrent_kda(graph_mode: bool) -> None:
    _require_replayssm()
    batch = 9
    slots = batch + 2
    tokens = batch * _WINDOW
    features = _HEADS * _DIM
    generator = torch.Generator().manual_seed(20261115)

    packed = torch.randn(tokens, 3 * features, generator=generator).bfloat16().npu()
    qkv = [t.view(tokens, _HEADS, _DIM) for t in packed.split(features, dim=-1)]
    query, key, value = qkv if graph_mode else [t.contiguous() for t in qkv]
    query[0].zero_()
    key[0].zero_()
    gate = torch.randn(tokens, _HEADS, _DIM, generator=generator).bfloat16().npu()
    beta = torch.randn(tokens, _HEADS, generator=generator).bfloat16().npu()
    a_log = torch.randn(_HEADS, generator=generator).npu()
    dt_bias = torch.randn(features, generator=generator).npu()
    original = (torch.randn(slots, _HEADS, _DIM, _DIM, generator=generator) * 0.01).npu()
    readonly_state = original.clone()
    folded_state = original.clone()
    native_pool = original.repeat_interleave(_WINDOW, dim=0)
    record_shape = (slots, _WINDOW, _HEADS, _DIM)
    norm_keys, corrections, decays = [torch.full(record_shape, 42.0, device="npu") for _ in range(3)]
    indices = build_kda_replayssm_state_indices(range(1, batch + 1)).npu()
    accepted = torch.ones(batch, dtype=torch.int32, device="npu")
    checkpoints = indices[:, None] * _WINDOW + torch.arange(_WINDOW, dtype=torch.int32, device="npu")[None, :]
    starts = (torch.arange(batch + 1, dtype=torch.int32) * _WINDOW).npu()
    prior_accepted = torch.ones_like(accepted)

    def verify() -> torch.Tensor:
        return kda_replayssm_verify_record(
            query,
            key,
            value,
            gate,
            beta,
            readonly_state,
            a_log,
            dt_bias,
            indices,
            norm_keys,
            corrections,
            decays,
            _SCALE,
        )

    def native() -> torch.Tensor:
        out, _ = recurrent_kda(
            query,
            key,
            value,
            gate,
            beta,
            initial_state=native_pool,
            cu_seqlens=starts,
            ssm_state_indices=checkpoints,
            num_accepted_tokens=prior_accepted,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=_SCALE,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            state_v_first=True,
        )
        return out

    def fold() -> None:
        kda_replayssm_correction_fold([folded_state], [norm_keys], [corrections], [decays], indices, accepted)

    graphs: dict[str, torch.npu.NPUGraph] = {}
    outputs: dict[str, torch.Tensor] = {}
    if graph_mode:
        for name, launch in (("verify", verify), ("native", native), ("fold", fold)):
            launch()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                res = launch()
                if res is not None:
                    outputs[name] = res
            graphs[name] = graph

    for iteration in range(4):
        original.copy_(torch.randn(original.shape, generator=generator) * 0.01)
        readonly_state.copy_(original)
        folded_state.copy_(original)
        native_pool.copy_(original.repeat_interleave(_WINDOW, dim=0))
        selected = [(slot + iteration) % slots for slot in range(batch, 0, -1)]
        indices.copy_(build_kda_replayssm_state_indices(selected))
        checkpoints.copy_(indices[:, None] * _WINDOW + torch.arange(_WINDOW, dtype=torch.int32, device="npu")[None, :])
        accepted.copy_((torch.arange(batch, dtype=torch.int32) + iteration) % (_WINDOW + 1))
        prior_accepted.fill_(1)
        beta.copy_(torch.randn(beta.shape, generator=generator).bfloat16())
        beta[0].fill_(-30)
        beta[1].fill_(30)
        for rec in (norm_keys, corrections, decays):
            rec.fill_(42.0)

        for name, launch in (("verify", verify), ("native", native), ("fold", fold)):
            if graph_mode:
                graphs[name].replay()
            else:
                res = launch()
                if res is not None:
                    outputs[name] = res
        torch.npu.synchronize()

        assert torch.equal(
            outputs["verify"].cpu().view(torch.int16).reshape(-1),
            outputs["native"].cpu().view(torch.int16).reshape(-1),
        )
        assert torch.equal(readonly_state.cpu().view(torch.int32), original.cpu().view(torch.int32))
        committed = accepted > 0
        expected = original.clone()
        if committed.any():
            committed_slots = indices[committed].to(torch.int64)
            source_rows = committed_slots * _WINDOW + accepted[committed].to(torch.int64) - 1
            expected.index_copy_(0, committed_slots, native_pool.index_select(0, source_rows))
        assert torch.equal(folded_state.cpu().view(torch.int32), expected.cpu().view(torch.int32))

    # Multi-step chaining: fold output feeds next verify step directly.
    readonly_state.copy_(original)
    folded_state.copy_(original)
    native_pool.copy_(original.repeat_interleave(_WINDOW, dim=0))
    prior_accepted.fill_(1)
    for chain_step in range(3):
        accepted.copy_((torch.arange(batch, dtype=torch.int32) + chain_step + 2) % _WINDOW + 1)
        for name, launch in (("verify", verify), ("native", native), ("fold", fold)):
            if graph_mode:
                graphs[name].replay()
            else:
                res = launch()
                if res is not None:
                    outputs[name] = res
        torch.npu.synchronize()
        assert torch.equal(
            outputs["verify"].cpu().view(torch.int16).reshape(-1),
            outputs["native"].cpu().view(torch.int16).reshape(-1),
        )
        source_rows = indices.to(torch.int64) * _WINDOW + accepted.to(torch.int64) - 1
        expected = readonly_state.clone()
        expected.index_copy_(0, indices.to(torch.int64), native_pool.index_select(0, source_rows))
        assert torch.equal(folded_state.cpu().view(torch.int32), expected.cpu().view(torch.int32))
        readonly_state.copy_(folded_state)
        prior_accepted.copy_(accepted)


@torch.inference_mode()
def test_multi_layer_correction_fold_exact_reference_and_bounds() -> None:
    _require_replayssm()
    generator = torch.Generator().manual_seed(82)

    def fractions(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(-3, 4, shape, generator=generator).float().mul_(0.125)

    capacities = (3, 5)
    originals = tuple(fractions((cap, _HEADS, _DIM, _DIM)) for cap in capacities)
    records = tuple(
        (
            fractions((cap, _WINDOW, _HEADS, _DIM)),
            fractions((cap, _WINDOW, _HEADS, _DIM)),
            torch.randint(1, 3, (cap, _WINDOW, _HEADS, _DIM), generator=generator).float().mul_(0.5),
        )
        for cap in capacities
    )
    states = [s.npu() for s in originals]
    keys, corrections, decays = (list(group) for group in zip(*(tuple(t.npu() for t in layer) for layer in records)))
    logical_slots = [-1, 2, 4]
    indices = torch.tensor(logical_slots, dtype=torch.int32, device="npu")
    accepted = torch.tensor([2, 7, 9], dtype=torch.int32, device="npu")

    kda_replayssm_correction_fold(states, keys, corrections, decays, indices, accepted)
    # Empty batch must be a safe no-op.
    empty = indices[:0]
    kda_replayssm_correction_fold(states, keys, corrections, decays, empty, empty)
    torch.npu.synchronize()

    expected = _reference_fold(originals, records, logical_slots, [2, 7, 9])
    for actual, ref in zip(states, expected, strict=True):
        assert torch.equal(actual.cpu().view(torch.int32), ref.view(torch.int32))


def _launch_with_blocked_state(operation: str) -> None:
    import resource

    import torch_npu
    from xllm_kernel import _ascendc_opp, initialize  # noqa: F401

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    torch_npu.npu.init()
    initialize(
        device="npu",
        operations=("kda_replayssm_verify_record", "kda_replayssm_correction_fold"),
    )
    torch_npu.npu.config.allow_internal_format = True
    nc1hwc0 = 3
    state = torch_npu.empty_with_format((2, _HEADS, _DIM, _DIM), dtype=torch.float32, device="npu", acl_format=nc1hwc0)
    keys, corrections, decays = [torch.empty((2, _WINDOW, _HEADS, _DIM), device="npu") for _ in range(3)]
    indices = torch.tensor([1], dtype=torch.int32, device="npu")
    if operation == "verify":
        qkv = torch.empty((_WINDOW, _HEADS, _DIM), dtype=torch.bfloat16, device="npu")
        beta = torch.empty((_WINDOW, _HEADS), dtype=torch.bfloat16, device="npu")
        a_log = torch.empty(_HEADS, device="npu")
        dt_bias = torch.empty(_HEADS * _DIM, device="npu")
        kda_replayssm_verify_record(
            qkv, qkv, qkv, qkv, beta, state, a_log, dt_bias, indices, keys, corrections, decays, _SCALE
        )
    else:
        kda_replayssm_correction_fold([state], [keys], [corrections], [decays], indices, indices)
    torch.npu.synchronize()


@pytest.mark.parametrize("operation", ("verify", "fold"))
def test_replayssm_rejects_blocked_npu_format(operation: str, tmp_path: Path) -> None:
    _require_replayssm()
    log_path = tmp_path / f"blocked-{operation}.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy, sys; runpy.run_path(sys.argv[1])['_launch_with_blocked_state'](sys.argv[2])",
                str(Path(__file__).resolve()),
                operation,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert result.returncode == -signal.SIGABRT, log_text
    assert "ReplaySSM requires base NPU storage format" in log_text


@torch.inference_mode()
def test_verify_record_subnormal_and_zero_keys_finite_and_normalized() -> None:
    _require_replayssm()
    slots = 2
    tokens = _WINDOW
    features = _HEADS * _DIM
    generator = torch.Generator().manual_seed(20261117)
    query = torch.randn(tokens, _HEADS, _DIM, generator=generator).bfloat16().npu()
    key = torch.randn(tokens, _HEADS, _DIM, generator=generator).bfloat16().npu()
    value = torch.randn(tokens, _HEADS, _DIM, generator=generator).bfloat16().npu()
    gate = torch.randn(tokens, _HEADS, _DIM, generator=generator).bfloat16().npu()
    beta = torch.randn(tokens, _HEADS, generator=generator).bfloat16().npu()
    a_log = torch.randn(_HEADS, generator=generator).npu()
    dt_bias = torch.randn(features, generator=generator).npu()
    state = (torch.randn(slots, _HEADS, _DIM, _DIM, generator=generator) * 0.01).npu()

    # Exact zero, small normal (2^-14), and underflow (2^-80 -> 0 in BF16) keys.
    query[0].zero_()
    key[0].zero_()
    key[1].zero_()
    key[1, :, _DIM // 2] = 2**-14
    key[2].fill_(2**-80)

    norm_keys, corrections, decays = [torch.full((slots, _WINDOW, _HEADS, _DIM), 42.0, device="npu") for _ in range(3)]
    indices = build_kda_replayssm_state_indices([1]).npu()
    output = kda_replayssm_verify_record(
        query, key, value, gate, beta, state, a_log, dt_bias, indices, norm_keys, corrections, decays, _SCALE
    )
    torch.npu.synchronize()
    assert torch.isfinite(output).all()
    assert torch.isfinite(norm_keys[1]).all()
    assert torch.count_nonzero(output[0]) == 0
    assert torch.count_nonzero(norm_keys[1, 0]) == 0
    # 2^-80 squares to 0 in FP32 (underflow); magnitude==0 leaves the vector finite & unscaled.
    assert torch.equal(norm_keys[1, 2].cpu(), key[2].float().cpu())
    # Token 1 has a single non-zero coordinate 2^-14; exact L2 norm maps it to 1.0.
    assert torch.allclose(norm_keys[1, 1, :, _DIM // 2].cpu(), torch.ones(_HEADS), atol=1e-5, rtol=1e-5)
    # Untouched slot 0 remains intact.
    assert torch.all(norm_keys[0].cpu() == 42.0)
