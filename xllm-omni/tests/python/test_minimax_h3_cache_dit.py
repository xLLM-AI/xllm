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

import os
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

from xllm_omni.python.dit.parallel import SequenceParallel

if TYPE_CHECKING:
    from xllm_omni.python.dit.pipelines.minimax_h3 import MiniMaxH3Pipeline


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


def _pipeline(offload: str) -> "MiniMaxH3Pipeline":
    pytest.importorskip("diffusers", minversion="0.43.0")
    from xllm_omni.python.dit.pipelines.minimax_h3 import MiniMaxH3Pipeline

    return MiniMaxH3Pipeline(
        device="cpu",
        is_driver=True,
        tp_rank=0,
        tp_size=1,
        sp_rank=0,
        sp_size=1,
        vae_rank=0,
        vae_size=1,
        tp_reduce=_identity,
        tp_gather=_identity,
        sp_gather=_identity,
        sp_exchange=_exchange,
        vae_gather=_identity,
        encoder_tp=(0, 1, _identity),
        conditioning_cache_mib=1,
        encoder_offload=offload,
    )


def test_shared_conditioning_retains_only_live_candidates() -> None:
    pipeline = _pipeline("always")

    class Encoder(nn.Module):
        def forward(self, input_ids: torch.Tensor, use_cache: bool) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=torch.ones(1, input_ids.size(1), 5120, dtype=torch.bfloat16))

    pipeline._encoder = Encoder()
    inputs = {"input_ids": torch.ones(1, 64, dtype=torch.long)}
    decisions = iter((False, True))
    assert not pipeline.prepare_conditioning(inputs, "a", ["early"], progress_callback=lambda *_: next(decisions))
    assert not pipeline._conditioning_by_request_id
    assert not pipeline.prepare_conditioning(inputs, "a", ["cancel", "live"])
    pipeline.release_conditioning("cancel")
    assert pipeline.prepare_conditioning({}, "a", ["reuse"], probe=True)
    assert not pipeline.prepare_conditioning(inputs, "b", ["other"])
    assert not pipeline.prepare_conditioning({}, "a", ["missing"], probe=True)
    assert set(pipeline._conditioning_by_request_id) == {"live", "reuse", "other"}
    assert pipeline._conditioning_by_request_id["live"] is pipeline._conditioning_by_request_id["reuse"]


@pytest.mark.parametrize(
    ("offload", "failure", "cancel_at", "cpu_error", "expected"),
    [
        ("always", "move", 0, False, "move cpu"),
        ("always", "callback", 0, False, "move cpu"),
        ("always", "forward", 0, False, "move forward cpu"),
        ("always", "forward", 0, True, "move forward cpu"),
        ("always", "", 1, False, ""),
        ("always", "", 2, False, "move cpu"),
        ("always", "", 2, True, "move cpu"),
        ("always", "", 3, False, "move forward cpu"),
        ("always", "", 0, True, "move forward cpu"),
        ("never", "forward", 0, False, "forward"),
        ("never", "", 1, False, ""),
    ],
)
def test_conditioning_cleanup(
    offload: str, failure: str, cancel_at: int, cpu_error: bool, expected: str
) -> None:
    pipeline = _pipeline(offload)
    events = []
    primary = RuntimeError(failure)
    cleanup = RuntimeError("cpu")

    class Encoder:
        def to(self, device: torch.device) -> None:
            events.append("move")
            if failure == "move":
                raise primary

        def cpu(self) -> None:
            events.append("cpu")
            if cpu_error:
                raise cleanup

        def __call__(self, input_ids: torch.Tensor, use_cache: bool) -> SimpleNamespace:
            events.append("forward")
            if failure == "forward":
                raise primary
            return SimpleNamespace(last_hidden_state=torch.ones(1, input_ids.size(1), 5120, dtype=torch.bfloat16))

    callbacks = 0

    def _progress(step: int, total: int) -> bool:
        nonlocal callbacks
        callbacks += 1
        if callbacks == 2 and failure == "callback":
            raise primary
        return callbacks == cancel_at

    pipeline._encoder = Encoder()
    inputs = {"input_ids": torch.ones(1, 2, dtype=torch.long)}
    if failure or cpu_error:
        with pytest.raises(RuntimeError) as error:
            pipeline.prepare_conditioning(inputs, "a", ["id"], progress_callback=_progress)
        assert error.value is (primary if failure else cleanup)
    else:
        assert not pipeline.prepare_conditioning(inputs, "a", ["id"], progress_callback=_progress)
        assert callbacks == cancel_at
    assert events == expected.split()
    assert not pipeline._conditioning_by_request_id
    assert not pipeline._conditioning_cache


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
@pytest.mark.parametrize("dual_timestep", [False, True])
def test_real_h3_blocks_preserve_uncached_output_and_input(dual_timestep: bool) -> None:
    if find_spec("cache_dit") is None:
        pytest.skip("requires Cache-DiT")
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    from xllm_omni.python.dit.cache_dit.adapters.minimax_h3 import MiniMaxH3CacheStack
    from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

    torch.manual_seed(31)
    device = torch.device("npu:0")
    blocks = (
        nn.ModuleList(
            MiniMaxH3TransformerBlock(
                hidden_size=64,
                num_attention_heads=1,
                attention_head_dim=64,
                ffn_dim=128,
                time_embed_dim=64,
                norm_eps=1e-6,
                qk_norm_eps=1e-6,
            )
            for _ in range(4)
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    sp = SequenceParallel(0, 1, _identity, _exchange)
    stack = MiniMaxH3CacheStack(blocks, sp, None)
    hidden = torch.randn(1, 64, 64, device=device, dtype=torch.bfloat16)
    saved = hidden.clone()
    temb = torch.randn(2 if dual_timestep else 1, 64, device=device, dtype=torch.bfloat16)
    indices = torch.arange(64, device=device) % (6 if dual_timestep else 3)
    rotary = (
        torch.ones(64, 64, device=device, dtype=torch.bfloat16),
        torch.zeros(64, 64, device=device, dtype=torch.bfloat16),
    )
    kwargs = dict(temb=temb, modulation_indices=indices, rotary=rotary, live_rows=64)
    config = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=0,
        residual_diff_threshold=0,
        max_continuous_cached_steps=-1,
        enable_taylorseer=True,
        taylorseer_order=2,
    )
    runtime = CacheDiTRuntime(_identity, 0, 1)
    with torch.no_grad():
        reference = hidden
        for block in blocks:
            reference = block(reference, temb, indices, rotary)
        eager = stack(hidden, **kwargs)
        torch.testing.assert_close(eager, reference, rtol=0.03, atol=0.03)
        runtime.begin_request(stack, config, 5)
        for _ in range(5):
            torch.testing.assert_close(stack(hidden, **kwargs), eager, rtol=0, atol=0)
        stats = runtime.end_request()
        assert stats["stack_calls"] == 5
        assert stats["cached_steps"] == []
        assert stats["block_calls"] == [5] * 4
        torch.testing.assert_close(hidden, saved, rtol=0, atol=0)
        runtime.disable()
        torch.testing.assert_close(stack(hidden, **kwargs), eager, rtol=0, atol=0)
