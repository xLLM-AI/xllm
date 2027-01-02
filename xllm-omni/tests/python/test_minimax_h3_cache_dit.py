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
from dataclasses import replace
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


def _pipeline(offload: str, task_type: str = "fl2va") -> "MiniMaxH3Pipeline":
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
        task_type=task_type,
    )


def test_nondecoder_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "XLLM_H3_QWEN_RESIDENT_LAYERS"
    monkeypatch.delenv(key, raising=False)
    assert not _pipeline("auto")._stage_decoder
    monkeypatch.setenv(key, "0")
    assert not _pipeline("auto")._stage_decoder
    for value in ("", "30", "-1", "off"):
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match=key):
            _pipeline("auto")
    for value in ("30", "nondecoder"):
        monkeypatch.setenv(key, value)
        for policy in ("always", "never"):
            pipeline = _pipeline(policy)
            assert pipeline._offload_encoder == (policy == "always")
            assert not pipeline._stage_decoder

    from xllm_omni.python.dit.pipelines import minimax_h3

    device = SimpleNamespace(type="npu")
    npu = SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=64 << 30))
    monkeypatch.setattr(minimax_h3, "torch", SimpleNamespace(device=lambda _: device, npu=npu))
    protected = _pipeline("auto", "ref2va")
    assert protected._offload_encoder and not protected._stage_decoder


@pytest.mark.parametrize(
    ("option", "cache_bytes", "local_vote", "group_vote", "staged"),
    [
        (None, 0, (1, 0), (4, 0), True),
        (None, 1 << 20, (0, 0), (0, 0), False),
        ("1", 1 << 20, (0, 1), (0, 1), None),
        ("0", 0, (0, 0), (0, 0), False),
        ("1", 0, (1, 0), (4, 0), True),
        (None, 0, (1, 0), (1, 0), None),
        ("1", 0, (1, 0), (3, 0), None),
        ("0", 0, (0, 0), (0, 1), None),
        ("", 0, (0, 1), (0, 1), None),
    ],
)
def test_fasth3_omni_load_vote(
    monkeypatch: pytest.MonkeyPatch,
    option: str | None,
    cache_bytes: int,
    local_vote: tuple[int, int],
    group_vote: tuple[int, int],
    staged: bool | None,
) -> None:
    key = "XLLM_FASTH3_OMNI_STAGE_DECODER"
    if option is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, option)
    monkeypatch.delenv("XLLM_H3_QWEN_RESIDENT_LAYERS", raising=False)
    pipeline = _pipeline("auto", "ref2va")
    from xllm_omni.python.dit import minimax_h3_conditioning
    from xllm_omni.python.dit.pipelines import minimax_h3

    events = []

    def reduce(votes: torch.Tensor) -> torch.Tensor:
        assert tuple(votes.tolist()) == local_vote
        events.append("vote")
        return votes.new_tensor(group_vote)

    # Emulate the protected four-rank topology without initializing device groups.
    pipeline._offload_encoder = True
    pipeline._conditioning_cache_budget_bytes = cache_bytes
    pipeline._tp = replace(pipeline._tp, size=2)
    pipeline._sp = replace(pipeline._sp, size=2)
    pipeline._tiles = replace(pipeline._tiles, size=4)
    pipeline._encoder_tp = (0, 4, reduce)
    monkeypatch.setattr(minimax_h3, "load_fasth3", lambda *_: minimax_h3.FastH3.OMNI)
    monkeypatch.setattr(minimax_h3_conditioning, "load_parallel_encoder", lambda *_: events.append("load"))
    monkeypatch.setattr(pipeline, "_place_nondecoder", lambda _: events.append("place"))
    if staged is None:
        with pytest.raises(ValueError, match=key):
            pipeline.load_component("text_encoder", "text_encoder", [])
        assert events == ["vote"]
    else:
        pipeline.load_component("text_encoder", "text_encoder", [])
        assert pipeline._offload_encoder and pipeline._stage_decoder is staged
        assert events == (["vote", "load", "place"] if staged else ["vote", "load"])


def test_nondecoder_conditioning_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLLM_H3_QWEN_RESIDENT_LAYERS", "nondecoder")
    pipeline = _pipeline("auto")
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

    from xllm_omni.python.dit import minimax_h3_conditioning

    class Encoder(nn.Module):
        def forward(self, input_ids: torch.Tensor, use_cache: bool) -> SimpleNamespace:
            hidden = self.language_model(input_ids, use_cache=use_cache).last_hidden_state
            return SimpleNamespace(last_hidden_state=hidden.repeat(1, 1, 5120 // hidden.size(-1)))

    config = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
    )
    encoder = Encoder()
    encoder.visual = nn.Identity()
    text = encoder.language_model = Qwen3VLTextModel(config).eval().bfloat16().requires_grad_(False)
    text.norm = nn.Identity()
    first, second = text.layers
    first.mlp.up_proj.weight = first.mlp.gate_proj.weight
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    expected = encoder(**inputs, use_cache=False).last_hidden_state
    monkeypatch.setattr(minimax_h3_conditioning, "load_parallel_encoder", lambda *_: encoder)
    pipeline.load_component("text_encoder", "", [])
    originals = dict(text.layers.named_parameters(remove_duplicate=False))
    events = []

    def check(active: nn.Module | None = None) -> None:
        for index, layer in enumerate(text.layers):
            for name, weight in layer.named_parameters(remove_duplicate=False):
                assert (weight is originals[f"{index}.{name}"]) == (layer is not active)
        assert first.mlp.up_proj.weight is first.mlp.gate_proj.weight

    def observe(layer: nn.Module, args: tuple, output: torch.Tensor | None = None) -> None:
        check(layer)
        events.append((layer, output is not None))

    def fail_copy(*args: object, **kwargs: object) -> None:
        assert first.mlp.gate_proj.weight is not originals["0.mlp.gate_proj.weight"]
        raise RuntimeError("partial transfer")

    def fail_forward(*args: object, **kwargs: object) -> None:
        check(second)
        raise RuntimeError("forward failed")

    for layer in text.layers:
        layer.register_forward_pre_hook(observe)
        layer.register_forward_hook(observe)
    with monkeypatch.context() as patch:
        patch.setattr(first.mlp.down_proj.weight, "to", fail_copy)
        with pytest.raises(RuntimeError, match="partial transfer"):
            pipeline.prepare_conditioning(inputs, "a", ["id"])
    check()
    assert not events
    with monkeypatch.context() as patch:
        patch.setattr(second.mlp, "forward", fail_forward)
        with pytest.raises(RuntimeError, match="forward failed"):
            pipeline.prepare_conditioning(inputs, "a", ["id"])
    check()
    assert events == [(first, False), (first, True), (second, False)]
    assert not pipeline._conditioning_by_request_id and not pipeline._conditioning_cache
    events.clear()
    assert not pipeline.prepare_conditioning(inputs, "a", ["id"])
    assert torch.equal(pipeline._conditioning_by_request_id["id"], expected)
    assert events == [(first, False), (first, True), (second, False), (second, True)]
    check()
    for layer in text.layers:
        assert len(layer._forward_pre_hooks) == len(layer._forward_hooks) == 1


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
def test_conditioning_cleanup(offload: str, failure: str, cancel_at: int, cpu_error: bool, expected: str) -> None:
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
