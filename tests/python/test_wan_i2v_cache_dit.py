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

import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from xllm.python.dit.models.transformers.wan_i2v import (
    WanI2VBlock,
    WanI2VTransformer,
    WanRainFusionConfig,
    _WanAttentionProcessor,
)
from xllm.python.dit.parallel import SequenceParallel
from xllm.python.dit.pipelines.wan_i2v import WanI2VPipeline


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


def _reference_modulation(states: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    normalized = torch.nn.functional.layer_norm(states.float(), (states.shape[-1],), eps=eps)
    return (normalized * (1 + scale) + shift).type_as(states)


def _reference_gated_residual(states: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (states.float() + branch.float() * gate).type_as(states)


def _make_pipeline(device: torch.device) -> tuple[WanI2VPipeline, WanI2VTransformer]:
    pytest.importorskip("cache_dit")
    if device.type == "npu" and os.environ.get("XLLM_TEST_NPU") != "1":
        pytest.skip("requires an idle NPU")
    torch.manual_seed(31)
    dtype = torch.bfloat16 if device.type == "npu" else torch.float32
    model = (
        WanI2VTransformer(
            in_channels=36,
            out_channels=16,
            num_attention_heads=1,
            attention_head_dim=128,
            text_dim=32,
            freq_dim=16,
            ffn_dim=256,
            num_layers=4,
            image_dim=8,
            added_kv_proj_dim=128,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    # The checkpoint loader materializes non-persistent RoPE buffers in FP32.
    model.rope.float()
    model.blocks = torch.nn.ModuleList(
        WanI2VBlock(block, _reference_modulation, _reference_gated_residual) for block in model.blocks
    )
    sp = SequenceParallel(0, 1, _identity, _exchange)
    model._sp = sp
    if device.type == "npu":
        from xllm_kernel.ops.positional_encoding._triton.wan_rotary_mul import wan_rotary_mul

        for block in model.blocks:
            block.attn1.set_processor(_WanAttentionProcessor(sp, rotary=wan_rotary_mul))
            block.attn2.set_processor(_WanAttentionProcessor(sp))
    pipeline = WanI2VPipeline(
        str(device), True, 0, 1, 0, 1, 0, 1, _identity, _identity, _identity, _exchange, _identity
    )
    pipeline._pipeline = SimpleNamespace(transformer=model)
    pipeline.set_cache_reduce_mean(_identity)
    return pipeline, model


@pytest.mark.parametrize("do_cfg", [False, True])
@pytest.mark.parametrize("device_name", ["cpu", "npu:0"])
def test_wan_cache_lifecycle_and_cfg_isolation(do_cfg: bool, device_name: str) -> None:
    device = torch.device(device_name)
    pipeline, model = _make_pipeline(device)
    dtype = model.dtype
    hidden = torch.randn(1, 36, 1, 4, 4, device=device, dtype=dtype)
    saved = hidden.clone()
    kwargs = dict(
        hidden_states=hidden,
        timestep=torch.ones(1, device=device, dtype=dtype),
        encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=dtype),
        encoder_hidden_states_image=torch.randn(1, 257, 8, device=device, dtype=dtype),
        negative_encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=dtype) if do_cfg else None,
        guidance_scale=5.0 if do_cfg else 1.0,
        return_dict=False,
    )
    parameters: dict[str, Any] = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=1,
        residual_diff_threshold=0.24,
        max_continuous_cached_steps=3,
        enable_taylorseer=True,
        taylorseer_order=2,
    )
    branches = ("positive", "negative") if do_cfg else ("positive",)
    cached_results = []
    self_attention_calls = 0

    def count_self_attention(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        nonlocal self_attention_calls
        self_attention_calls += 1

    handle = model.blocks[0].attn1.register_forward_pre_hook(count_self_attention)
    with torch.no_grad():
        block_inputs = model.patch_embedding(hidden).flatten(2).transpose(1, 2)

        def check_cache_input(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            # Fn measures whole-block residuals, including shared self-attention.
            torch.testing.assert_close(args[0], block_inputs, rtol=0, atol=0)

        reference = model(**kwargs)[0]
        # Off -> forced compute -> on -> off -> on exercises real library
        # mounting, unmounting and per-request residual/derivative resets.
        for enabled, threshold in ((True, 0.0), (True, 0.24), (False, 0.24), (True, 0.24)):
            generation = dict(
                enable_cache_dit=enabled, cache_dit_params=parameters | {"residual_diff_threshold": threshold}
            )
            pipeline._begin_cache_request(generation, 6, do_cfg)
            checks = [stack.register_forward_pre_hook(check_cache_input) for stack in model.cache_stacks.values()]
            outputs = [model(**kwargs)[0] for _ in range(6)]
            for check in checks:
                check.remove()
            if not enabled or threshold == 0:
                for output in outputs:
                    torch.testing.assert_close(output, reference, rtol=0, atol=0)
            if enabled:
                stats = {branch: pipeline._cache_runtimes[branch].end_request() for branch in branches}
                for branch in branches:
                    assert stats[branch]["stack_calls"] == 6
                    assert stats[branch]["block_calls"][0] == 6
                    assert bool(stats[branch]["cached_steps"]) == (threshold > 0)
                if threshold > 0:
                    # With fixed inputs the cached residual is exact. A CFG
                    # history shared across branches would change this output.
                    torch.testing.assert_close(outputs[-1], reference, rtol=0.03, atol=0.03)
                    cached_results.append((outputs, stats))
                if do_cfg:
                    positive = pipeline._cache_stacks["positive"]
                    negative = pipeline._cache_stacks["negative"]
                    assert positive._context_manager is not negative._context_manager
                    assert positive.blocks[0].block is negative.blocks[0].block
            torch.testing.assert_close(hidden, saved, rtol=0, atol=0)
        pipeline._begin_cache_request(dict(enable_cache_dit=False), 6, do_cfg)
    handle.remove()
    assert self_attention_calls == 25
    assert cached_results[0][1] == cached_results[1][1]
    for actual, expected in zip(cached_results[0][0], cached_results[1][0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_wan_rainfusion_options() -> None:
    parse = WanRainFusionConfig.from_options
    assert parse(version="sparse_attention", sparsity=0.8, start_step=12) == WanRainFusionConfig("rf_v3", 0.8, 12)
    assert parse(version="rain_fusion", sparsity=0.5, start_step=0) == WanRainFusionConfig("rf_v2", 0.5, 0)
    assert parse(version="sparse_attention", sparsity=0, start_step=0) is None
    with pytest.raises(ValueError, match="version"):
        parse(version="unknown", sparsity=0.8, start_step=0)
    with pytest.raises(ValueError, match="sparsity"):
        parse(version="sparse_attention", sparsity=1, start_step=0)
    with pytest.raises(ValueError, match="start_step"):
        parse(version="sparse_attention", sparsity=0.8, start_step=-1)


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
@torch.no_grad()
def test_rainfusion_switch_on_cached_step_and_reset() -> None:
    device = torch.device("npu:0")
    pipeline, model = _make_pipeline(device)
    calls: list[tuple[int, int, int]] = []

    def record_attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, grid: tuple[int, int, int]
    ) -> torch.Tensor:
        assert query.shape == key.shape == value.shape == (1, 4096, 1, 128)
        calls.append(grid)
        return value

    model._rainfusion = record_attention
    model._rainfusion_start_step = 1
    inputs = dict(
        hidden_states=torch.randn(1, 36, 8, 32, 64, device=device, dtype=model.dtype),
        timestep=torch.ones(1, device=device, dtype=model.dtype),
        encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=model.dtype),
        negative_encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=model.dtype),
        encoder_hidden_states_image=torch.randn(1, 257, 8, device=device, dtype=model.dtype),
        guidance_scale=5.0,
    )
    parameters = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=1,
        static_step_mask="101",
        enable_taylorseer=True,
        taylorseer_order=2,
    )
    pipeline._begin_cache_request(dict(enable_cache_dit=True, cache_dit_params=parameters), 3, True)
    # One shared first block, then either one or three blocks per CFG branch.
    for step_idx, expected in enumerate((0, 3, 7)):
        model(**inputs, step_idx=step_idx)
        assert calls == [(8, 16, 32)] * expected
        calls.clear()
    for runtime in pipeline._cache_runtimes.values():
        assert runtime.end_request()["cached_steps"] == [1]
    pipeline._begin_cache_request(dict(enable_cache_dit=False), 2, True)
    model(**inputs, step_idx=0)
    assert not calls
    model(**inputs, step_idx=1)
    assert calls == [(8, 16, 32)] * 7
    calls.clear()
    # A shorter request and a narrow grid above the token threshold both stay dense.
    for shape in ((7, 32, 64), (10, 14, 128)):
        inputs["hidden_states"] = torch.randn(1, 36, *shape, device=device, dtype=model.dtype)
        model(**inputs, step_idx=1)
        assert not calls
    inputs["hidden_states"] = torch.randn(1, 36, 8, 64, 32, device=device, dtype=model.dtype)
    model(**inputs, step_idx=1)
    assert calls == [(8, 32, 16)] * 7
