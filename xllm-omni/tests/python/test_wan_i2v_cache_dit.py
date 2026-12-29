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
import weakref
from importlib.util import find_spec
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

from xllm_omni.python.dit.models.transformers.wan_i2v import (
    WanI2VBlock,
    WanI2VTransformer,
    WanRainFusionConfig,
    _WanAttentionProcessor,
    _WanDownMMAR,
)
from xllm_omni.python.dit.parallel import ParallelLinear, SequenceParallel, TensorParallel
from xllm_omni.python.dit.pipelines.wan_i2v import WanI2VPipeline, _DenoisingStage, _to_rgb8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("frames", [1, 16, 33])
def test_rgb8_preserves_frame_order_and_truncation(dtype: torch.dtype, frames: int) -> None:
    video = torch.linspace(-1.25, 1.25, 2 * 3 * frames * 5 * 7).reshape(2, 3, frames, 5, 7).to(dtype)
    expected = ((video.float() * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8).transpose(1, 2)

    result = _to_rgb8(video)

    assert result.is_contiguous()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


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
    if find_spec("cache_dit") is None:
        pytest.skip("requires Cache-DiT")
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
def test_wan_cache_lifecycle_and_cfg_isolation(do_cfg: bool, device_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device(device_name)
    pipeline, model = _make_pipeline(device)
    if device.type == "cpu":
        monkeypatch.setattr("xllm_omni.python.dit.models.transformers.wan_i2v._attention", _sdpa)
        for block in model.blocks:
            block.attn2.set_processor(_WanAttentionProcessor(model._sp))
    dtype = model.dtype
    stage = _DenoisingStage(model, slice(0, 6), 5.0 if do_cfg else 1.0)
    hidden = torch.randn(1, 36, 1, 4, 4, device=device, dtype=dtype)
    saved = hidden.clone()
    kwargs = dict(
        hidden_states=hidden,
        timestep=torch.ones(1, device=device, dtype=dtype),
        encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=dtype),
        encoder_hidden_states_image=torch.randn(1, 257, 8, device=device, dtype=dtype),
        negative_encoder_hidden_states=torch.randn(1, 512, 32, device=device, dtype=dtype) if do_cfg else None,
        guidance_scale=stage.guidance_scale,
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

        def check_cache_input(module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if conditions is None:
                assert "stage_conditions" not in kwargs and "branch" not in kwargs
            else:
                assert kwargs["stage_conditions"] is conditions
                assert model.cache_stacks[kwargs["branch"]] is module
            # Fn measures whole-block residuals, including shared self-attention.
            torch.testing.assert_close(args[0], block_inputs, rtol=0, atol=0)

        reference = model(**kwargs)[0]
        # Off -> forced compute -> on -> off -> on exercises real library
        # mounting, unmounting and per-request residual/derivative resets.
        for enabled, threshold in ((True, 0.0), (True, 0.24), (False, 0.24), (True, 0.24)):
            generation = dict(
                enable_cache_dit=enabled, cache_dit_params=parameters | {"residual_diff_threshold": threshold}
            )
            runtimes = []
            pipeline._begin_cache_request(generation, stage, do_cfg, runtimes)
            checks = [
                stack.register_forward_pre_hook(check_cache_input, with_kwargs=True)
                for stack in model.cache_stacks.values()
            ]
            # Repeat the dynamic hit sequence with stage-local K/V reuse.
            conditions = {} if enabled and cached_results and device.type == "cpu" else None
            outputs = [model(**kwargs, stage_conditions=conditions)[0] for _ in range(6)]
            for check in checks:
                check.remove()
            if not enabled or threshold == 0:
                for output in outputs:
                    torch.testing.assert_close(output, reference, rtol=0, atol=0)
            if enabled:
                stats = {branch: runtime.end_request() for branch, runtime in zip(branches, runtimes, strict=True)}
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
        pipeline._begin_cache_request(dict(enable_cache_dit=False), stage, do_cfg, [])
    handle.remove()
    assert self_attention_calls == 25
    assert cached_results[0][1] == cached_results[1][1]
    for actual, expected in zip(cached_results[0][0], cached_results[1][0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_mmar_executes_only_computed_cache_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("xllm_omni.python.dit.models.transformers.wan_i2v._attention", _sdpa)
    monkeypatch.setenv("XLLM_WAN21_REUSE_CONDITION_KV", "1")
    monkeypatch.setenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV", "1")
    pipeline, model = _make_pipeline(torch.device("cpu"))
    model.bfloat16()
    model.rope.float()
    for block in model.blocks:
        block.attn2.set_processor(_WanAttentionProcessor(model._sp))
    keys = []
    model.blocks[1].attn2.to_k.register_forward_pre_hook(lambda module, args: keys.append(module))
    calls = []

    def fused(x: torch.Tensor, weight: torch.Tensor, comm: str) -> torch.Tensor:
        calls.append(x.shape[0])
        return x @ weight

    # Exercise the real cache adapter with a CPU stand-in for the prepared collective.
    base = model.blocks[1].ffn.net[2]
    tp = TensorParallel(0, 1, _identity, _identity)
    down = ParallelLinear(base, tp, row=True, row_matmul=_WanDownMMAR("native", fused))
    down.load_state_dict(base.state_dict(), assign=True)
    model.blocks[1].ffn.net[2] = down
    stage = _DenoisingStage(model, slice(0, 3), 1.0)
    params = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=0,
        residual_diff_threshold=0.2,
        max_continuous_cached_steps=3,
        enable_taylorseer=False,
        taylorseer_order=1,
        static_step_mask="101",
    )
    for cache, width in [(False, 4), (True, 6), (False, 8)]:
        calls.clear()
        keys.clear()
        runtimes = []
        pipeline._begin_cache_request(dict(enable_cache_dit=cache, cache_dit_params=params), stage, False, runtimes)
        conditions = {} if cache and pipeline._reuse_cache_dit_kv else None
        text = torch.randn(1, 512, 32, dtype=model.dtype)
        image = torch.randn(1, 257, 8, dtype=model.dtype)
        for step in range(3):
            model(
                hidden_states=torch.randn(1, 36, 1, 4, width, dtype=model.dtype),
                timestep=torch.ones(1, dtype=model.dtype),
                encoder_hidden_states=text,
                encoder_hidden_states_image=image,
                stage_conditions=conditions,
                step_idx=step,
                return_dict=False,
            )
        if cache:
            assert runtimes[0].end_request()["cached_steps"] == [1]
        else:
            assert not model.cache_stacks and not pipeline._cache_runtimes
        assert len(keys) == (1 if cache else 3)
        assert calls == [width] * (2 if cache else 3)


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
    stage = _DenoisingStage(model, slice(0, 3), 5.0)
    runtimes = []
    pipeline._begin_cache_request(dict(enable_cache_dit=True, cache_dit_params=parameters), stage, True, runtimes)
    # One shared first block, then either one or three blocks per CFG branch.
    for step_idx, expected in enumerate((0, 3, 7)):
        model(**inputs, step_idx=step_idx)
        assert calls == [(8, 16, 32)] * expected
        calls.clear()
    for runtime in runtimes:
        assert runtime.end_request()["cached_steps"] == [1]
    pipeline._begin_cache_request(dict(enable_cache_dit=False), _DenoisingStage(model, slice(0, 2), 5.0), True, [])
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


def _sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, attention_type: str) -> torch.Tensor:
    assert attention_type == "cross"
    return torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    ).transpose(1, 2)


@pytest.mark.parametrize("guidance", [1.0, 3.5])
@pytest.mark.parametrize("setting", [None, "0", "1"])
@pytest.mark.parametrize("combination,tail", [(None, 0), ("0", 1), ("1", 0), ("1", 1)])
def test_wan21_condition_kv_lifetime(
    monkeypatch: pytest.MonkeyPatch, guidance: float, setting: str | None, combination: str | None, tail: int
) -> None:
    from xllm_omni.python.dit.cache_dit.runtime import CacheDiTRuntime

    monkeypatch.setattr("xllm_omni.python.dit.models.transformers.wan_i2v._attention", _sdpa)
    if combination is None:
        monkeypatch.delenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV", raising=False)
    else:
        monkeypatch.setenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV", combination)
    monkeypatch.setenv("XLLM_WAN21_REUSE_CONDITION_KV", "0")
    baseline, model = _make_pipeline(torch.device("cpu"))
    for block in model.blocks:
        block.attn2.set_processor(_WanAttentionProcessor(model._sp))
    scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=3.0, prediction_type="flow_prediction")
    baseline._pipeline = WanImageToVideoPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=AutoencoderKLWan(base_dim=4, num_res_blocks=1).eval(),
        scheduler=scheduler,
        transformer=model,
        image_encoder=CLIPVisionModelWithProjection(
            CLIPVisionConfig(
                hidden_size=8,
                intermediate_size=16,
                num_attention_heads=2,
                num_hidden_layers=2,
                image_size=32,
                patch_size=16,
            )
        ).eval(),
        image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}),
    )
    baseline._components["scheduler"] = scheduler
    if setting is None:
        monkeypatch.delenv("XLLM_WAN21_REUSE_CONDITION_KV")
    else:
        monkeypatch.setenv("XLLM_WAN21_REUSE_CONDITION_KV", setting)
    candidate = WanI2VPipeline("cpu", True, 0, 1, 0, 1, 0, 1, _identity, _identity, _identity, _exchange, _identity)
    candidate._pipeline = baseline._pipeline
    candidate._components["scheduler"] = scheduler
    candidate.set_cache_reduce_mean(_identity)
    generation = dict(
        height=32,
        width=32,
        num_frames=5,
        num_inference_steps=3,
        guidance_scale=guidance,
        seed=42,
        flow_shift=3.0,
        enable_cache_dit=False,
    )
    image = torch.randint(256, (1, 3, 32, 32), dtype=torch.uint8)
    prompt, negative = torch.randn(2, 1, 512, 32)
    batch = dict(
        generation_params=generation,
        media_sources=[("image", "image", image, {})],
        tensor_sources=[("prompt_embed", prompt, {}), ("negative_prompt_embed", negative, {})],
    )
    refs = []
    predictions = []
    projections = []
    queries = []
    block_inputs = []
    block_outputs = []
    fault = None
    caches = []
    slots = []

    def observe_block(module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        block_inputs.append(module)
        if generation["enable_cache_dit"]:
            slots.append("condition_slot" in kwargs)

    def count_projection(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        projections.append(module)

    for block in model.blocks:
        block.register_forward_pre_hook(observe_block, with_kwargs=True)
        block.register_forward_hook(lambda module, args, output: block_outputs.append(module))
        block.attn2.to_q.register_forward_pre_hook(lambda module, args: queries.append(module))
        block.attn2.to_k.register_forward_pre_hook(count_projection)
        block.attn2.to_v.register_forward_pre_hook(count_projection)
        block.attn2.add_k_proj.register_forward_pre_hook(count_projection)
        block.attn2.add_v_proj.register_forward_pre_hook(count_projection)

    def observe(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], result: tuple[torch.Tensor]
    ) -> None:
        predictions.append(result[0].clone())
        cache = kwargs["stage_conditions"]
        caches.append(cache)
        if cache is not None and len(predictions) == 1:
            for item in cache.values():
                refs.extend(weakref.ref(tensor) for tensor in (item.text_key, item.text_value, *item.image_kv))
            if guidance > 1:
                for index in range(len(model.blocks)):
                    pos, neg = cache["positive", index], cache["negative", index]
                    assert pos.image_kv is neg.image_kv
                    assert not torch.equal(pos.text_key, neg.text_key)
        if len(predictions) == 2 and fault is not None and fault.args == ("hook",):
            raise fault

    model.register_forward_hook(observe, with_kwargs=True)

    def run(pipeline: WanI2VPipeline, expected: int) -> tuple[torch.Tensor, torch.Tensor]:
        slots.clear()
        caches.clear()
        refs.clear()
        predictions.clear()
        projections.clear()
        queries.clear()
        block_inputs.clear()
        block_outputs.clear()
        video = pipeline.forward(batch)[0][0]
        assert len(caches) == 3 and all(cache is caches[0] for cache in caches)
        assert caches[0] == ({} if expected else None)
        if generation["enable_cache_dit"]:
            assert slots == [bool(expected)] * len(block_inputs)
        assert len(refs) == expected and all(ref() is None for ref in refs)
        branches = 2 if guidance > 1 else 1
        blocks = list(model.blocks)
        middle_step = blocks
        if generation["enable_cache_dit"]:
            middle_step = [blocks[0], blocks[-1]] if tail else [blocks[0]]
        executed = blocks * branches + middle_step * branches + blocks * branches
        assert queries == [block.attn2.to_q for block in executed]
        # CFG finishes block zero directly after sharing self-attention.
        assert block_inputs == block_outputs == [b for b in executed if branches == 1 or b is not blocks[0]]
        for block in blocks:
            attn = block.attn2
            calls = executed.count(block)
            assert projections.count(attn.to_k) == projections.count(attn.to_v) == (branches if expected else calls)
            assert (
                projections.count(attn.add_k_proj) == projections.count(attn.add_v_proj) == (1 if expected else calls)
            )
        return torch.stack(predictions), video

    count = 0 if setting == "0" else len(model.blocks) * 4 * (2 if guidance > 1 else 1)
    torch.testing.assert_close(run(candidate, count), run(baseline, 0), atol=0, rtol=0)
    step = UniPCMultistepScheduler.step

    def schedule(*args: Any, **kwargs: Any) -> Any:
        if fault is not None and fault.args == ("scheduler",):
            raise fault
        return step(*args, **kwargs)

    monkeypatch.setattr(UniPCMultistepScheduler, "step", schedule)
    for point in ("hook", "scheduler"):
        fault = RuntimeError(point)
        with pytest.raises(RuntimeError) as caught:
            run(candidate, count)
        assert caught.value is fault and fault.__traceback__ is not None
        assert len(refs) == count and all(ref() is None for ref in refs)
    fault = None
    prompt.neg_()
    image.bitwise_not_()
    generation.update(
        enable_cache_dit=True,
        cache_dit_params=dict(
            Fn_compute_blocks=1,
            Bn_compute_blocks=tail,
            max_warmup_steps=0,
            residual_diff_threshold=0.2,
            max_continuous_cached_steps=3,
            enable_taylorseer=False,
            taylorseer_order=1,
            static_step_mask="101",
        ),
    )
    cached_count = count if combination == "1" else 0
    torch.testing.assert_close(run(candidate, cached_count), run(baseline, 0), atol=0, rtol=0)
    if setting == "1" and tail == 1:
        end_request = CacheDiTRuntime.end_request
        last = candidate._cache_runtimes["negative" if guidance > 1 else "positive"]
        block = last._stack.blocks[1]
        register = block.register_forward_pre_hook

        def register_hook(*args: Any, **kwargs: Any) -> Any:
            if fault is not None and fault.args == ("begin",):
                assert last._hooks
                raise fault
            return register(*args, **kwargs)

        def check_trace(runtime: CacheDiTRuntime) -> dict[str, Any]:
            if runtime is last and fault is not None and fault.args == ("end",):
                raise fault
            stats = end_request(runtime)
            assert stats["cached_steps"] == [1]
            assert stats["computed_steps"] == [0, 2]
            assert stats["block_calls"] == [3, 2, 2, 2 + tail]
            return stats

        monkeypatch.setattr(block, "register_forward_pre_hook", register_hook)
        monkeypatch.setattr(CacheDiTRuntime, "end_request", check_trace)
        for point, steps in (("begin", 0), ("hook", 2), ("scheduler", 1), ("end", 3)):
            fault = RuntimeError(point)
            with pytest.raises(RuntimeError) as caught:
                run(candidate, cached_count)
            assert caught.value is fault and fault.__traceback__ is not None
            assert len(caches) == steps and all(not cache for cache in caches)
            assert len(refs) == (cached_count if steps else 0) and all(ref() is None for ref in refs)
            assert not model.cache_stacks
            for runtime in candidate._cache_runtimes.values():
                assert not runtime._hooks and runtime._adapter is None and runtime._stack is None
            fault = None
            prompt.neg_()
            image.bitwise_not_()
            torch.testing.assert_close(run(candidate, cached_count), run(baseline, 0), atol=0, rtol=0)
        if guidance > 1:
            from cache_dit.caching.cache_adapters import CachedAdapter

            positive = candidate._cache_stacks["positive"]
            negative = candidate._cache_stacks["negative"]
            release = CachedAdapter.maybe_release_hooks
            failure = RuntimeError("secondary cleanup failure")
            released = []

            def fail_positive(adapter: Any) -> None:
                released.append(adapter.transformer[0])
                if released[-1] is positive:
                    raise failure
                release(adapter)

            monkeypatch.setattr(CachedAdapter, "maybe_release_hooks", fail_positive)
            if combination == "1":
                fault = RuntimeError("scheduler")
            else:
                generation["enable_cache_dit"] = False
            with pytest.raises(RuntimeError) as caught:
                run(candidate, cached_count)
            assert caught.value is (fault or failure)
            assert released == [positive, negative]
            assert positive._is_cached and not hasattr(negative, "_context_manager")
            assert not model.cache_stacks and not positive._forward_hooks
            assert all(not block._forward_pre_hooks for block in positive.blocks)
            fault = None
            generation["enable_cache_dit"] = True
            with pytest.raises(RuntimeError, match="detach failed"):
                run(candidate, cached_count)
            assert not predictions and released == [positive, negative]
    generation["enable_cache_dit"] = False
    torch.testing.assert_close(run(candidate, count), run(baseline, 0), atol=0, rtol=0)


@pytest.mark.parametrize("cache", [False, True])
def test_wan22_matches_diffusers_across_expert_switch(cache: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV", "1")
    monkeypatch.setattr("xllm_omni.python.dit.models.transformers.wan_i2v._attention", _sdpa)
    monkeypatch.setenv("XLLM_WAN21_REUSE_CONDITION_KV", "1")
    if cache and find_spec("cache_dit") is None:
        pytest.skip("requires Cache-DiT")
    torch.manual_seed(31)
    config = dict(
        in_channels=36,
        out_channels=16,
        num_attention_heads=1,
        attention_head_dim=128,
        text_dim=32,
        freq_dim=16,
        ffn_dim=256,
        num_layers=2,
    )
    scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=3.0, prediction_type="flow_prediction")
    scheduler.set_timesteps(5)
    # The third timestep is exactly on the boundary and must use the first expert.
    ratio = scheduler.timesteps[2].item() / scheduler.config.num_train_timesteps
    reference = WanImageToVideoPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=AutoencoderKLWan(base_dim=4, num_res_blocks=1).eval(),
        scheduler=scheduler,
        transformer=WanTransformer3DModel(**config).eval(),
        transformer_2=WanTransformer3DModel(**config).eval(),
        boundary_ratio=ratio,
    )
    reference.set_progress_bar_config(disable=True)
    image = torch.randint(256, (1, 3, 32, 32), dtype=torch.uint8)
    prompt, negative = torch.randn(2, 1, 512, 32)
    generation = dict(
        height=32, width=32, num_frames=5, num_inference_steps=5, guidance_scale=3.5, guidance_scale_2=2.0
    )
    expected = reference(
        image=image.float() / 255,
        prompt_embeds=prompt,
        negative_prompt_embeds=negative,
        generator=torch.Generator().manual_seed(42),
        output_type="pt",
        **generation,
    ).frames

    pipeline = WanI2VPipeline(
        "cpu", True, 0, 1, 0, 1, 0, 1, _identity, _identity, _identity, _exchange, _identity, dual_transformer=True
    )
    pipeline.set_cache_reduce_mean(_identity)

    def check_bypass(module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        assert kwargs["stage_conditions"] is None

    for name in ("transformer", "transformer_2"):
        model = WanI2VTransformer(**config).eval()
        model.register_forward_pre_hook(check_bypass, with_kwargs=True)
        model.load_state_dict(getattr(reference, name).state_dict())
        model._sp = SequenceParallel(0, 1, _identity, _exchange)
        model.blocks = torch.nn.ModuleList(
            WanI2VBlock(block, _reference_modulation, _reference_gated_residual) for block in model.blocks
        )
        for block in model.blocks:
            block.attn2.set_processor(_WanAttentionProcessor(model._sp))
        setattr(reference, name, model)
    pipeline._pipeline = reference
    pipeline._components["scheduler"] = scheduler
    generation.update(seed=42, flow_shift=3.0, boundary_ratio=ratio, enable_cache_dit=cache)
    if cache:
        # A zero at the switch must not reuse a high-noise residual.
        generation["cache_dit_params"] = dict(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=0,
            residual_diff_threshold=0.2,
            max_continuous_cached_steps=3,
            enable_taylorseer=False,
            taylorseer_order=1,
            static_step_mask="11101",
        )
    videos, _ = pipeline.forward(
        dict(
            generation_params=generation,
            tensor_sources=[("prompt_embed", prompt, {}), ("negative_prompt_embed", negative, {})],
            media_sources=[("image", "image", image, {})],
        )
    )
    torch.testing.assert_close(videos[0], (expected * 255).to(torch.uint8), rtol=0, atol=1)
    if cache:
        for expert in (reference.transformer, reference.transformer_2):
            for branch in ("positive", "negative"):
                assert expert.cache_stacks[branch].blocks[0].block is expert.blocks[0]
