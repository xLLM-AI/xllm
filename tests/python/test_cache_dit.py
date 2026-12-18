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

import subprocess
import sys
from copy import deepcopy
from typing import Any

import pytest
import torch
from torch import nn

from xllm.python.dit.cache_dit.parallel import bind_parallel_similarity
from xllm.python.dit.cache_dit.runtime import CacheDiTRuntime


class _Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(8, 8), nn.Tanh()) for _ in range(6))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class _TwoStreamBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image = nn.Sequential(nn.Linear(8, 8), nn.Tanh())
        self.text = nn.Sequential(nn.Linear(8, 8), nn.Tanh())

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.text(encoder_hidden_states), self.image(hidden_states)


class _TwoStreamStack(nn.Module):
    """FLUX's shape: a second block list the library walks as part of the first."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList(_TwoStreamBlock() for _ in range(4))
        self.single_transformer_blocks = nn.ModuleList(_TwoStreamBlock() for _ in range(3))

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        for block in (*self.transformer_blocks, *self.single_transformer_blocks):
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states)
        return hidden_states


def _parameters(**overrides: Any) -> dict[str, Any]:
    return (
        dict(
            Fn_compute_blocks=2,
            Bn_compute_blocks=1,
            max_warmup_steps=2,
            residual_diff_threshold=0.4,
            max_continuous_cached_steps=3,
            enable_taylorseer=False,
            taylorseer_order=2,
        )
        | overrides
    )


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"max_warmup_steps": 20},
        {"residual_diff_threshold": 0},
        {"residual_diff_threshold": -1},
        {"max_continuous_cached_steps": 0},
        {"max_continuous_cached_steps": -1},
        {"enable_taylorseer": True},
        {"Fn_compute_blocks": 1, "Bn_compute_blocks": 0},
        {"Fn_compute_blocks": 3, "Bn_compute_blocks": 3},
    ],
)
def test_runtime_matches_independent_library_call(overrides: dict[str, Any], request: pytest.FixtureRequest) -> None:
    cache_dit = pytest.importorskip("cache_dit")
    torch.manual_seed(19)
    model = _Stack().eval()
    reference = deepcopy(model)
    parameters = _parameters(**overrides)
    fields = {key: value for key, value in parameters.items() if key not in ("enable_taylorseer", "taylorseer_order")}
    steps = 12
    calibrator = cache_dit.TaylorSeerCalibratorConfig(taylorseer_order=2) if parameters["enable_taylorseer"] else None
    reference_adapter = cache_dit.enable_cache(
        cache_dit.BlockAdapter(
            transformer=reference,
            blocks=reference.blocks,
            blocks_name="blocks",
            forward_pattern=cache_dit.ForwardPattern.Pattern_3,
            has_separate_cfg=False,
        ),
        cache_config=cache_dit.DBCacheConfig(num_inference_steps=steps, **fields),
        calibrator_config=calibrator,
        parallelism_config=None,
    )
    request.addfinalizer(lambda: cache_dit.disable_cache(reference_adapter))
    runtime = CacheDiTRuntime(_identity, 0, 1)
    runtime.begin_request(model, parameters, steps)
    inputs = torch.randn(1, 4, 8)
    expected_counts = [0] * len(reference.blocks)
    handles = []
    for index, block in enumerate(reference.blocks):

        def count(module: nn.Module, args: tuple[Any, ...], index: int = index) -> None:
            expected_counts[index] += 1

        handles.append(block.register_forward_pre_hook(count))
    with torch.no_grad():
        for step in range(steps):
            current = inputs + step * 0.0001
            torch.testing.assert_close(model(current), reference(current), rtol=0, atol=0)
    expected_context = reference._context_manager.get_context(reference._context_names[0])
    expected_cached = expected_context.get_cached_steps()
    expected_diffs = dict(expected_context.get_residual_diffs())
    stats = runtime.end_request()
    assert stats["stack_calls"] == steps
    assert stats["cached_steps"] == expected_cached
    assert stats["residual_diffs"] == expected_diffs
    assert stats["block_calls"] == expected_counts
    if any(
        parameters[key] == value
        for key, value in (("max_warmup_steps", 20), ("residual_diff_threshold", 0), ("max_continuous_cached_steps", 0))
    ):
        assert not expected_cached
    assert not model._context_manager.current_context.buffers
    for handle in handles:
        handle.remove()


def test_dummy_blocks_join_the_cached_list(request: pytest.FixtureRequest) -> None:
    cache_dit = pytest.importorskip("cache_dit")
    torch.manual_seed(31)
    model = _TwoStreamStack().eval()
    reference = deepcopy(model)
    parameters = _parameters()
    fields = {key: value for key, value in parameters.items() if key not in ("enable_taylorseer", "taylorseer_order")}
    steps = 12
    reference_adapter = cache_dit.enable_cache(
        cache_dit.BlockAdapter(
            transformer=reference,
            blocks=reference.transformer_blocks + reference.single_transformer_blocks,
            blocks_name="transformer_blocks",
            dummy_blocks_names=["single_transformer_blocks"],
            forward_pattern=cache_dit.ForwardPattern.Pattern_1,
            has_separate_cfg=False,
        ),
        cache_config=cache_dit.DBCacheConfig(num_inference_steps=steps, **fields),
        calibrator_config=None,
        parallelism_config=None,
    )
    request.addfinalizer(lambda: cache_dit.disable_cache(reference_adapter))
    runtime = CacheDiTRuntime(
        _identity,
        0,
        1,
        forward_pattern="Pattern_1",
        blocks_name="transformer_blocks",
        dummy_blocks_names=("single_transformer_blocks",),
    )
    runtime.begin_request(model, parameters, steps)
    hidden = torch.randn(1, 4, 8)
    encoder = torch.randn(1, 4, 8)
    with torch.no_grad():
        for step in range(steps):
            current = hidden + step * 0.0001
            torch.testing.assert_close(model(current, encoder), reference(current, encoder), rtol=0, atol=0)
    expected_context = reference._context_manager.get_context(reference._context_names[0])
    stats = runtime.end_request()
    assert len(stats["block_calls"]) == 7
    assert stats["cached_steps"] == expected_context.get_cached_steps()
    assert stats["residual_diffs"] == dict(expected_context.get_residual_diffs())


def test_new_requests_and_disable_restore_uncached_path() -> None:
    pytest.importorskip("cache_dit")
    torch.manual_seed(23)
    model = _Stack().eval()
    runtime = CacheDiTRuntime(_identity, 0, 1)
    config = _parameters(enable_taylorseer=True)
    inputs = torch.randn(1, 4, 8)
    traces = []
    with torch.no_grad():
        exact = model(inputs)
        for _ in range(2):
            runtime.begin_request(model, config, 8)
            outputs = [model(inputs + step * 0.0001) for step in range(8)]
            traces.append((outputs, runtime.end_request()))
        assert traces[0][1] == traces[1][1]
        for actual, expected in zip(traces[0][0], traces[1][0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        runtime.disable()
        torch.testing.assert_close(model(inputs), exact, rtol=0, atol=0)
        for config in (_parameters(Fn_compute_blocks=1), _parameters(enable_taylorseer=False)):
            runtime.begin_request(model, config, 5)
            for _ in range(5):
                model(inputs)
            assert runtime.end_request()["stack_calls"] == 5
            runtime.disable()
            torch.testing.assert_close(model(inputs), exact, rtol=0, atol=0)


def test_overlapping_block_ranges_rejected() -> None:
    pytest.importorskip("cache_dit")
    with pytest.raises(ValueError, match=r"Fn\+Bn"):
        CacheDiTRuntime(_identity, 0, 1).begin_request(
            _Stack(), _parameters(Fn_compute_blocks=5, Bn_compute_blocks=2), 8
        )


@pytest.mark.parametrize("threshold", [-1.0, 0.0, 0.24, 1.0])
@pytest.mark.parametrize("zero", [False, True])
def test_parallel_similarity_preserves_library_boundaries(threshold: float, zero: bool) -> None:
    cache_dit = pytest.importorskip("cache_dit")
    from cache_dit.caching.cache_contexts import CachedContextManager

    manager = CachedContextManager(persistent_context=True)
    manager.reset_context("test", cache_config=cache_dit.DBCacheConfig())
    manager.set_context("test")
    manager.mark_step_begin()
    t1 = torch.zeros(2, 4) if zero else torch.ones(2, 4)
    t2 = t1 + 0.2
    expected = manager.similarity(t1, t2, threshold=threshold)
    bind_parallel_similarity(manager, _identity, 4)
    # The bridge must run even when AUTO detection passes parallelized=False.
    assert manager.similarity(t1, t2, threshold=threshold, parallelized=False) == expected


def test_shards_use_global_stats_even_without_torch_distributed() -> None:
    cache_dit = pytest.importorskip("cache_dit")
    from cache_dit.caching.cache_contexts import CachedContextManager

    decisions = []
    local_decisions = []
    for difference in (0.1, 0.8):
        manager = CachedContextManager(persistent_context=True)
        manager.reset_context("test", cache_config=cache_dit.DBCacheConfig())
        manager.set_context("test")
        manager.mark_step_begin()
        t1, t2 = torch.ones(2, 4), torch.full((2, 4), 1 + difference)
        local_decisions.append(manager.similarity(t1, t2, threshold=0.4))

        def reduce_mean(stats: torch.Tensor) -> torch.Tensor:
            return stats.new_tensor([0.45, 1.0])

        bind_parallel_similarity(manager, reduce_mean, 4)
        decisions.append(manager.similarity(t1, t2, threshold=0.4, parallelized=False))
    assert local_decisions == [True, False]
    assert decisions == [False, False]


def test_disabled_pipeline_import_does_not_require_cache_dit() -> None:
    code = """
import importlib.abc
import sys
class RejectCacheDiT(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname == 'cache_dit' or fullname.startswith('cache_dit.'):
            raise ImportError('Cache-DiT is intentionally unavailable')
sys.meta_path.insert(0,RejectCacheDiT())
from xllm.python.dit.pipelines.minimax_h3 import MiniMaxH3Pipeline
from xllm.python.dit.pipelines.wan_i2v import WanI2VPipeline
assert 'cache_dit' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_zero_fn_is_rejected_without_silently_changing_config() -> None:
    pytest.importorskip("cache_dit")
    model = _Stack()
    with pytest.raises(ValueError, match="Fn>=1"):
        CacheDiTRuntime(_identity, 0, 1).begin_request(model, _parameters(Fn_compute_blocks=0), 8)
    assert not hasattr(model, "_context_manager")
