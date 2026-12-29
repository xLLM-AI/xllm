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

import importlib.util
import json
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

import torch
from torch import nn

from scripts.logger import logger
from xllm.python.platform import current_platform
from xllm_omni.python.dit.cache_dit.parallel import bind_parallel_similarity


def load_cache_dit() -> ModuleType:
    if importlib.util.find_spec("cache_dit") is None:
        raise ImportError("Cache-DiT was enabled; install the optional dependency cache-dit==1.5.1")
    library = _import_npu_cache_dit() if current_platform.is_npu() else importlib.import_module("cache_dit")
    if library.__version__ != "1.5.1":
        raise RuntimeError(f"Cache-DiT requires version 1.5.1, found {library.__version__}")
    return library


def _import_npu_cache_dit() -> ModuleType:
    import torch_npu

    # Cache-DiT probes MindIE-SD, whose MoE import enables internal layouts
    # process-wide. Preserve the layout selected for the VAE convolutions.
    enabled = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        return importlib.import_module("cache_dit")
    finally:
        torch.npu.config.allow_internal_format = enabled


class CacheDiTRuntime:
    """Own the optional library attachment and one request's cache history."""

    def __init__(
        self,
        reduce_mean: Callable[[torch.Tensor], torch.Tensor],
        rank: int,
        parallel_size: int,
        *,
        forward_pattern: str = "Pattern_3",
        branch: str = "transformer",
    ) -> None:
        self._reduce_mean = reduce_mean
        self._rank = rank
        self._parallel_size = parallel_size
        self._forward_pattern = forward_pattern
        self._branch = branch
        self._library: ModuleType | None = None
        self._stack: nn.Module | None = None
        self._adapter: Any = None
        self._signature: dict[str, Any] | None = None
        self._cache_config = None
        self._calibrator_config = None
        self._steps = 0
        self._block_counts: list[int] = []
        self._hooks: list[Any] = []
        self._trace: list[dict[str, Any]] = []

    def begin_request(self, stack: nn.Module, parameters: Mapping[str, Any], steps: int) -> None:
        if getattr(stack, "_xllm_cache_detach_failed", False):
            raise RuntimeError("Cache-DiT detach failed; discard this stack before starting another request")
        if self._library is None:
            self._library = load_cache_dit()
        library = self._library
        config = dict(parameters)
        if mask := config.pop("static_step_mask", ""):
            config["steps_computation_mask"] = [int(bit) for bit in mask]
            config["steps_computation_policy"] = "static"
        fn, bn = config["Fn_compute_blocks"], config["Bn_compute_blocks"]
        blocks = len(stack.blocks)
        if fn < 1 or bn < 0 or fn + bn > blocks:
            raise ValueError(f"Cache-DiT 1.5.1 requires Fn>=1, Bn>=0 and Fn+Bn <= {blocks}")
        if self._signature != config:
            self.disable()
            from cache_dit.caching.block_adapters.block_adapters import FakeDiffusionPipeline

            # v1.5.1 marks the fake pipeline's class as cached. Give each
            # attachment its own class, without changing other library users.
            class _CachePipeline(FakeDiffusionPipeline):
                _is_cached = False

            adapter = library.BlockAdapter(
                pipe=_CachePipeline(stack),
                transformer=stack,
                blocks=stack.blocks,
                blocks_name="blocks",
                forward_pattern=library.ForwardPattern[self._forward_pattern],
                has_separate_cfg=False,
            )
            cache_fields = {
                key: value for key, value in config.items() if key not in ("enable_taylorseer", "taylorseer_order")
            }
            calibrator = (
                library.TaylorSeerCalibratorConfig(taylorseer_order=config["taylorseer_order"])
                if config["enable_taylorseer"]
                else None
            )
            self._cache_config = library.DBCacheConfig(num_inference_steps=steps, **cache_fields)
            self._calibrator_config = calibrator
            # Keep the original adapter available for cleanup if installation
            # fails after normalizing it and mounting the library's hooks.
            self._stack = stack
            self._adapter = adapter
            self._adapter = library.enable_cache(
                adapter,
                cache_config=self._cache_config,
                calibrator_config=calibrator,
                parallelism_config=None,
            )
            self._signature = config
            bind_parallel_similarity(stack._context_manager, self._reduce_mean, self._parallel_size)
        # Explicit refresh also covers same shape/config/step-count requests.
        self._cache_config.num_inference_steps = steps
        library.refresh_context(stack, cache_config=self._cache_config, calibrator_config=self._calibrator_config)
        stack._context_manager.set_context(stack._context_names[0])
        self._steps = steps
        self._trace = []

        def record_stack(module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
            context = stack._context_manager.current_context
            step = context.get_current_step()
            cached = step in context.get_cached_steps()
            # cache-dit 1.5.1 stores the denoising step as a string key.
            diff = context.get_residual_diffs().get(str(step))
            if cached:
                reason = "cache_hit"
            elif context.is_in_warmup():
                reason = "warmup"
            elif config.get("steps_computation_policy") == "static":
                reason = "static_step_mask"
            elif config["max_continuous_cached_steps"] == 0:
                reason = "continuous_cache_disabled"
            elif config["residual_diff_threshold"] <= 0:
                reason = "threshold_disabled"
            elif step == 0:
                reason = "empty_history"
            elif diff is None:
                reason = "similarity_not_checked"
            else:
                reason = "residual_difference"
            self._trace.append(dict(step=step, cached=cached, diff=diff, reason=reason))

        self._hooks.append(stack.register_forward_hook(record_stack))
        self._block_counts = [0] * blocks
        for index, block in enumerate(stack.blocks):

            def count_call(module: nn.Module, args: tuple[Any, ...], index: int = index) -> None:
                self._block_counts[index] += 1

            self._hooks.append(block.register_forward_pre_hook(count_call))
        logger.info(
            "Cache-DiT begin rank=%s TPxSP=%s steps=%s blocks=%s config=%s",
            self._rank,
            self._parallel_size,
            steps,
            blocks,
            json.dumps(config, sort_keys=True),
        )

    def end_request(self) -> dict[str, Any]:
        self._remove_request_hooks()
        stack = self._stack
        manager = stack._context_manager
        context = manager.get_context(stack._context_names[0])
        cached = context.get_cached_steps()
        config = self._signature
        fn, bn = config["Fn_compute_blocks"], config["Bn_compute_blocks"]
        stats = {
            "rank": self._rank,
            "branch": self._branch,
            "parallel_size": self._parallel_size,
            "steps": self._steps,
            "stack_calls": context.get_accumulated_transformer_executed_steps(),
            "cached_steps": cached,
            "computed_steps": [entry["step"] for entry in self._trace if not entry["cached"]],
            "residual_diffs": dict(context.get_residual_diffs()),
            "step_trace": self._trace,
            "block_calls": self._block_counts,
            "Fn_block_calls": sum(self._block_counts[:fn]),
            "middle_block_calls": sum(self._block_counts[fn : len(self._block_counts) - bn]),
            "Bn_block_calls": sum(self._block_counts[len(self._block_counts) - bn :]) if bn else 0,
            "enable_taylorseer": config["enable_taylorseer"],
            "taylorseer_order": config["taylorseer_order"],
        }
        # Release residuals/derivatives before the much larger VAE stage.
        self._library.refresh_context(stack, cache_config=self._cache_config, calibrator_config=self._calibrator_config)
        manager.set_context(stack._context_names[0])
        logger.info("Cache-DiT end %s", json.dumps(stats, sort_keys=True))
        return stats

    def _remove_request_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def disable(self) -> None:
        self._remove_request_hooks()
        adapter, stack = self._adapter, self._stack
        self._adapter = None
        self._stack = None
        self._signature = None
        self._cache_config = None
        self._calibrator_config = None
        self._steps = 0
        self._block_counts = []
        self._trace = []
        if adapter is not None and self._library.BlockAdapter.is_normalized(adapter):
            try:
                self._library.disable_cache(adapter)
            except BaseException:
                # The library may leave forward wrapped even if a new runtime owns the stack next time.
                stack._xllm_cache_detach_failed = True
                raise
