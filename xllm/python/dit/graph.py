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

"""ACL graph capture and replay for diffusion transformer callables.

Like SGLang's diffusion graph runner, capture is explicit and idempotent;
uncaptured signatures execute eagerly. Tensor leaves in nested input containers
and dataclasses use persistent buffers, while scalar metadata specializes graphs.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any

import torch

from scripts.logger import logger


def _map_tensors(value: Any, fn: Callable[[torch.Tensor], Any]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {key: _map_tensors(value[key], fn) for key in sorted(value)}
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, fn) for item in value)
    if isinstance(value, list):
        return [_map_tensors(item, fn) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: _map_tensors(getattr(value, field.name), fn) for field in fields(value)})
    return value


def _input_signature(value: Any) -> tuple:
    if isinstance(value, torch.Tensor):
        return (torch.Tensor, value.shape, value.dtype, value.device)
    if isinstance(value, dict):
        return (dict, tuple((key, _input_signature(value[key])) for key in sorted(value)))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_input_signature(item) for item in value))
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value),
            tuple((field.name, _input_signature(getattr(value, field.name))) for field in fields(value)),
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value), value)
    raise TypeError(f"Unsupported DiT ACL graph input: {type(value).__name__}")


@dataclass
class _GraphEntry:
    inputs: dict[str, Any]
    tensors: tuple[torch.Tensor, ...]
    outputs: Any
    graph: Any


class DiTAclGraphRunner:
    def __init__(self, model: Callable[..., Any], device: torch.device, *, max_graphs: int = 2) -> None:
        self._model = model
        self._device = device
        self._stream = torch.npu.Stream(device=device)
        self._pool = torch.npu.graph_pool_handle()
        self._max_graphs = max_graphs
        self._graphs: dict[tuple, _GraphEntry] = {}
        self.captured_steps = 0
        self.replayed_steps = 0

    @torch.no_grad()
    def capture(self, **kwargs: Any) -> None:
        key = _input_signature(kwargs)
        if key in self._graphs:
            return
        if len(self._graphs) >= self._max_graphs:
            # Retire replays before releasing buffers from the previous layout.
            torch.npu.current_stream(self._device).synchronize()
            self._graphs.clear()
            self._pool = torch.npu.graph_pool_handle()
        static_inputs = _map_tensors(kwargs, torch.clone)
        tensors = []
        _map_tensors(static_inputs, tensors.append)
        caller_stream = torch.npu.current_stream(self._device)
        self._stream.wait_stream(caller_stream)
        with torch.npu.stream(self._stream):
            # Initialize operator workspaces and collectives outside capture.
            for _ in range(2):
                self._model(**static_inputs)
            self._stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, pool=self._pool, stream=self._stream, capture_error_mode="thread_local"):
                outputs = self._model(**static_inputs)
        caller_stream.wait_stream(self._stream)
        self._graphs[key] = _GraphEntry(static_inputs, tuple(tensors), outputs, graph)
        self.captured_steps += 1
        logger.info("DiT ACL graph captured: device=%s captures=%d", self._device, self.captured_steps)

    @torch.no_grad()
    def __call__(self, **kwargs: Any) -> Any:
        entry = self._graphs.get(_input_signature(kwargs))
        if entry is None:
            return self._model(**kwargs)
        sources = []
        _map_tensors(kwargs, sources.append)
        for target, source in zip(entry.tensors, sources, strict=True):
            target.copy_(source)
        # ACL capture records operations without producing the first result.
        entry.graph.replay()
        self.replayed_steps += 1
        # Outputs may share graph-pool memory across signatures and replays.
        return _map_tensors(entry.outputs, torch.clone)
