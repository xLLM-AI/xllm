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

"""Local DiT boundary for ComfyUI model loaders. Import only at execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from weakref import ref

import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.patcher_extension import CallbacksMP

if TYPE_CHECKING:
    from comfy.model_patcher import ModelPatcher

    from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel


def _identity(tensor: torch.Tensor, scatter_heads: bool = False) -> torch.Tensor:
    return tensor


def single_device_parallel() -> tuple[TensorParallel, SequenceParallel]:
    """Use local tensors for TP1/SP1 without initializing distributed communication."""
    from xllm_omni.python.dit.parallel import SequenceParallel, TensorParallel

    return TensorParallel(0, 1, _identity, _identity), SequenceParallel(0, 1, _identity, _identity)


class IntegratedDiT(torch.nn.Module, ABC):
    """ComfyUI diffusion_model whose weights are owned by a local xLLM backend."""

    dtype: torch.dtype

    def __init__(self) -> None:
        super().__init__()
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Open the model-specific backend without loading a second ComfyUI DiT."""

    @abstractmethod
    def unload(self) -> None:
        """Release backend resources, including any from a partial load."""

    def validate_inputs(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> None:
        """Reject unsupported inputs before opening the backend."""

    @abstractmethod
    def forward_step(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        """Return a native ComfyUI prediction for one diffusion_model call."""

    @staticmethod
    def check_interrupt() -> None:
        throw_exception_if_processing_interrupted()

    def forward(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        with self.execution(validate=lambda: self.validate_inputs(x, timestep, **conditions)):
            return self.forward_step(x, timestep, **conditions)

    @contextmanager
    def execution(self, *, validate: Callable[[], None] | None = None) -> Iterator[None]:
        """Share loading and cancellation with pre-sampling model operations."""
        completed = False
        try:
            self.check_interrupt()
            if validate is not None:
                validate()
            if not self._loaded:
                # Arm cleanup before load so a partial initialization is released.
                self._loaded = True
                self.load()
                self.check_interrupt()
            yield
            self.check_interrupt()
            completed = True
        finally:
            if not completed:
                self.close()

    def close(self) -> None:
        if self._loaded:
            self._loaded = False
            self.unload()


def bind_model(patcher: ModelPatcher, adapter: IntegratedDiT) -> ModelPatcher:
    """Bind once to a new weightless model shell, before any patcher clones."""

    # Clones share the model and callbacks. An idle clone detaches during destruction.
    original = active = ref(patcher)

    def _activate(model: ModelPatcher) -> None:
        nonlocal active
        active = ref(model)

    def _close(model: ModelPatcher, unpatch_all: bool = False) -> None:
        nonlocal active
        if active() is model:
            active = original
            adapter.close()

    patcher.model.diffusion_model = adapter.eval()
    patcher.add_callback(CallbacksMP.ON_PRE_RUN, _activate)
    # Sampling may finish without detach. Release external weights before VAE placement.
    patcher.add_callback(CallbacksMP.ON_CLEANUP, _close)
    patcher.add_callback(CallbacksMP.ON_DETACH, _close)
    return patcher
