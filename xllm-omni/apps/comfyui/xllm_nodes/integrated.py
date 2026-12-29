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
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.patcher_extension import CallbacksMP

if TYPE_CHECKING:
    from comfy.model_patcher import ModelPatcher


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

    @abstractmethod
    def forward_step(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        """Return a native ComfyUI prediction for one diffusion_model call."""

    @staticmethod
    def check_interrupt() -> None:
        throw_exception_if_processing_interrupted()

    def forward(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        with self.execution():
            return self.forward_step(x, timestep, **conditions)

    @contextmanager
    def execution(self) -> Iterator[None]:
        """Share loading and cancellation with pre-sampling model operations."""
        completed = False
        try:
            self.check_interrupt()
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

    def _detach(model: ModelPatcher, unpatch_all: bool) -> None:
        adapter.close()

    patcher.model.diffusion_model = adapter.eval()
    patcher.add_callback(CallbacksMP.ON_DETACH, _detach)
    return patcher
