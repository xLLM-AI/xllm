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

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch


def bind_parallel_similarity(
    manager: Any, reduce_mean: Callable[[torch.Tensor], torch.Tensor], parallel_size: int
) -> None:
    """Bind only this xLLM manager; Cache-DiT's AUTO mode cannot see C++ groups."""
    original = manager.similarity

    def similarity(
        self: Any,
        t1: torch.Tensor,
        t2: torch.Tensor,
        *,
        threshold: float,
        parallelized: bool = False,
        prefix: str = "Fn",
    ) -> bool:
        # Preserve v1.5.1's special threshold/shape semantics before reduction.
        if parallel_size == 1 or threshold <= 0 or threshold >= 1 or t1.shape != t2.shape:
            return original(t1, t2, threshold=threshold, parallelized=False, prefix=prefix)
        # The public config uses the library's default important-condition threshold (0).
        # Keep its packed tensor population, mean dtype and division semantics.
        stats = torch.stack(((t1 - t2).abs().mean(), t1.abs().mean()))
        stats = reduce_mean(stats)
        diff = (stats[0] / stats[1]).item()
        self.add_residual_diff(diff)
        return diff < threshold

    manager.similarity = MethodType(similarity, manager)
