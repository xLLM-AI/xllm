# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""Diffusers checkpoint manifest shared by placement and lazy loading."""

import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from safetensors import safe_open


class Checkpoint:
    def __init__(self, directory: Path, *, index_name: str = "diffusion_pytorch_model.safetensors.index.json") -> None:
        self.directory = directory
        index = directory / index_name
        self._keys: set[str] | None = None
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            if (
                not isinstance(mapping, dict)
                or not mapping
                or any(
                    not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
                    for name in mapping.values()
                )
            ):
                raise ValueError(f"Invalid checkpoint shard index: {index}")
            self._keys = set(mapping)
            self._paths = tuple(directory / name for name in sorted(set(mapping.values())))
        else:
            self._paths = (directory / "diffusion_pytorch_model.safetensors",)
        self.size = sum(path.stat().st_size for path in self._paths)

    @contextmanager
    def open(self, check_interrupt: Callable[[], None] | None = None) -> Iterator[list[safe_open]]:
        with ExitStack() as stack:
            shards = []
            for path in self._paths:
                if check_interrupt is not None:
                    check_interrupt()
                shards.append(stack.enter_context(safe_open(path, framework="pt", device="cpu")))
            if self._keys is not None and {key for shard in shards for key in shard.keys()} != self._keys:
                raise ValueError(f"Incomplete checkpoint: {self.directory}")
            yield shards
