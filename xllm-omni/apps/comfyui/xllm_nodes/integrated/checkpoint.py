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
        self._keys_by_shard: dict[str, set[str]] = {}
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
            for key, name in mapping.items():
                self._keys_by_shard.setdefault(name, set()).add(key)
            self._paths = tuple(directory / name for name in sorted(self._keys_by_shard))
            self.files = (index, *self._paths)
        else:
            self._paths = (directory / "diffusion_pytorch_model.safetensors",)
            self.files = self._paths
        self.size = sum(path.stat().st_size for path in self._paths)

    @contextmanager
    def open(self, check_interrupt: Callable[[], None] | None = None) -> Iterator[list[safe_open]]:
        with ExitStack() as stack:
            shards = []
            for path in self._paths:
                if check_interrupt is not None:
                    check_interrupt()
                shard = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                if self._keys_by_shard and set(shard.keys()) != self._keys_by_shard[path.name]:
                    raise ValueError(f"Incomplete checkpoint or mismatched shard index: {path}")
                shards.append(shard)
            yield shards
