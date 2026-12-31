"""Simulated process groups for multi-rank branch-consensus tests.

Mirrors the contract used by the C++ strategy: every rank in a consensus group
calls ``allreduce`` with a one-element int64 tensor; the default reduction is
SUM, so any rank requesting refresh forces every rank to refresh.  All ranks
execute the same sequence of collectives because ``before_step`` synchronises
before the DiT call and the decision is shared.
"""

from __future__ import annotations

import threading
from typing import List

import torch


class _Hub:
    def __init__(self, world_size: int) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = int(world_size)
        self._barrier = threading.Barrier(self.world_size)
        self._slots: List[torch.Tensor | None] = [None] * self.world_size
        self._gather_slots: List[str | None] = [None] * self.world_size
        self._epoch = 0

    def allreduce_sum(self, rank: int, tensor: torch.Tensor) -> None:
        self._barrier.wait()
        self._slots[rank] = tensor.detach().clone()
        self._barrier.wait()
        total = sum(item.clone() for item in self._slots if item is not None)
        self._barrier.wait()
        self._slots[rank] = None
        tensor.copy_(total)

    def allgather_str(self, rank: int, value: str) -> List[str]:
        self._barrier.wait()
        self._gather_slots[rank] = value
        self._barrier.wait()
        out = [v if v is not None else "" for v in self._gather_slots]
        self._barrier.wait()
        self._gather_slots[rank] = None
        return out


class SimulatedProcessGroup:
    """Rank-local handle returned by :meth:`hub.handle`."""

    def __init__(self, hub: _Hub, rank: int, device: torch.device | str = "cpu") -> None:
        self._hub = hub
        self._rank = int(rank)
        self._device = torch.device(device)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._hub.world_size

    @property
    def device(self) -> torch.device:
        return self._device

    def allreduce(self, tensor: torch.Tensor) -> None:
        self._hub.allreduce_sum(self._rank, tensor)

    def allgather_config(self, fingerprint: str) -> List[str]:
        return self._hub.allgather_str(self._rank, fingerprint)


class SimulatedProcessGroupHub:
    """Create one hub per process group and hand out one handle per rank."""

    def __init__(self, world_size: int) -> None:
        self._hub = _Hub(world_size)

    def handle(self, rank: int, device: torch.device | str = "cpu") -> SimulatedProcessGroup:
        if not 0 <= rank < self._hub.world_size:
            raise ValueError("rank out of range")
        return SimulatedProcessGroup(self._hub, rank, device)
