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
# ==============================================================================

"""Optional step reporting for a video gateway and H3 driver on the same host."""

from __future__ import annotations

import mmap
import os
import re
import struct
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Completed steps, cancellation flag, then two host monotonic timestamps.
_RECORD = struct.Struct("=i?3xdd")


class VideoProgress:
    # The driver owns the step counter and the gateway owns the cancellation byte.
    def __init__(self, shared: mmap.mmap) -> None:
        self._shared = shared

    @property
    def step(self) -> int:
        return struct.unpack_from("=i", self._shared)[0]

    @step.setter
    def step(self, value: int) -> None:
        struct.pack_into("=i", self._shared, 0, value)

    def mark(self, step: int, total: int) -> None:
        if step == 0:
            struct.pack_into("=d", self._shared, 8, time.monotonic())
        elif step == total:
            struct.pack_into("=d", self._shared, 16, time.monotonic())
        self.step = step

    def timings(self, index: int, sent: float, received: float) -> dict[str, float]:
        _, _, start, end = _RECORD.unpack(self._shared)
        if not end:
            return {}
        return {
            f"pre_denoise_{index}_s": start - sent,
            f"denoise_{index}_s": end - start,
            f"post_denoise_{index}_s": received - end,
        }

    def cancel(self) -> None:
        self._shared[4] = 1

    @property
    def cancelled(self) -> bool:
        return bool(self._shared[4])


@contextmanager
def video_progress(job_id: str | None, *, create: bool = False) -> Iterator[VideoProgress | None]:
    directory = os.getenv("XLLM_VIDEO_JOB_DIR")
    if not directory or not isinstance(job_id, str) or not re.fullmatch(r"video_[0-9a-f]{32}", job_id):
        yield None
        return
    path = Path(directory) / job_id
    try:
        file = path.open("x+b" if create else "r+b")
    except FileNotFoundError:
        if create:
            raise
        # The gateway may have already released a cancelled job.
        yield None
        return
    try:
        with file:
            if create:
                file.truncate(_RECORD.size)
            with mmap.mmap(file.fileno(), _RECORD.size) as shared:
                progress = VideoProgress(shared)
                if create:
                    progress.step = -1
                yield progress
    finally:
        if create:
            path.unlink(missing_ok=True)
