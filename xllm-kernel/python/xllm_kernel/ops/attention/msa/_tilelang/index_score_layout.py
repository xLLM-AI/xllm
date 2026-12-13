# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host-side tiling for M3. Live request lengths never enter the specialization key."""

from typing import NamedTuple

from torch import Tensor


class IndexTiles(NamedTuple):
    cores: int
    group: int
    wave: int
    score_stride: int
    slots: int
    q_tile: int


def index_tiles(tokens: int, batch: int, width: int) -> IndexTiles:
    """Select tiling for the wide-table path (more than 16 logical columns)."""
    # Reuse each key page over more rows for prefill. Bound the FP32 staging
    # footprint by shrinking the page group as the query tile grows.
    rows = min(tokens, 2048)
    q_tile = 32 if rows >= 32 * batch else 16
    queries = max((rows + q_tile - 1) // q_tile, min(batch, rows))
    history = width - 1
    group = 256 // q_tile
    while group > 1 and queries * ((history + group - 1) // group) < 16:
        group //= 2
    cores = min(16, queries * ((history + group - 1) // group))
    # Bucket only scratch capacity. The kernel reads the actual table width
    # and query count from its input shapes, including on the last wave.
    stride = 1 << max(5, (history - 1).bit_length())
    # At most 8 MiB of rounded scores for M3's 1M-token context. Waves reuse it.
    wave = min(1 << (rows - 1).bit_length(), max(1, (4 * 1024 * 1024) // stride))
    # One packed row has one owner request, even when other requests are empty.
    # With at most one job per core, no consumer can race with a second producer.
    slots = 1 if tokens == 1 and history <= cores * group else 2
    return IndexTiles(cores, group, wave, stride, slots, q_tile)


def page_matrix(cache: Tensor) -> tuple[Tensor, int]:
    """Expose the exact storage span as contiguous rows, keeping the view's offset."""
    pool = cache.size(0)
    if cache.stride(1) != 128 or cache.stride(3) != 1:
        raise ValueError("Expected contiguous rows inside each index page")
    pitch = cache.stride(0) if pool > 1 else 128 * 128
    if pitch < 128 * 128 or pitch % 128:
        raise ValueError("Index pages must be non-overlapping with a row-aligned stride")
    pitch //= 128
    return cache.as_strided(((pool - 1) * pitch + 128, 128), (128, 1)), pitch
