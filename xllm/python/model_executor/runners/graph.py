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

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xllm.python.attention.backend import AttentionMetadata

CAPTURE_WARMUP_STEPS = 2


def decode_bucket(batch_size: int) -> int:
    if batch_size <= 1:
        return 1
    if batch_size <= 2:
        return 2
    if batch_size <= 4:
        return 4
    if batch_size <= 8:
        return 8
    return ((batch_size + 15) // 16) * 16


def max_decode_tokens(
    metadata: AttentionMetadata, dp_size: int, dp_rank: int, num_tokens: int, query_width: int
) -> int | None:
    counts: Sequence[int] | None = getattr(metadata, "dp_execution_token_counts", None)
    if counts is None or len(counts) != dp_size:
        raise RuntimeError(
            f"DP decode step requires valid dp_execution_token_counts (got {counts!r}, expected length {dp_size})."
        )
    if any(count <= 0 for count in counts):
        raise RuntimeError(f"DP execution token counts must be positive, got {counts}")
    if counts[dp_rank] != num_tokens:
        raise RuntimeError(
            f"DP token count differs from local input: rank={dp_rank}, rows={num_tokens}, counts={counts}"
        )
    sequences = getattr(metadata, "dp_sequence_counts", ())
    if sequences and (
        len(sequences) != dp_size
        or any(rows != max(1, requests) * query_width for rows, requests in zip(counts, sequences, strict=True))
    ):
        return None
    if not sequences and query_width > 1 and any(count % query_width for count in counts):
        return None
    return max(counts)
