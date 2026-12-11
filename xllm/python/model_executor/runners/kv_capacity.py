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

"""Sparse page-capacity tiers for device-length attention graphs."""

from __future__ import annotations

from collections.abc import Sequence

# Match the C++ request-row decode profile context before query lookahead.
REQUEST_DECODE_WARMUP_CONTEXT_PAGES = 16


def request_decode_kv_capacity_buckets(
    page_size: int, max_pages: int, num_tokens: int, num_requests: int
) -> tuple[int, ...]:
    """Cover the full request-row KV context with capacities, largest first."""
    if any(type(value) is not int or value <= 0 for value in (page_size, max_pages, num_tokens, num_requests)):
        raise ValueError("Request-row decode graph page and query capacities must be positive integers")
    query_width = num_tokens // num_requests
    minimum_pages = REQUEST_DECODE_WARMUP_CONTEXT_PAGES + (query_width + page_size - 1) // page_size
    pages = min(1 << (minimum_pages - 1).bit_length(), max_pages)
    buckets = [pages]
    while pages < max_pages:
        pages = min(pages * 2, max_pages)
        buckets.append(pages)
    return tuple(reversed(buckets))


def kv_capacity_buckets(max_pages: int) -> tuple[int, ...]:
    """Retain full context with four-page, fourfold-growing graph tiers.

    A tier within a factor of two of the final capacity is folded into that
    final tier, including the ordinary runner's extra lookahead page. A step
    reads its whole tier, so the growth factor bounds how much KV a short
    sequence pays for.
    """
    if type(max_pages) is not int or max_pages <= 0:
        raise ValueError("Graph block-table capacity must be positive")
    pages = 4
    buckets = []
    while pages * 2 <= max_pages:
        buckets.append(pages)
        pages *= 4
    return (*buckets, max_pages)


def kv_capacity_bucket(
    kv_bounds: Sequence[int] | None, page_size: int, buckets: tuple[int, ...], source_pages: int
) -> int:
    """Select by scheduler-provided Host upper bounds without Device reads."""
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("Graph page size must be positive")
    if not kv_bounds or any(type(bound) is not int or bound <= 0 for bound in kv_bounds):
        raise ValueError("KV capacity selection requires positive Host KV upper bounds")
    required_pages = (max(kv_bounds) + page_size - 1) // page_size
    if required_pages > buckets[-1]:
        raise ValueError("Host KV upper bound exceeds the full block-table capacity")
    if required_pages > source_pages:
        raise ValueError("Host KV upper bound exceeds the source block table")
    return next(pages for pages in buckets if pages >= required_pages)
