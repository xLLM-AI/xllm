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

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class ExpandedDecodeMetadata:
    kv_seq_lens: torch.Tensor
    block_table: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    kv_seq_lens_host_values: list[int] | None


def resolve_expanded_decode_metadata(
    metadata: object,
    *,
    block_size: int,
) -> ExpandedDecodeMetadata | None:
    expanded = getattr(metadata, "expanded_decode_metadata", None)
    if expanded is None:
        return None

    kv_seq_lens = expanded.kv_seq_lens
    block_table = expanded.block_table
    indptr = expanded.paged_kv_indptr
    indices = expanded.paged_kv_indices
    last_page_lens = expanded.paged_kv_last_page_len
    missing = [
        name
        for name, tensor in (
            ("kv_seq_lens", kv_seq_lens),
            ("block_table", block_table),
            ("paged_kv_indptr", indptr),
            ("paged_kv_indices", indices),
            ("paged_kv_last_page_len", last_page_lens),
        )
        if tensor is None
    ]
    if missing:
        raise RuntimeError("expanded decode metadata is missing: " + ", ".join(missing))

    if block_table.dim() != 2:
        raise RuntimeError("expanded decode block_table must be two-dimensional")
    sequence_count = block_table.shape[0]
    slot_mapping = getattr(metadata, "slot_mapping", None)
    if slot_mapping is None or slot_mapping.dim() != 1 or slot_mapping.numel() != sequence_count:
        raise RuntimeError("expanded decode slot_mapping must contain one slot per token")
    for name, tensor in (
        ("kv_seq_lens", kv_seq_lens),
        ("paged_kv_last_page_len", last_page_lens),
    ):
        if tensor.dim() != 1 or tensor.numel() != sequence_count:
            raise RuntimeError(f"expanded decode {name} must contain one value per sequence")
    if indptr.dim() != 1 or indptr.numel() != sequence_count + 1:
        raise RuntimeError(
            "expanded decode paged_kv_indptr must contain one offset per sequence plus the terminal offset"
        )
    page_count = indices.numel()
    if indices.dim() != 1 or not page_count:
        raise RuntimeError("expanded decode paged_kv_indices must be a non-empty flat page list")

    host_values_source = getattr(expanded, "kv_seq_lens_host_values", None)
    host_values = list(host_values_source) if host_values_source is not None else None
    if host_values is not None and len(host_values) != sequence_count:
        raise RuntimeError("expanded decode kv_seq_lens_host_values must contain one value per sequence")
    if host_values and block_size > 0:
        if min(host_values) < 0:
            raise RuntimeError("expanded decode host KV lengths must be non-negative")
        if max(max(host_values), 1) > block_table.shape[1] * block_size:
            raise RuntimeError("expanded decode page count exceeds block-table capacity")

    if indptr.device.type == "cpu":
        if int(indptr[0]) != 0:
            raise RuntimeError("expanded decode paged_kv_indptr must start at zero")
        if not bool(torch.all(indptr[1:] >= indptr[:-1])):
            raise RuntimeError("expanded decode paged_kv_indptr must be monotonic")
        if int(indptr[-1]) != page_count:
            raise RuntimeError("expanded decode terminal page offset must match page count")
    if last_page_lens.device.type == "cpu":
        if not bool(torch.all(last_page_lens >= 1)):
            raise RuntimeError("expanded decode last-page lengths must be positive")
        if block_size > 0 and not bool(torch.all(last_page_lens <= block_size)):
            raise RuntimeError("expanded decode last-page lengths must not exceed block size")
    return ExpandedDecodeMetadata(
        kv_seq_lens=kv_seq_lens.to(torch.int32),
        block_table=block_table.to(torch.int32),
        paged_kv_indptr=indptr,
        paged_kv_indices=indices,
        paged_kv_last_page_len=last_page_lens,
        kv_seq_lens_host_values=host_values,
    )
