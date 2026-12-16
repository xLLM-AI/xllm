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

"""Token slot to flattened page address translation (Triton Ascend)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch_npu
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_LARGE_ELEMENTS = 32768
_BLOCK = 4096


@triton.jit
def _translate_kernel(
    slots,
    mapping,
    output,
    tokens,
    blocks,
    PAGE: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused power-of-two path: one program handles BLOCK tokens of one layer."""
    tl.static_assert(PAGE == (1 << SHIFT))
    pid = tl.program_id(0)
    layer = tl.program_id(1)
    index = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < tokens
    slot = tl.load(slots + index, valid, other=-1)
    safe = tl.maximum(slot, 0)
    logical = safe >> SHIFT
    offset = safe & (PAGE - 1)
    page = tl.load(
        mapping + layer.to(tl.int64) * blocks + logical,
        valid & (slot >= 0),
        other=0,
    )
    tl.store(
        output + layer.to(tl.int64) * tokens + index,
        tl.where(slot < 0, -1, page * PAGE + offset),
        valid,
    )


@triton.jit
def _logical_indices_kernel(
    slots,
    indices,
    tokens,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Emit INT64 logical page indices for the native gather path."""
    tl.static_assert(SHIFT >= 0 and SHIFT <= 30)
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < tokens
    slot = tl.load(slots + index, valid, other=0)
    # Use an explicit shift: do not rely on approximate integer division lowering.
    logical = tl.maximum(slot, 0) >> SHIFT
    tl.store(indices + index, logical.to(tl.int64), valid)


def _validate(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> tuple[int, int, bool]:
    if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
        raise ValueError("expected slots and mapping")
    if not isinstance(attributes, dict) or set(attributes) != {"block_size"}:
        raise ValueError("block_size is required")
    page = attributes["block_size"]
    if type(page) is not int or page < 1 or page > _INT32_MAX:
        raise ValueError("block_size must be an integer in [1, INT32_MAX]")
    slots, mapping = inputs
    for name, tensor in (("slots", slots), ("mapping", mapping)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise TypeError("inputs must be int32 tensors")
        if tensor.device.type != "npu":
            raise ValueError("inputs must be on NPU")
        # Logical contiguity does not prove the underlying layout: a tensor cast
        # to an internal NPU format can still report contiguous. Reject anything
        # that is not ND before the kernel interprets storage linearly.
        if torch_npu.get_npu_format(tensor) != torch_npu.Format.ND:
            raise ValueError(f"{name} must use ND format; storage offset is supported")
        if not tensor.is_contiguous():
            raise ValueError("inputs must be contiguous; storage offset is supported")
        if tensor.device != slots.device:
            raise ValueError("inputs must be on the same device")
        if tensor.numel() > _INT32_MAX:
            raise ValueError("inputs must be int32-indexable")
    if slots.dim() != 1:
        raise ValueError("slots must be 1-D")
    if mapping.dim() not in (1, 2) or mapping.shape[-1] < 1:
        raise ValueError("mapping must be [B] or [L, B] with B >= 1")
    layers = 1 if mapping.dim() == 1 else mapping.shape[0]
    blocks = mapping.shape[-1]
    if layers < 1:
        raise ValueError("layer count must be at least 1")
    # One-time preflight readback; excluded from prepared.run timing.
    slot_values = slots.cpu().tolist()
    rows = [mapping.cpu().tolist()] if mapping.dim() == 1 else mapping.cpu().tolist()
    if any(value < 0 for row in rows for value in row):
        raise ValueError("mapping must be non-negative")
    # The documented bound is on the physical page ids, not on the table width:
    # a small table can still hold a value whose translated address overflows.
    if max(value for row in rows for value in row) * page + page - 1 > _INT32_MAX:
        raise ValueError("mapping values must satisfy M * block_size + block_size - 1 <= INT32_MAX")
    if any((value // page) >= blocks for value in slot_values if value >= 0):
        raise ValueError("slots must stay inside the mapping")
    return layers, blocks, mapping.dim() == 1


class Prepared:
    """Validated fixed-shape call; reads the current inputs on the current stream."""

    def __init__(self, inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> None:
        self._inputs = tuple(inputs)
        self._page = attributes["block_size"]
        self._layers, self._blocks, self._single = _validate(self._inputs, attributes)
        self._tokens = self._inputs[0].numel()
        self._shape = (self._tokens,) if self._single else (self._layers, self._tokens)
        self._power_of_two = (self._page & (self._page - 1)) == 0
        self._shift = self._page.bit_length() - 1

    def run(self) -> torch.Tensor:
        slots, mapping = self._inputs
        if self._tokens == 0:
            return torch.empty(self._shape, dtype=torch.int32, device=slots.device)
        table = mapping.reshape(self._layers, self._blocks)
        page = self._page
        if not self._power_of_two:
            # Exact path for every size: native INT64 division and remainder.
            flat = slots.to(torch.int64)
            safe = flat.clamp_min(0)
            logical = safe // page
            output = table.index_select(1, logical) * page
            output = output + (safe % page).reshape(1, -1)
            output = torch.where(flat.reshape(1, -1) < 0, -1, output).to(torch.int32)
            return output.reshape(self._shape)
        block = min(_BLOCK, triton.next_power_of_2(self._tokens))
        if self._tokens * self._layers >= _LARGE_ELEMENTS:
            indices = torch.empty((self._tokens,), dtype=torch.int64, device=slots.device)
            with torch.npu.device(slots.device):
                _logical_indices_kernel[(triton.cdiv(self._tokens, block),)](
                    slots,
                    indices,
                    self._tokens,
                    SHIFT=self._shift,
                    BLOCK=block,
                )
            output = table.index_select(1, indices)
            # For powers of two the low bits are the exact in-page offset, so no
            # native INT32 remainder is needed; negative slots are masked last.
            output.mul_(page).add_(torch.bitwise_and(slots, page - 1).reshape(1, -1))
            output.masked_fill_(slots.reshape(1, -1) < 0, -1)
            return output.reshape(self._shape) if self._single else output
        output = torch.empty(self._shape, dtype=torch.int32, device=slots.device)
        with torch.npu.device(slots.device):
            _translate_kernel[(triton.cdiv(self._tokens, block), self._layers)](
                slots,
                mapping,
                output,
                self._tokens,
                self._blocks,
                PAGE=page,
                SHIFT=self._shift,
                BLOCK=block,
            )
        return output


def prepare(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> Prepared:
    """Validate the inputs once and prepare a fixed-shape call."""
    return Prepared(inputs, attributes)


def run(inputs: Sequence[torch.Tensor], attributes: dict[str, int]) -> torch.Tensor:
    """Validate the inputs and execute one call."""
    return prepare(inputs, attributes).run()
