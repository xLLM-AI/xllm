# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Token slot to flattened page address translation for paged KV cache."""

from __future__ import annotations

import torch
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
    TOKENS: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused power-of-two path: one program handles BLOCK tokens of one layer."""
    tl.static_assert(PAGE == (1 << SHIFT))
    pid = tl.program_id(0)
    layer = tl.program_id(1)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    valid = index < TOKENS
    slot = tl.load(slots + index, valid, other=-1)
    safe = tl.maximum(slot, 0)
    logical = safe >> SHIFT
    offset = safe & (PAGE - 1)
    page = tl.load(
        mapping + layer * BLOCKS + logical,
        valid & (slot >= 0),
        other=0,
    )
    tl.store(
        output + layer * TOKENS + index,
        tl.where(slot < 0, -1, page * PAGE + offset),
        valid,
    )


@triton.jit
def _logical_indices_kernel(
    slots,
    indices,
    TOKENS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Emit INT64 logical page indices for the native gather path."""
    tl.static_assert(SHIFT >= 0 and SHIFT <= 30)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < TOKENS
    slot = tl.load(slots + index, valid, other=0)
    # Use an explicit shift: do not rely on approximate integer division lowering.
    logical = tl.maximum(slot, 0) >> SHIFT
    tl.store(indices + index, logical.to(tl.int64), valid)


def _validate(slots: torch.Tensor, mapping: torch.Tensor, block_size: int) -> tuple[int, int, bool]:
    if not isinstance(slots, torch.Tensor) or not isinstance(mapping, torch.Tensor):
        raise TypeError("slots and mapping must be torch tensors")
    if type(block_size) is not int or not 1 <= block_size <= _INT32_MAX:
        raise ValueError("block_size must be an int in [1, INT32_MAX]")
    for tensor in (slots, mapping):
        if tensor.dtype != torch.int32:
            raise TypeError("slots and mapping must be int32 tensors")
        if tensor.device.type != "npu":
            raise ValueError("slots and mapping must be on NPU")
        if not tensor.is_contiguous():
            raise ValueError("slots and mapping must be contiguous")
        if tensor.device != slots.device:
            raise ValueError("slots and mapping must be on the same device")
    if slots.dim() != 1:
        raise ValueError("slots must be 1-D")
    if mapping.dim() not in (1, 2) or mapping.shape[-1] < 1:
        raise ValueError("mapping must be [B] or [L, B] with B >= 1")
    layers = 1 if mapping.dim() == 1 else mapping.shape[0]
    blocks = mapping.shape[-1]
    if layers < 1:
        raise ValueError("layer count must be at least 1")
    if slots.numel() > _INT32_MAX or mapping.numel() > _INT32_MAX:
        raise ValueError("tensor element count must not exceed INT32_MAX")
    if blocks * block_size - 1 > _INT32_MAX:
        raise ValueError("mapping bounds must fit in INT32")
    return layers, blocks, mapping.dim() == 1


def token_slot_address_translation(
    slots: torch.Tensor,
    mapping: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Translate packed token slots into flattened KV cache page addresses.

    ``slots`` is a contiguous INT32 ``[N]`` tensor of packed slot ids, in which a
    negative value denotes an empty slot. ``mapping`` holds physical page ids and
    is either ``[B]`` (single layer) or ``[L, B]``. The result is ``[N]`` or
    ``[L, N]`` INT32 with ``-1`` at every empty slot.

    The mapping is purely integral: ``slot // block_size`` selects the logical
    page and ``slot % block_size`` the in-page offset. Both operations are exact
    for every legal INT32 slot, including ``block_size`` that is not a power of
    two; the fused Triton path is used only when ``block_size`` is a power of two.
    """
    layers, blocks, single = _validate(slots, mapping, block_size)
    tokens = slots.numel()
    shape = (tokens,) if single else (layers, tokens)
    if tokens == 0:
        return torch.empty(shape, dtype=torch.int32, device=slots.device)
    power_of_two = (block_size & (block_size - 1)) == 0
    shift = block_size.bit_length() - 1
    table = mapping.reshape(layers, blocks)
    if not power_of_two:
        # Exact path for every size: native INT64 division and remainder.
        flat = slots.to(torch.int64)
        safe = flat.clamp_min(0)
        logical = safe // block_size
        output = table.index_select(1, logical) * block_size
        output = output + (safe % block_size).reshape(1, -1)
        output = torch.where(flat.reshape(1, -1) < 0, -1, output).to(torch.int32)
        return output.reshape(shape)
    if tokens * layers >= _LARGE_ELEMENTS:
        indices = torch.empty((tokens,), dtype=torch.int64, device=slots.device)
        block = min(_BLOCK, triton.next_power_of_2(tokens))
        _logical_indices_kernel[(triton.cdiv(tokens, block),)](
            slots,
            indices,
            tokens,
            shift,
            block,
        )
        output = table.index_select(1, indices)
        # For powers of two the low bits are the exact in-page offset, so no
        # native INT32 remainder is needed; negative slots are masked last.
        output.mul_(block_size).add_(torch.bitwise_and(slots, block_size - 1).reshape(1, -1))
        output.masked_fill_(slots.reshape(1, -1) < 0, -1)
        return output.reshape(shape) if single else output
    output = torch.empty(shape, dtype=torch.int32, device=slots.device)
    block = min(_BLOCK, triton.next_power_of_2(tokens))
    _translate_kernel[(triton.cdiv(tokens, block), layers)](
        slots,
        mapping,
        output,
        tokens,
        blocks,
        block_size,
        shift,
        block,
    )
    return output
