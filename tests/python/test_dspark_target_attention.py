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
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu", reason="real target SFA tests require torch_npu")

from torch_npu.npu import NPUGraph, Stream

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.layers.attention import Attention
from xllm.python.model_executor.forward_context import (
    AclGraphExecutionState,
    ForwardContext,
    forward_context,
)

_HEADS = 8
_LATENT = 512
_ROPE = 64
_PAGE = 128
_WIDTH = 8
_TOPK = 2048
_SCALE = (_LATENT + _ROPE) ** -0.5


@dataclass
class _Case:
    query: torch.Tensor
    query_rope: torch.Tensor
    latent: torch.Tensor
    rope: torch.Tensor
    prefixes: tuple[int, ...]
    widths: tuple[int, ...]


@dataclass
class _Slot:
    context: ForwardContext
    query: torch.Tensor
    query_rope: torch.Tensor
    topk: torch.Tensor


def _make_case(widths: tuple[int, ...], phase: int) -> _Case:
    generator = torch.Generator().manual_seed(731 + phase)
    batch = len(widths)
    prefixes = tuple(value + phase % 3 for value in (126, 129, 253)[:batch])
    query = torch.randn(batch * _WIDTH, _HEADS, _LATENT, generator=generator) * 0.1
    query_rope = torch.randn(batch * _WIDTH, _HEADS, _ROPE, generator=generator) * 0.1
    latent = torch.randn(batch, 3 * _PAGE, 1, _LATENT, generator=generator) * 0.1
    rope = torch.randn(batch, 3 * _PAGE, 1, _ROPE, generator=generator) * 0.1
    return _Case(query.bfloat16(), query_rope.bfloat16(), latent.bfloat16(), rope.bfloat16(), prefixes, widths)


def _make_slot(query_widths: tuple[int, ...], device: torch.device, *, packed: bool) -> _Slot:
    batch = len(query_widths)
    rows = max(4, 1 << (sum(query_widths) - 1).bit_length()) if packed else batch * _WIDTH
    offsets = list(range(0, rows + 1, 1 if packed else _WIDTH))
    sequences = len(offsets) - 1
    key = torch.zeros(1 + batch * 3, _PAGE, 1, _LATENT, dtype=torch.bfloat16, device=device)
    value = torch.zeros(1 + batch * 3, _PAGE, 1, _ROPE, dtype=torch.bfloat16, device=device)
    caches = [
        LayerCache(
            key=key,
            value=value,
            index=torch.zeros(1 + batch * 3, _PAGE, 1, 128, dtype=key.dtype, device=device),
        )
    ]
    backend = NpuPagedAttentionBackend(
        Attention(_HEADS, 1, _LATENT, 0, 0, scale=_SCALE), device, key.dtype, is_mla=True
    )
    backend.bind_kv_caches(caches)
    metadata = SimpleNamespace(
        q_cu_seq_lens=torch.tensor(offsets, dtype=torch.int32, device=device),
        q_cu_seq_lens_host_values=offsets,
        kv_seq_lens=torch.full((sequences,), 3 * _PAGE, dtype=torch.int32, device=device),
        kv_seq_lens_host_values=[3 * _PAGE] * sequences,
        block_table=torch.zeros(sequences, 3, dtype=torch.int32, device=device),
        slot_mapping=torch.full((rows,), -1, dtype=torch.int32, device=device),
        has_kv_shard=False,
    )
    metadata.prepared_attention_state = backend.prepare_metadata(metadata)
    context = ForwardContext(backend, device, metadata, caches, execution_state=AclGraphExecutionState({}))
    return _Slot(
        context,
        torch.zeros(rows, _HEADS, _LATENT, dtype=key.dtype, device=device),
        torch.zeros(rows, _HEADS, _ROPE, dtype=key.dtype, device=device),
        torch.full((rows, 1, _TOPK), -1, dtype=torch.int32, device=device),
    )


def _fill_slot(slot: _Slot, case: _Case) -> list[int]:
    metadata = slot.context.metadata
    cache = slot.context.layer_caches[0]
    packed = metadata.q_cu_seq_lens_host_values[1] == 1
    batch = len(case.widths)
    table = torch.arange(1, 3 * batch + 1, dtype=torch.int32).view(batch, 3)[:, [0, 2, 1]]
    for target, source in ((cache.key, case.latent), (cache.value, case.rope)):
        target[1:].copy_(source.unflatten(1, (3, _PAGE))[:, [0, 2, 1]].flatten(0, 1))
    query = torch.zeros_like(slot.query, device="cpu")
    query_rope = torch.zeros_like(slot.query_rope, device="cpu")
    topk = torch.full_like(slot.topk, -1, device="cpu")
    tables = torch.zeros_like(metadata.block_table, device="cpu")
    lengths = torch.ones_like(metadata.kv_seq_lens, device="cpu")
    query_widths = case.widths if packed else (_WIDTH,) * batch
    mapping = [owner * _WIDTH + column for owner, width in enumerate(query_widths) for column in range(width)]
    for row, source in enumerate(mapping):
        owner, column = divmod(source, _WIDTH)
        query[row], query_rope[row] = case.query[source], case.query_rope[source]
        # Include all eight candidate indices. SFA must suppress future keys.
        length = case.prefixes[owner] + _WIDTH
        topk[row, 0, :length] = torch.arange(length, dtype=torch.int32)
        if packed:
            tables[row] = table[owner]
            lengths[row] = case.prefixes[owner] + column + 1
    if not packed:
        tables.copy_(table)
        lengths.copy_(torch.tensor([prefix + _WIDTH for prefix in case.prefixes], dtype=torch.int32))
    # Reserved block 0 has an initialized key, one visible KV row and no cache
    # publication. Do not use zero-length padding to bypass the SDK contract.
    topk[len(mapping) :, 0, 0] = 0
    slot.query.copy_(query)
    slot.query_rope.copy_(query_rope)
    slot.topk.copy_(topk)
    metadata.block_table.copy_(tables)
    metadata.kv_seq_lens.copy_(lengths)
    return mapping


def _attend(slot: _Slot) -> torch.Tensor:
    with forward_context(slot.context):
        backend = slot.context.attention_backend
        backend.prepare(slot.context.metadata, graph_mode=True)
        return backend.execute_mla(
            slot.query,
            slot.query_rope,
            None,
            None,
            SimpleNamespace(layer_id=0, qk_rope_head_dim=_ROPE),
            topk=slot.topk,
            cache_is_preprocessed=True,
        )


def _cpu_causal_attention(case: _Case) -> torch.Tensor:
    output = torch.empty_like(case.query)
    for owner, prefix in enumerate(case.prefixes):
        for column in range(_WIDTH):
            row = owner * _WIDTH + column
            length = prefix + column + 1
            latent = case.latent[owner, :length, 0].float()
            rope = case.rope[owner, :length, 0].float()
            scores = (case.query[row].float().matmul(latent.T) + case.query_rope[row].float().matmul(rope.T)) * _SCALE
            output[row] = scores.softmax(dim=-1).matmul(latent).bfloat16()
    return output


@pytest.mark.parametrize("widths", [(1,), (4,), (8,), (1, 1, 1), (1, 4, 3), (8, 8, 8)])
@torch.inference_mode()
def test_sfa_target_q8_matches_captured_packed_q1(widths: tuple[int, ...]) -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an available NPU")
    device = torch.device("npu", torch.npu.current_device())
    stream = Stream(device=device)
    with torch.npu.stream(stream):
        reference = _make_slot(widths, device, packed=False)
        slot = _make_slot(widths, device, packed=True)
        _fill_slot(slot, _make_case(widths, 0))
        for _ in range(2):
            _attend(slot)
        graph = NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = _attend(slot)
        for phase, live_widths in enumerate((widths, tuple(reversed(widths)), widths)):
            case = _make_case(live_widths, phase)
            mapping = _fill_slot(slot, case)
            graph.replay()
            _fill_slot(reference, case)
            expected = _cpu_causal_attention(case)
            actual = output.cpu()
            torch.testing.assert_close(_attend(reference).cpu(), expected, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(actual[: len(mapping)], expected[mapping], rtol=2e-2, atol=2e-2)
            padding = actual[len(mapping) :]
            torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=1e-6)
