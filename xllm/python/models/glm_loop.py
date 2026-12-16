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

"""GLM-5.x text inference on Ascend with MXFP8 weights and paged BF16 KV."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.attention.backend import AttentionMetadata, LayerCache
from xllm.python.kernels_npu.mxfp import E8M0, dynamic_mx_quant, quant_matmul_mx
from xllm.python.kernels_npu.sparse_attention import lightning_indexer
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.linear import ColumnParallelLinear
from xllm.python.model_executor.cp_utils import CpContext, cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    in_acl_graph,
    record_layer_event,
    wait_for_kv_layer,
)
from xllm.python.model_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.base import PyModelBase
from xllm.python.platform import current_platform


class _Checkpoint(ScopedWeightLoader):
    def mx(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        weight, scale = self.get_tensor(name + ".weight"), self.get_tensor(name + ".weight_scale_inv")
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
            raise ValueError(f"Invalid MXFP8 tensor dtypes for {name}: {weight.dtype}, {scale.dtype}")
        if scale.shape != (weight.shape[0], weight.shape[1] // 32):
            raise ValueError(f"Invalid MXFP8 scale shape for {name}: {scale.shape}")
        return weight, scale


@dataclass(frozen=True)
class _Layout:
    prelude: int
    loop: int
    cycles: int
    coda: int
    window: int

    @property
    def loop_end(self) -> int:
        return self.prelude + self.loop

    @property
    def extra_slots(self) -> int:
        return (self.cycles - 1) * self.loop


class _MxLinear(nn.Module):
    def __init__(self, device: torch.device, *, scale_alg: int = 0) -> None:
        super().__init__()
        self.device = device
        self.scale_alg = scale_alg
        self.register_buffer("weight", None)
        self.register_buffer("scale", None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int, dim: int | None = None) -> None:
        weight, scale = ckpt.mx(name)
        if dim is not None:
            weight = weight.chunk(size, dim)[rank]
            scale = scale.chunk(size, dim)[rank]
        out, width = weight.shape
        self.weight = weight.T.contiguous().to(self.device)
        self.scale = scale.reshape(out, width // 64, 2).transpose(0, 1).contiguous().to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, s = dynamic_mx_quant(x.contiguous(), scale_alg=self.scale_alg)
        return quant_matmul_mx(q, self.weight, self.scale, s)


class _DenseMLP(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.gate = _MxLinear(device)
        self.up = _MxLinear(device)
        self.down = _MxLinear(device)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.gate.load(ckpt, name + "gate_proj", rank, size, 0)
        self.up.load(ckpt, name + "up_proj", rank, size, 0)
        self.down.load(ckpt, name + "down_proj", rank, size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate(x), self.up(x)
        q, scale = _swiglu_mx_quant(torch.cat((gate, up), dim=-1))
        return quant_matmul_mx(q, self.down.weight, self.down.scale, scale)


def _swiglu_mx_quant(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scales = torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        dst_type=torch.float8_e4m3fn,
    )
    return codes, scales.view(torch.uint8)


def _grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    groups: torch.Tensor,
    activation_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if activation_scale is None:
        x, activation_scale = dynamic_mx_quant(x)
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=[scale],
        per_token_scale=[activation_scale],
        split_item=2,
        group_type=0,
        group_list=groups,
        group_list_type=0,
        output_dtype=torch.bfloat16,
        per_token_scale_dtype=E8M0,
        scale_dtype=E8M0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
    )[0]


class _MoE(nn.Module):
    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.device = device
        self.experts = cfg["n_routed_experts"]
        self.owner_count = size
        self.ep_size = cfg.get("ep_size", size)
        self.ep_rank = cfg.get("ep_rank", rank)
        self.primary = self.ep_rank < size
        self.local = self.experts // self.ep_size
        self.start = self.ep_rank * self.local
        self.comm_name = cfg["ep_comm_name"]
        self.topk = cfg["num_experts_per_tok"]
        self.routed_scale = cfg["routed_scaling_factor"]
        self.shared = _DenseMLP(device)
        for name in ("gate", "correction", "w13", "s13", "w2", "s2"):
            self.register_buffer(name, None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.gate = ckpt.get_tensor(name + "gate.weight").to(self.device, torch.float32)
        self.correction = ckpt.get_tensor(name + "gate.e_score_correction_bias").to(self.device, torch.float32)
        if self.primary:
            self.shared.load(ckpt, name + "shared_experts.", rank, size)
        gate_up, gate_up_scales, down, down_scales = [], [], [], []
        for expert in range(self.start, self.start + self.local):
            prefix = f"{name}experts.{expert}."
            gate, gate_scale = ckpt.mx(prefix + "gate_proj")
            up, up_scale = ckpt.mx(prefix + "up_proj")
            weight, scale = ckpt.mx(prefix + "down_proj")
            gate_up.append(torch.cat((gate.view(torch.uint8), up.view(torch.uint8)), dim=0))
            gate_up_scales.append(torch.cat((gate_scale, up_scale), dim=0))
            down.append(weight.view(torch.uint8))
            down_scales.append(scale)
        self.w13, self.s13 = self._pack(gate_up, gate_up_scales)
        self.w2, self.s2 = self._pack(down, down_scales)

    def _pack(self, weights: list[torch.Tensor], scales: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        weight = torch.stack(weights).view(torch.float8_e4m3fn).to(self.device).transpose(1, 2)
        scale = torch.stack(scales).to(self.device)
        return weight, scale.reshape(*scale.shape[:2], -1, 2).transpose(1, 2)

    def _experts_forward(self, expanded: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        gate_up = _grouped_mm(expanded, self.w13, self.s13, groups)
        codes, scales = _swiglu_mx_quant(gate_up)
        return _grouped_mm(codes, self.w2, self.s2, groups, scales)

    def _dispatch_experts(
        self,
        x: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # TP has replicated rows. Dispatch each token once and let the layer's
        # existing FP32 TP reduction combine the returned rows and shared experts.
        owner_count = self.owner_count
        owned_rows = slice(self.ep_rank, None, owner_count) if self.primary else slice(0, 0)
        source = x[owned_rows]
        rows = source.shape[0]
        capacity = (x.shape[0] + owner_count - 1) // owner_count
        padding = capacity - rows
        source = F.pad(source, (0, 0, 0, padding)).contiguous()
        indices, weights = routing
        expert_ids = F.pad(indices[owned_rows].to(torch.int32), (0, 0, 0, padding)).contiguous()
        expert_scales = F.pad(weights[owned_rows], (0, 0, 0, padding)).contiguous()
        owned = torch.arange(capacity, device=x.device) < rows
        args = dict(
            group_ep=self.comm_name, ep_world_size=self.ep_size, ep_rank_id=self.ep_rank, moe_expert_num=self.experts
        )
        expanded, _, assist, counts, ep_counts, tp_counts, _ = torch_npu.npu_moe_distribute_dispatch_v2(
            x=source,
            expert_ids=expert_ids,
            x_active_mask=owned,
            expert_token_nums_type=1,
            **args,
        )
        groups = counts.to(torch.int64).cumsum(dim=0)
        if in_acl_graph():
            # Dispatch supplies fixed capacity and device-resident expert counts.
            # Assign unused rows to the final group, as zero inputs, so both
            # grouped matmuls cover the complete buffer on each replay.
            live = torch.arange(expanded.shape[0], device=x.device) < groups[-1]
            expanded = expanded.masked_fill(~live[:, None], 0)
            graph_groups = torch.cat((groups[:-1], torch.full_like(groups[-1:], expanded.shape[0])))
            returned = self._experts_forward(expanded, graph_groups).masked_fill(~live[:, None], 0)
        else:
            valid_rows = int(groups[-1].item())
            returned = torch.zeros_like(expanded)
            if valid_rows:
                returned[:valid_rows].copy_(self._experts_forward(expanded[:valid_rows], groups))
        combined = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=returned,
            expert_ids=expert_ids,
            assist_info_for_combine=assist,
            ep_send_counts=ep_counts,
            tp_send_counts=tp_counts,
            expert_scales=expert_scales,
            x_active_mask=owned,
            **args,
        )
        output = torch.zeros_like(x, dtype=torch.float32)
        output[owned_rows].copy_(combined[:rows])
        return output

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.gate).sigmoid()
        indices = (scores + self.correction).topk(self.topk, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scale
        return indices, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        indices, weights = self._route(x)
        # A5 MC2 sizes the window for the worst-case expert fan-out.
        # Leave headroom for communication bookkeeping and alignment.
        hidden = x.shape[-1]
        bytes_per_token = ((2 * hidden + 512) * self.experts + 2 * hidden * self.topk) * 2
        window_bytes = int(os.environ.get("HCCL_BUFFSIZE", "200")) * 1024**2
        per_rank = min(256, max(1, 9 * window_bytes // (10 * bytes_per_token)))
        dispatch_rows = self.owner_count * per_rank
        if x.shape[0] <= dispatch_rows:
            routed = self._dispatch_experts(x, (indices, weights))
        else:
            routed = torch.cat(
                [
                    self._dispatch_experts(tokens, (experts, scales))
                    for tokens, experts, scales in zip(
                        x.split(dispatch_rows), indices.split(dispatch_rows), weights.split(dispatch_rows), strict=True
                    )
                ]
            )
        return routed + self.shared(x).float() if self.primary else routed


@dataclass(frozen=True)
class _RequestRows:
    start: int
    stop: int
    slots: torch.Tensor
    causal_ends: torch.Tensor
    window_indices: torch.Tensor


@dataclass(frozen=True)
class _GraphRows:
    table: torch.Tensor
    lengths: torch.Tensor
    query_ends: torch.Tensor
    window: torch.Tensor
    page_size: int


def _graph_rows(metadata: AttentionMetadata, page_size: int, window: int, width_per_request: int = 1) -> _GraphRows:
    table = _block_table(metadata)
    # Padding lanes use reserved page zero. All lengths and indices are
    # derived from the runner's device buffers on every replay.
    lengths = metadata.kv_seq_lens
    if width_per_request > 1:
        # Each lane is a separate one-token query ending at its absolute
        # causal KV length. The runner retains one page table per request.
        offsets = torch.arange(1 - width_per_request, 1, dtype=lengths.dtype, device=table.device)
        lengths = (lengths[:, None] + offsets).flatten()
        table = table[:, None, :].expand(-1, width_per_request, -1).reshape(-1, table.shape[1]).contiguous()
    lengths = lengths.clamp_min(1)
    query_ends = torch.arange(1, table.shape[0] + 1, device=table.device, dtype=torch.int32)
    width = min(window, table.shape[1] * page_size)
    positions = (lengths[:, None] - window).clamp_min(0) + torch.arange(width, device=table.device, dtype=torch.int32)
    indices = positions.masked_fill(positions >= lengths[:, None], -1)
    return _GraphRows(table, lengths, query_ends, indices.unsqueeze(1), page_size)


def _block_table(metadata: AttentionMetadata) -> torch.Tensor:
    table = metadata.block_table
    if table is None:
        table = next((t for t in metadata.multi_block_tables if t is not None), None)
    if table is None:
        raise ValueError("GLM-5.x requires a paged block table")
    return table


def _request_rows(
    metadata: AttentionMetadata,
    page_size: int,
    window: int,
    device: torch.device,
) -> list[_RequestRows]:
    slot_table = _block_table(metadata)
    lengths = metadata.kv_seq_lens_host_values
    if not lengths:
        lengths = metadata.kv_seq_lens.tolist()
    offsets = metadata.q_cu_seq_lens_host_values
    if not offsets:
        offsets = metadata.q_cu_seq_lens.tolist()
    if offsets[0] != 0:
        offsets = [0, *offsets]
    if len(lengths) == len(offsets) and lengths[0] == 0:
        lengths = [end - start for start, end in zip(lengths[:-1], lengths[1:], strict=True)]
    requests = []
    for row, (start, end, length) in enumerate(zip(offsets[:-1], offsets[1:], lengths, strict=True)):
        positions = torch.arange(length, dtype=torch.int32, device=device)
        pages = slot_table[row].gather(0, (positions // page_size).long()).to(torch.int32)
        slots = (pages * page_size + positions % page_size).long()
        causal_ends = positions[length - (end - start) :] + 1
        width = min(window, length)
        window_indices = causal_ends[:, None] - width + torch.arange(width, device=device)
        requests.append(
            _RequestRows(
                start,
                end,
                slots,
                causal_ends,
                window_indices,
            )
        )
    return requests


def _pcp_request_rows(requests: list[_RequestRows], context: CpContext) -> list[_RequestRows]:
    segments = []
    offset = 0
    for request in requests:
        length = request.stop - request.start
        chunk = (length + 2 * context.cp_size - 1) // (2 * context.cp_size)
        for i, owner in enumerate((context.cp_rank, 2 * context.cp_size - 1 - context.cp_rank)):
            start = owner * chunk
            stop = min(start + chunk, length)
            if start < stop:
                local_start = offset + i * chunk
                # Give this segment its absolute prefix, ending with its last query.
                prefix = request.slots.numel() - length
                segments.append(
                    replace(
                        request,
                        start=local_start,
                        stop=local_start + stop - start,
                        slots=request.slots[: prefix + stop],
                        causal_ends=request.causal_ends[start:stop],
                        window_indices=request.window_indices[start:stop],
                    )
                )
        offset += 2 * chunk
    return segments


def _prepare_rows(
    metadata: AttentionMetadata, page_size: int, window: int, x: torch.Tensor, pcp: CpContext | None
) -> tuple[list[_RequestRows] | _GraphRows, torch.Tensor]:
    slots = metadata.slot_mapping.flatten().long()
    if in_acl_graph():
        width, remainder = divmod(x.shape[0], _block_table(metadata).shape[0])
        if remainder or width not in (1, 2, 4):
            raise ValueError("GLM-5.x graph decode requires 1, 2 or 4 rows per request")
        padding = torch.arange(slots.numel(), device=slots.device) % page_size
        return _graph_rows(metadata, page_size, window, width), torch.where(slots >= 0, slots, padding)
    requests = _request_rows(metadata, page_size, window, x.device)
    if pcp is not None:
        requests = _pcp_request_rows(requests, pcp)
    return requests, slots


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x[..., ::2], x[..., 1::2]
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (values * width**-0.5).to(x.dtype)


class _Indexer(nn.Module):
    def __init__(self, cfg: dict, device: torch.device, rope_dim: int) -> None:
        super().__init__()
        self.heads = cfg["index_n_heads"]
        self.dim = cfg["index_head_dim"]
        self.topk = cfg["index_topk"]
        self.rope_dim = rope_dim
        self.query = _MxLinear(device)
        self.key = _MxLinear(device)
        self.norm = nn.LayerNorm(self.dim, eps=1e-6, device=device, dtype=torch.float32)
        self.score = nn.Linear(cfg["hidden_size"], self.heads, bias=False, device=device, dtype=torch.float32)

    def load(self, ckpt: _Checkpoint, name: str) -> None:
        self.query.load(ckpt, name + "wq_b", 0, 1)
        self.key.load(ckpt, name + "wk", 0, 1)
        self.norm.weight.copy_(ckpt.get_tensor(name + "k_norm.weight"))
        self.norm.bias.copy_(ckpt.get_tensor(name + "k_norm.bias"))
        self.score.weight.copy_(ckpt.get_tensor(name + "weights_proj.weight"))

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rot, plain = x.split((self.rope_dim, self.dim - self.rope_dim), dim=-1)
        return _hadamard(torch.cat((_rope(rot, cos, sin), plain), dim=-1))

    def forward(
        self,
        x: torch.Tensor,
        q_c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: torch.Tensor,
        slots: torch.Tensor,
        requests: list[_RequestRows] | _GraphRows,
        pcp: CpContext | None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        # Maintain the index cache even when the current request takes the short-context shortcut.
        key = self.key(x)
        key = self._rotate(self.norm(key.float()).to(x.dtype).unsqueeze(1), cos, sin).squeeze(1)
        if pcp is not None:
            key = cp_merge_rows(key, pcp)
        storage = cache.view(-1, self.dim)
        storage.index_copy_(0, slots, key)
        if isinstance(requests, _GraphRows):
            width = min(self.topk, requests.table.shape[1] * requests.page_size)
            positions = torch.arange(width, device=x.device, dtype=torch.int32)[None, :]
            lengths = requests.lengths[:, None]
            if mtp_topk_indices is not None:
                positions = torch.where(lengths > self.topk, mtp_topk_indices[:, :width], positions)
            elif width == self.topk:
                q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), cos, sin)
                weights = self.score(x.float()) * self.heads**-0.5
                indices = lightning_indexer(
                    q.contiguous(),
                    cache.reshape(*cache.shape[:2], 1, self.dim),
                    weights.to(x.dtype).contiguous(),
                    requests.query_ends,
                    requests.lengths,
                    requests.table,
                    "TND",
                    "PA_BSND",
                    self.topk,
                    3,
                    2**63 - 1,
                    2**63 - 1,
                    False,
                )
                positions = torch.where(lengths > self.topk, indices.reshape(-1, self.topk), positions)
            # Keep one batched selection for all layers sharing this indexer.
            return [positions.expand(lengths.shape[0], -1)]
        # Eager execution scores and selects indices in Torch.
        use_scores = mtp_topk_indices is None and any(rows.slots.numel() > self.topk for rows in requests)
        if use_scores:
            q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), cos, sin).float()
            weights = self.score(x.float()) * self.heads**-0.5

        result = []
        for rows in requests:
            positions = torch.arange(rows.slots.numel(), device=x.device)
            if rows.slots.numel() <= self.topk:
                result.append(positions.expand(rows.stop - rows.start, -1))
                continue
            if mtp_topk_indices is not None:
                result.append(mtp_topk_indices[rows.start : rows.stop])
                continue
            keys = storage.index_select(0, rows.slots).float().T
            selected = []
            for start in range(rows.start, rows.stop, 8):
                stop = min(start + 8, rows.stop)
                local = slice(start - rows.start, stop - rows.start)
                scores = ((q[start:stop] @ keys) * self.dim**-0.5).relu()
                scores = (scores * weights[start:stop, :, None]).sum(dim=1)
                causal_ends = rows.causal_ends[local]
                scores.masked_fill_(positions[None, :] >= causal_ends[:, None], -torch.inf)
                selected.append(scores.topk(self.topk, dim=-1).indices)
            result.append(torch.cat(selected))
        return result


def _attention_linear(layer: _MxLinear, x: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 weights to BF16 for eager attention projections."""
    if in_acl_graph():
        return layer(x)
    exponent = layer.scale.permute(0, 2, 1).reshape(-1, layer.scale.shape[-2]).float() - 127
    blocked = layer.weight.contiguous().float().reshape(exponent.shape[0], 32, exponent.shape[1])
    weight = (blocked * torch.exp2(exponent).unsqueeze(1)).flatten(0, 1).to(torch.bfloat16)
    return x.to(torch.bfloat16) @ weight


def _gather_bank(
    storage: tuple[torch.Tensor, torch.Tensor],
    slots: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    slots = slots[indices.clamp_min(0)]
    key, rope = storage
    physical_slots = slots.flatten()
    latent = key.index_select(0, physical_slots)
    rotary = rope.index_select(0, physical_slots).to(latent.dtype)
    return torch.cat((latent, rotary), dim=-1).reshape(*slots.shape, key.shape[-1] + rope.shape[-1])


def _merge_banks(
    prefix: torch.Tensor, prefix_lse: torch.Tensor, window: torch.Tensor, window_lse: torch.Tensor
) -> torch.Tensor:
    prefix_empty = torch.isneginf(prefix_lse)
    window_empty = torch.isneginf(window_lse)
    delta = (window_lse - prefix_lse).masked_fill(prefix_empty & window_empty, 0)
    window_weight = torch.sigmoid(delta)
    prefix = prefix.masked_fill(prefix_empty, 0)
    window = window.masked_fill(window_empty, 0)
    return (prefix.float() * (1 - window_weight) + window.float() * window_weight).to(prefix.dtype)


def _decode_paged_banks(
    q: torch.Tensor,
    stored: tuple[torch.Tensor, torch.Tensor],
    prefix: tuple[torch.Tensor, torch.Tensor],
    rows: _GraphRows,
    indices: torch.Tensor,
    later_cycle: bool,
    latent_dim: int,
    scale: float,
) -> torch.Tensor:
    table, lengths, query_ends, page_size = rows.table, rows.lengths, rows.query_ends, rows.page_size
    query, rope = q.split((latent_dim, q.shape[-1] - latent_dim), dim=-1)
    query, rope = query.contiguous(), rope.contiguous()

    def attend(bank: tuple[torch.Tensor, torch.Tensor], selection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key, key_rope = (values.view(-1, page_size, 1, values.shape[-1]) for values in bank)
        output, maximum, denominator = torch.ops.xllm_kernel.paged_sparse_flash_attention_v2(
            query, key, selection, table, query_ends, lengths, rope, key_rope, scale
        )
        lse = (maximum + denominator.log()).squeeze(0).unsqueeze(-1)
        return output, lse

    selection = torch.where(indices < lengths[:, None], indices, -1).to(torch.int32).unsqueeze(1)
    prefix_out, prefix_lse = attend(prefix, selection)
    if not later_cycle:
        return prefix_out
    window_out, window_lse = attend(stored, rows.window)
    return _merge_banks(prefix_out, prefix_lse, window_out, window_lse)


def _attend(
    q: torch.Tensor,
    stored: tuple[torch.Tensor, torch.Tensor],
    prefix: tuple[torch.Tensor, torch.Tensor],
    requests: list[_RequestRows] | _GraphRows,
    topk: list[torch.Tensor],
    later_cycle: bool,
    latent_dim: int,
    scale: float,
) -> torch.Tensor:
    if isinstance(requests, _GraphRows):
        return _decode_paged_banks(q, stored, prefix, requests, topk[0], later_cycle, latent_dim, scale)
    # Keep both banks in one FP32 softmax for prefill and decode. Short BNSD
    # decode with separate latent and rotary inputs can stall on A5/CANN 9.1.
    output = []
    for rows, selected in zip(requests, topk, strict=True):
        for start in range(0, rows.stop - rows.start, 8):
            stop = min(start + 8, rows.stop - rows.start)
            indices = selected[start:stop]
            query = q[rows.start + start : rows.start + stop]
            valid = (indices >= 0) & (indices < rows.causal_ends[start:stop, None])
            keys = _gather_bank(prefix, rows.slots, indices)
            if later_cycle:
                window = rows.window_indices[start:stop]
                window_keys = _gather_bank(stored, rows.slots, window)
                keys = torch.cat((keys, window_keys), dim=1)
                valid = torch.cat((valid, window >= 0), dim=1)
            scores = torch.bmm(query.float(), keys.float().transpose(1, 2)) * scale
            mask = ~valid[:, None, :]
            prob = scores.masked_fill(mask, -torch.inf).softmax(dim=-1).masked_fill(mask, 0)
            output.append(torch.bmm(prob, keys[..., :latent_dim].float()).to(q.dtype))
    return torch.cat(output)


class _Mla(Attention):
    def __init__(self, cfg: dict, layer_id: int, device: torch.device, size: int) -> None:
        self.heads = cfg["num_attention_heads"] // size
        self.nope = cfg["qk_nope_head_dim"]
        self.rope = cfg["qk_rope_head_dim"]
        self.latent = cfg["kv_lora_rank"]
        self.q_rank = cfg["q_lora_rank"]
        self.v_dim = cfg["v_head_dim"]
        super().__init__(
            num_heads=self.heads,
            num_kv_heads=1,
            head_dim=self.nope + self.rope,
            scale=(self.nope + self.rope) ** -0.5,
            sliding_window=0,
            layer_id=layer_id,
        )
        self.device = device
        self.q_a = _MxLinear(device)
        self.q_b = _MxLinear(device)
        self.kv_a = _MxLinear(device)
        self.out = _MxLinear(device, scale_alg=1)
        self.q_norm = nn.RMSNorm(self.q_rank, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.kv_norm = nn.RMSNorm(self.latent, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.indexer = _Indexer(cfg, device, self.rope) if cfg["indexer_types"][layer_id] == "full" else None
        self.register_buffer("w_uk", None)
        self.register_buffer("w_uv", None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.q_a.load(ckpt, name + "q_a_proj", rank, size)
        self.q_b.load(ckpt, name + "q_b_proj", rank, size, 0)
        self.kv_a.load(ckpt, name + "kv_a_proj_with_mqa", rank, size)
        self.out.load(ckpt, name + "o_proj", rank, size, 1)
        self.q_norm.weight.copy_(ckpt.get_tensor(name + "q_a_layernorm.weight"))
        self.kv_norm.weight.copy_(ckpt.get_tensor(name + "kv_a_layernorm.weight"))
        # Absorb the KV expansion into query and output projections. This one
        # projection is represented in BF16 so both cycles share a latent cache.
        weight, scale = ckpt.mx(name + "kv_b_proj")
        weight = weight.chunk(size, dim=0)[rank]
        scale = scale.chunk(size, dim=0)[rank]
        values = weight.float().reshape(weight.shape[0], -1, 32)
        values = values * torch.exp2(scale.float().unsqueeze(-1) - 127)
        values = values.reshape(self.heads, self.nope + self.v_dim, self.latent)
        key, value = values.to(torch.bfloat16).to(self.device).split((self.nope, self.v_dim), dim=1)
        self.w_uk = key.contiguous()
        self.w_uv = value.transpose(1, 2).contiguous()
        if self.indexer is not None:
            self.indexer.load(ckpt, name + "indexer.")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        cache: LayerCache,
        source: LayerCache | None,
        requests: list[_RequestRows] | _GraphRows,
        topk: list[torch.Tensor] | None,
        pcp: CpContext | None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        q_c = self.q_norm(_attention_linear(self.q_a, x))
        kv = _attention_linear(self.kv_a, x)
        q = _attention_linear(self.q_b, q_c).view(-1, self.heads, self.nope + self.rope)
        q_nope, q_rope = q.split((self.nope, self.rope), dim=-1)
        q_rope = _rope(q_rope, cos, sin)
        k_c, k_rope = kv.split((self.latent, self.rope), dim=-1)
        if cache.key is None or cache.value is None:
            raise ValueError("GLM-5.x requires separate MLA latent and rotary caches")
        latent = self.kv_norm(k_c)
        rotary = _rope(k_rope[:, None], cos, sin).squeeze(1)
        if pcp is not None:
            latent, rotary = cp_merge_rows(torch.cat((latent, rotary), dim=-1), pcp).split(
                (self.latent, self.rope), dim=-1
            )
        cache.key.view(-1, self.latent).index_copy_(0, slots, latent)
        cache.value.view(-1, self.rope).index_copy_(0, slots, rotary)
        if source is None and self.indexer is not None:
            if cache.index is None:
                raise ValueError("GLM-5.x full indexer requires an index cache")
            topk = self.indexer(x, q_c, cos, sin, cache.index, slots, requests, pcp, mtp_topk_indices)
        if topk is None:
            raise ValueError("GLM-5.x attention requires indices from its full indexer")

        stored = cache.key.view(-1, self.latent), cache.value.view(-1, self.rope)
        q_latent = torch.bmm(q_nope.transpose(0, 1).contiguous(), self.w_uk).transpose(0, 1)
        q = torch.cat((q_latent, q_rope), dim=-1)
        prefix = stored
        if source is not None:
            if source.key is None or source.value is None:
                raise ValueError("GLM-5.x cycle-zero KV cache is missing")
            prefix = source.key.view(-1, self.latent), source.value.view(-1, self.rope)
        attended = _attend(
            q,
            stored,
            prefix,
            requests,
            topk,
            source is not None,
            self.latent,
            self.scale,
        )
        v = torch.bmm(attended.transpose(0, 1).contiguous(), self.w_uv).transpose(0, 1)
        projected = _attention_linear(self.out, v.reshape(-1, self.heads * self.v_dim))
        if pcp is not None and pcp.query_index.numel() != pcp.total_local:
            projected = projected.new_zeros((pcp.total_local, projected.shape[-1])).index_copy_(
                0, pcp.query_index, projected
            )
        return projected, topk


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_id: int, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.size = size
        self.cp_size = cfg["cp_size"]
        self.attn = _Mla(cfg, layer_id, device, size)
        norm_args = dict(eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.input_norm = nn.RMSNorm(cfg["hidden_size"], **norm_args)
        self.post_norm = nn.RMSNorm(cfg["hidden_size"], **norm_args)
        self.mlp = _MoE(cfg, device, rank, size) if cfg["mlp_layer_types"][layer_id] == "sparse" else _DenseMLP(device)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.input_norm.weight.copy_(ckpt.get_tensor(name + "input_layernorm.weight"))
        self.post_norm.weight.copy_(ckpt.get_tensor(name + "post_attention_layernorm.weight"))
        self.attn.load(ckpt, name + "self_attn.", rank, size)
        self.mlp.load(ckpt, name + "mlp.", rank, size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        cache: LayerCache,
        source: LayerCache | None,
        requests: list[_RequestRows] | _GraphRows,
        topk: list[torch.Tensor] | None,
        pcp: CpContext | None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attn, topk = self.attn(
            self.input_norm(x), cos, sin, slots, cache, source, requests, topk, pcp, mtp_topk_indices
        )
        from xllm.python.kernels_npu.triton.rms_norm import tp_add_rms_norm

        partials = distributed.tp_all_gather(attn, dim=0, world_size=self.size)
        normalized, x = tp_add_rms_norm(partials, x, self.post_norm.weight, self.post_norm.eps)
        if self.cp_size > 1 and isinstance(self.mlp, _MoE):
            # Only the first TP group owns routed inputs and shared experts.
            # All EP ranks participate, including those with no input rows.
            if pcp is not None:
                normalized = cp_merge_rows(normalized, pcp)
            ffn = self.mlp(normalized)
            if self.mlp.primary:
                distributed.tp_all_reduce(ffn)
            ffn = distributed.all_gather(ffn, 0, self.cp_size, "cp")[: ffn.shape[0]]
            if pcp is not None:
                ffn = cp_shard_rows(ffn, pcp)
        else:
            ffn = self.mlp(normalized)
            distributed.tp_all_reduce(ffn)
        return x + ffn.to(x.dtype), topk


class _GlmLoopModel(nn.Module):
    uses_paged_indexer = True

    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.layout = _Layout(
            *(cfg["loop_" + key] for key in ("prelude_layers", "layers", "cycles", "coda_layers", "swa_window"))
        )
        hidden = cfg["hidden_size"]
        self.embed_tokens = HiddenParallelEmbedding(
            cfg["vocab_size"], hidden // size, size, dtype=torch.bfloat16, device=device
        )
        self.layers = nn.ModuleList(_DecoderLayer(cfg, i, device, rank, size) for i in range(cfg["num_hidden_layers"]))
        self.gates = nn.ModuleList(
            nn.Linear(hidden, 1, device=device, dtype=torch.bfloat16) for _ in range(self.layout.cycles)
        )
        self.norm = nn.RMSNorm(hidden, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        rope = cfg["qk_rope_head_dim"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = get_forward_context()
        caches = context.layer_caches
        layout = self.layout
        if len(caches) != len(self.layers) + layout.extra_slots:
            raise ValueError("GLM-5.x requires one KV bank per effective layer")
        if caches[0].key is None:
            raise ValueError("GLM-5.x requires a paged MLA cache")
        x = self.embed_tokens(input_ids.flatten()) if inputs_embeds is None else inputs_embeds
        # Match the reference model's replicated path for short prompts.
        pcp = context.cp_context if x.shape[0] >= 256 and not in_acl_graph() else None
        if pcp is not None:
            x = cp_shard_rows(x, pcp)
            positions = cp_shard_positions(positions, pcp)
        angles = positions.reshape(-1, 1).float() * self.inv_freq
        cos, sin = angles.cos().to(x.dtype).unsqueeze(1), angles.sin().to(x.dtype).unsqueeze(1)
        page_size = caches[0].key.shape[1]
        requests, slots = _prepare_rows(context.metadata, page_size, layout.window, x, pcp)

        def run(
            value: torch.Tensor,
            physical: int,
            slot: int,
            source: LayerCache | None,
            indices: list[torch.Tensor] | None,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            wait_for_kv_layer(slot)
            result = self.layers[physical](value, cos, sin, slots, caches[slot], source, requests, indices, pcp)
            record_layer_event(slot)
            return result

        topk = None
        for physical in range(layout.prelude):
            x, topk = run(x, physical, physical, None, topk)
        cycle_zero_topk = []
        for cycle, gate in enumerate(self.gates):
            cycle_input = x
            beta = gate(F.rms_norm(cycle_input, (x.shape[-1],))).sigmoid()
            for offset, physical in enumerate(range(layout.prelude, layout.loop_end)):
                if cycle == 0:
                    x, topk = run(x, physical, physical, None, topk)
                    cycle_zero_topk.append(topk)
                else:
                    slot = physical + cycle * layout.loop
                    x, _ = run(x, physical, slot, caches[physical], cycle_zero_topk[offset])
            x = cycle_input + beta * (x - cycle_input)
        for physical in range(layout.loop_end, len(self.layers)):
            x, topk = run(x, physical, physical + layout.extra_slots, None, topk)
        hidden = self.norm(x)
        return cp_merge_rows(hidden, pcp) if pcp is not None else hidden


def _loop_config(config: dict, parallel: dict, device: torch.device) -> dict:
    size, rank = parallel["tp_size"], parallel["tp_rank"]
    cp_size, cp_rank = parallel["cp_size"], parallel.get("cp_rank", 0)
    if cp_size not in (1, 2) or any(parallel[key] != 1 for key in ("dp_size", "kv_split_size", "layerwise_split_size")):
        raise ValueError("GLM-5.x requires DP1, CP1/2, KV split 1 and a single layerwise split")
    expected_ep = (rank + size * cp_rank, size * cp_size)
    if size < 2 or not 0 <= cp_rank < cp_size or (parallel["ep_rank"], parallel["ep_size"]) != expected_ep:
        raise ValueError("GLM-5.x requires global EP ordered by CP then TP")
    if device.type != "npu" or current_platform.get_ascend_soc_generation() != "a5" or E8M0 is None:
        raise ValueError("GLM-5.x requires Ascend A5 with MXFP8 support")
    root = json.loads((Path(config["model_path"]) / "config.json").read_text())
    cfg = dict(root["text_config"])
    quant = root.get("quantization_config")
    if not quant or quant.get("quant_method") != "mxfp8":
        raise ValueError("GLM-5.x requires MXFP8 weights")
    if (quant["quant_method"], quant["fmt"], quant["scale_fmt"], quant["weight_block_size"]) != (
        "mxfp8",
        "e4m3",
        "ue8m0",
        [1, 32],
    ):
        raise ValueError("GLM-5.x requires [1,32] E4M3/UE8M0 MXFP8 weights")
    if any(
        cfg[key] % size
        for key in (
            "hidden_size",
            "vocab_size",
            "num_attention_heads",
        )
    ) or any(cfg[key] % (64 * size) for key in ("intermediate_size", "moe_intermediate_size")):
        raise ValueError("GLM-5.x weights are incompatible with the requested tensor parallel size")
    if cfg["n_routed_experts"] % parallel["ep_size"]:
        raise ValueError("GLM-5.x experts must divide evenly across EP ranks")
    if cfg["n_group"] != 1 or cfg["topk_group"] != 1 or not cfg["norm_topk_prob"]:
        raise ValueError("GLM-5.x requires single-group normalized sigmoid routing")
    if (
        not cfg["rope_interleave"]
        or not cfg["indexer_rope_interleave"]
        or cfg["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("GLM-5.x requires interleaved default RoPE")
    comm_name, ep_rank, ep_size = distributed.moe_ep_hccl_info(device)
    if (ep_rank, ep_size) != expected_ep:
        raise ValueError("GLM-5.x HCCL rank does not match expert ownership")
    cfg.update(ep_comm_name=comm_name, ep_rank=ep_rank, ep_size=ep_size, cp_size=cp_size)
    return cfg


class GlmLoopForCausalLM(PyModelBase):
    def __init__(self, config: dict, parallel_config: dict, device: torch.device) -> None:
        super().__init__()
        cfg = _loop_config(config, parallel_config, device)
        torch.use_deterministic_algorithms(True)
        self.size = parallel_config["tp_size"]
        self.rank = parallel_config["tp_rank"]
        self.model = _GlmLoopModel(cfg, device, self.rank, self.size)
        self.lm_head = ColumnParallelLinear(
            cfg["hidden_size"],
            cfg["vocab_size"] // self.size,
            self.size,
            gather_output=True,
            dtype=torch.bfloat16,
            device=device,
        )

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        tp_rank, tp_size = self.rank, self.size
        ckpt = _Checkpoint(state_dicts)
        prefix = "model.language_model."
        self.model.embed_tokens.weight.copy_(ckpt.get_tensor(prefix + "embed_tokens.weight").chunk(tp_size, 1)[tp_rank])
        self.lm_head.weight.copy_(ckpt.get_tensor("lm_head.weight").chunk(tp_size, 0)[tp_rank])
        self.model.norm.weight.copy_(ckpt.get_tensor(prefix + "norm.weight"))
        for cycle, gate in enumerate(self.model.gates):
            gate.weight.copy_(ckpt.get_tensor(f"loop_region_gate_1_{cycle}.weight"))
            gate.bias.copy_(ckpt.get_tensor(f"loop_region_gate_1_{cycle}.bias"))
        for layer_id, layer in enumerate(self.model.layers):
            layer.load(ckpt, f"{prefix}layers.{layer_id}.", tp_rank, tp_size)
            if tp_rank == 0 and (layer_id + 1) % 8 == 0:
                logger.info(f"GLM-5.x loaded {layer_id + 1}/{len(self.model.layers)} physical layers")


class _GlmLoopMtpModel(nn.Module):
    uses_paged_indexer = True

    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.embed_tokens: nn.Module | None = None
        hidden = cfg["hidden_size"]
        norm = dict(eps=cfg["rms_norm_eps"], dtype=torch.bfloat16, device=device)
        self.enorm = nn.RMSNorm(hidden, **norm)
        self.hnorm = nn.RMSNorm(hidden, **norm)
        self.norm = nn.RMSNorm(hidden, **norm)
        self.eh_proj = ColumnParallelLinear(
            2 * hidden, hidden // size, size, gather_output=True, dtype=torch.bfloat16, device=device
        )
        self.index_topk = cfg["index_topk"]
        self.layer = _DecoderLayer(cfg, 0, device, rank, size)
        rope = cfg["qk_rope_head_dim"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        if self.embed_tokens is None or input_embedding is None:
            raise RuntimeError("GLM-5.x MTP requires the target embedding and carried hidden states")
        context = get_forward_context()
        positions = positions.flatten()
        tokens = self.embed_tokens(input_ids.flatten()).masked_fill(positions[:, None] == 0, 0)
        x = self.eh_proj(torch.cat((self.enorm(tokens), self.hnorm(input_embedding)), dim=-1))
        angles = positions[:, None].float() * self.inv_freq
        cos, sin = angles.cos().to(x.dtype).unsqueeze(1), angles.sin().to(x.dtype).unsqueeze(1)
        (cache,) = context.layer_caches
        if cache.key is None:
            raise ValueError("GLM-5.x MTP requires a paged MLA cache")
        requests, slots = _prepare_rows(context.metadata, cache.key.shape[1], 1, x, None)
        wait_for_kv_layer(0)
        x, topk = self.layer(x, cos, sin, slots, cache, None, requests, None, None, mtp_topk_indices)
        record_layer_event(0)
        seeds = [_complete_topk_seed(indices, self.index_topk) for indices in topk]
        return self.norm(x), None, torch.cat(seeds)


def _complete_topk_seed(indices: torch.Tensor, topk: int) -> torch.Tensor:
    # A short seed must remain sequential when the next draft crosses Top-K.
    if indices.shape[1] == topk:
        return indices
    suffix = torch.arange(indices.shape[1], topk, device=indices.device, dtype=indices.dtype)
    return torch.cat((indices, suffix.expand(indices.shape[0], -1)), dim=1)


class GlmLoopMtpForCausalLM(PyModelBase):
    def __init__(self, config: dict, parallel_config: dict, device: torch.device) -> None:
        super().__init__()
        cfg = _loop_config(config, parallel_config, device)
        self.rank, self.size = parallel_config["tp_rank"], parallel_config["tp_size"]
        self.model = _GlmLoopMtpModel(cfg, device, self.rank, self.size)
        self.lm_head = None

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        ckpt = _Checkpoint(state_dicts)
        root = next(
            (
                r
                for r in ("model.language_model.layers.78.", "model.layers.78.", "model.layers.0.")
                if ckpt.has(r + "eh_proj.weight")
            ),
            "model.",
        )
        layer = "model.layers.0." if root == "model." else root
        self.model.layer.load(ckpt, layer, self.rank, self.size)
        head = root if ckpt.has(root + "shared_head.norm.weight") else "model."
        self.model.norm.weight.copy_(ckpt.get_tensor(head + "shared_head.norm.weight"))
        self.model.enorm.weight.copy_(ckpt.get_tensor(root + "enorm.weight"))
        self.model.hnorm.weight.copy_(ckpt.get_tensor(root + "hnorm.weight"))
        self.model.eh_proj.weight.copy_(ckpt.get_tensor(root + "eh_proj.weight").chunk(self.size, 0)[self.rank])
