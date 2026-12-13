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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from xllm.python import distributed
from xllm.python.model_executor.forward_context import get_forward_context

if TYPE_CHECKING:
    from xllm.python.attention.backend import ExecutionMetadataSource, LayerCache
    from xllm.python.model_executor.input_batch import InputBatch

_SHARED_EXPERT_STREAMS: dict[tuple[str, int | None], torch.npu.Stream] = {}


def shared_expert_stream(device: torch.device) -> torch.npu.Stream:
    key = (device.type, device.index)
    stream = _SHARED_EXPERT_STREAMS.get(key)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _SHARED_EXPERT_STREAMS[key] = stream
    return stream


@dataclass(frozen=True, slots=True)
class DpScatterState:
    """Slices a DP-gathered MoE output back to this rank's local tokens."""

    output_offset: int
    local_tokens: int
    enabled: bool

    def scatter(self, output: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            return output.narrow(0, self.output_offset, self.local_tokens)
        return output


# Shared no-op state for the single-DP path: its scatter returns the output
# unchanged, so one frozen instance is reused instead of allocating per forward.
_NO_SCATTER = DpScatterState(0, 0, False)


def dp_gather_tokens(
    hidden: torch.Tensor,
    dp_size: int,
    dp_rank: int,
) -> tuple[torch.Tensor, DpScatterState]:
    """All-gather this rank's tokens across the DP group for expert compute.

    Returns the gathered hidden states and the :class:`DpScatterState` that
    slices the computed output back to the local execution rows. Metadata
    already accounts for the dummy row materialized by an empty DP rank. The
    collective is fixed exactly when every rank executes the same row count;
    otherwise it is variable. ``dp_size <= 1`` is a no-op whose ``scatter``
    returns the output unchanged.
    """
    if dp_size <= 1:
        return hidden, _NO_SCATTER
    ctx = get_forward_context()
    execution_token_counts = tuple(ctx.metadata.dp_execution_token_counts)
    if len(execution_token_counts) != dp_size:
        raise RuntimeError(f"expected {dp_size} DP execution token counts, got {execution_token_counts}")
    local_tokens = hidden.shape[0]
    gathered, output_offset = distributed.gather_dp_execution_tokens(
        hidden,
        execution_token_counts,
        dp_rank,
    )
    return gathered, DpScatterState(output_offset, local_tokens, True)


def reduce_and_scatter(
    output: torch.Tensor,
    scatter_state: DpScatterState,
    *,
    reduce_results: bool,
    moe_tp_size: int,
    ep_size: int,
) -> torch.Tensor:
    """Reduce a routed-MoE output across its parallel axes, then slice back to local tokens.

    The reduce-then-scatter epilogue shared by the routed-MoE forwards (dense
    ``FusedMoE``, NPU Qwen3.5 experts): when ``reduce_results``, TP-reduce across the
    MoE tensor-parallel group and EP-reduce across the expert-parallel group, then
    slice the DP-gathered rows back to this rank via ``scatter_state``.
    """
    if reduce_results:
        if moe_tp_size > 1:
            distributed.moe_tp_all_reduce(output)
        if ep_size > 1:
            distributed.moe_ep_all_reduce(output)
    return scatter_state.scatter(output)


@dataclass(frozen=True)
class Eplv2CommPolicy:
    """One immutable policy per model; no device queries in the selector."""

    mc2_capacity: int
    mode: str = "auto"

    @classmethod
    def from_geometry(
        cls,
        hidden_size: int,
        num_experts: int,
        ep_size: int,
        topk: int,
        buffer_mb: int,
        token_limit: int = 512,
        mode: str = "auto",
    ) -> Eplv2CommPolicy:
        if mode not in ("auto", "mc2", "alltoall"):
            raise ValueError("EPLv2 communication mode must be auto, mc2 or alltoall")
        if buffer_mb <= 0 or not 0 < token_limit <= 512:
            raise ValueError("EPLv2 requires positive HCCL buffer MB and a MC2 token limit in [1, 512]")
        if ep_size <= 1 or num_experts <= 0 or num_experts % ep_size or not 0 < topk <= num_experts:
            raise ValueError("Invalid EPLv2 expert geometry")
        # A3 fullmesh/default EP window bound, including the default shared
        # slot. CANN specifies the window layout using two-byte activations
        # even when dispatch quantization is enabled; traffic compression does
        # not halve this allocation requirement.
        local_experts = num_experts // ep_size
        dispatch_row = ((2 * hidden_size + 64 + 511) // 512) * 512
        combine_row = ((2 * hidden_size + 511) // 512) * 512
        row_bytes = 2 * (local_experts * ep_size * dispatch_row + (topk + 1) * combine_row)
        capacity = min(token_limit, buffer_mb * 1024 * 1024 // row_bytes)
        if not 1024 <= hidden_size <= 8192 or topk > 16:
            capacity = 0
        return cls(capacity, mode)

    def graph_capture_token_limit(self, tp_size: int) -> int:
        """Limit graph buckets to the per-rank MC2 HCCL window after TP sharding."""
        return 0 if self.mode == "alltoall" else self.mc2_capacity * tp_size

    def select(self, source_rows: int, *, graph: bool = False) -> str:
        if source_rows <= 0:
            raise ValueError("EPLv2 source rows must include at least one padded row")
        eligible = source_rows <= self.mc2_capacity
        if self.mode == "mc2" and not eligible:
            raise ValueError(f"EPLv2 MC2 source rows {source_rows} exceed capacity {self.mc2_capacity}")
        backend = "mc2" if self.mode != "alltoall" and eligible else "alltoall"
        if graph and backend != "mc2":
            raise ValueError("EPLv2 All-to-AllV requires eager execution; Graph rows must fit MC2 capacity")
        return backend


@dataclass(slots=True)
class Eplv2Metadata:
    local_token_mask: torch.Tensor


class Eplv2MetadataBuilder:
    metadata_type = Eplv2Metadata

    def __init__(self, dp_size: int, dp_rank: int) -> None:
        if dp_size <= 0 or not 0 <= dp_rank < dp_size:
            raise ValueError(f"invalid EPLv2 DP geometry: size={dp_size}, rank={dp_rank}")
        self._dp_size = dp_size
        self._dp_rank = dp_rank

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        del layer_caches

    def build(
        self,
        input_batch: InputBatch,
        metadata: ExecutionMetadataSource,
    ) -> Eplv2Metadata:
        mask = torch.empty(
            input_batch.num_tokens,
            dtype=torch.bool,
            device=input_batch.input_ids.device,
        )
        result = Eplv2Metadata(mask)
        self.update_persistent(result, input_batch, metadata)
        return result

    def allocate_persistent(
        self,
        input_batch: InputBatch,
        metadata: ExecutionMetadataSource,
    ) -> Eplv2Metadata:
        capacity = input_batch.num_tokens_after_padding
        if capacity <= 0:
            raise ValueError("EPLv2 graph token capacity must be positive")
        return Eplv2Metadata(
            torch.zeros(
                capacity,
                dtype=torch.bool,
                device=input_batch.input_ids.device,
            )
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: ExecutionMetadataSource,
    ) -> None:
        if not isinstance(persistent_metadata, Eplv2Metadata):
            raise TypeError("EPLv2 received invalid persistent execution metadata")
        mask = persistent_metadata.local_token_mask
        if mask.dim() != 1 or mask.device != input_batch.input_ids.device:
            raise ValueError("EPLv2 local token mask must be a device one-dimensional tensor")
        if input_batch.num_tokens > mask.numel():
            raise RuntimeError(
                "EPLv2 local token mask capacity is smaller than the execution batch: "
                f"tokens={input_batch.num_tokens}, capacity={mask.numel()}"
            )
        # The graph runner supplies a live device mask for both empty DP
        # ranks and bucket padding. Its static counts describe capacity.
        padding = getattr(input_batch, "is_padding", None)
        if padding is not None:
            torch.logical_not(padding, out=mask)
            return
        if self._dp_size > 1:
            counts = getattr(metadata, "raw_dp_execution_token_counts", ())
            if len(counts) != self._dp_size:
                raise RuntimeError("EPLv2 local masks require raw execution counts for every DP rank")
            valid_rows = counts[self._dp_rank]
            if valid_rows < 0 or valid_rows > input_batch.num_tokens:
                raise RuntimeError(
                    "EPLv2 local active-token rows exceed the execution batch: "
                    f"rows={valid_rows}, tokens={input_batch.num_tokens}"
                )
        else:
            valid_rows = 0 if input_batch.is_dummy else input_batch.num_tokens
        mask[valid_rows:].zero_()
        mask[:valid_rows].fill_(True)


@dataclass(frozen=True, slots=True)
class TokenParallelLayout:
    num_tokens: int
    tp_size: int
    tp_rank: int
    routed_backend: str | None = None
    dispatch_rows: int | None = None

    def __post_init__(self) -> None:
        if self.num_tokens < 0 or self.tp_size <= 0 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("Invalid token-parallel layout")
        if self.dispatch_rows is not None and self.dispatch_rows < self.shard_tokens:
            raise ValueError("EP dispatch capacity must cover the local SP rows")

    @classmethod
    def from_dp(
        cls,
        num_tokens: int,
        tp_size: int,
        tp_rank: int,
        dp_size: int,
        dp_rank: int,
        execution_counts: Sequence[int] | None,
    ) -> TokenParallelLayout:
        """Separate TP-local ownership from the EP-wide dispatch capacity."""
        if dp_size <= 0 or not 0 <= dp_rank < dp_size:
            raise ValueError("Invalid data-parallel layout")
        if dp_size == 1:
            return cls(num_tokens, tp_size, tp_rank)
        if isinstance(execution_counts, torch.Tensor):
            raise TypeError("DP execution counts must be host metadata, not a device tensor")
        if execution_counts is None or len(execution_counts) != dp_size:
            raise ValueError("DP EPLv2 requires execution counts for every DP rank")
        counts = tuple(execution_counts)
        if any(not isinstance(count, int) or count <= 0 for count in counts):
            raise ValueError("DP execution counts must include positive materialized dummy rows")
        if counts[dp_rank] != num_tokens:
            raise ValueError("DP execution count does not match local token rows")
        local = cls(num_tokens, tp_size, tp_rank)
        return cls(
            num_tokens, tp_size, tp_rank, dispatch_rows=max(local.shard_tokens, (max(counts) + tp_size - 1) // tp_size)
        )

    @property
    def shard_tokens(self) -> int:
        return max(1, (self.num_tokens + self.tp_size - 1) // self.tp_size)

    @property
    def valid_tokens(self) -> int:
        """Structural rows owned by this rank, before the runtime activity mask."""
        return max(0, min(self.shard_tokens, self.num_tokens - self.tp_rank * self.shard_tokens))

    @property
    def dispatch_tokens(self) -> int:
        return self.shard_tokens if self.dispatch_rows is None else self.dispatch_rows

    def pad_dispatch(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 0 or tensor.shape[0] != self.shard_tokens:
            raise ValueError("Dispatch input must contain this rank's SP rows")
        return self._pad(tensor, self.dispatch_tokens)

    def _pad(self, tensor: torch.Tensor, rows: int) -> torch.Tensor:
        if tensor.shape[0] == rows:
            return tensor.contiguous()
        padded = tensor.new_empty((rows, *tensor.shape[1:]))
        padded[: tensor.shape[0]].copy_(tensor)
        padded[tensor.shape[0] :].zero_()
        return padded

    def shard(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 0 or tensor.shape[0] != self.num_tokens:
            raise ValueError("Token tensor does not match the full layout")
        start = min(self.tp_rank * self.shard_tokens, self.num_tokens)
        count = min(self.shard_tokens, self.num_tokens - start)
        local = tensor.narrow(0, start, count)
        return self._pad(local, self.shard_tokens)

    def reduce_scatter(self, partial: torch.Tensor, group_name: str = "tp") -> torch.Tensor:
        """Sum full-hidden TP/EP partials and return only this rank's token rows."""
        if partial.dim() == 0 or partial.shape[0] != self.num_tokens:
            raise ValueError("Partial tensor does not match the full token layout")
        padded = self._pad(partial, self.tp_size * self.shard_tokens)
        if self.tp_size == 1:
            return padded
        return distributed.reduce_scatter(padded, self.tp_size, group_name)

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 0 or tensor.shape[0] != self.shard_tokens:
            raise ValueError("Token tensor does not match the local layout")
        if self.tp_size == 1:
            return tensor[: self.num_tokens]
        gathered = distributed.tp_all_gather(tensor.contiguous(), 0, self.tp_size)
        return gathered[: self.num_tokens]


class _W8A8Experts(Protocol):
    gate: torch.nn.Linear
    e_score_correction_bias: torch.Tensor
    experts_w13: torch.Tensor
    experts_w2: torch.Tensor
    experts_w13_scale: torch.Tensor
    experts_w2_scale: torch.Tensor


def run_ep_moe_w8a8(
    experts: _W8A8Experts,
    hidden: torch.Tensor,
    layout: TokenParallelLayout,
    active_mask: torch.Tensor,
    *,
    mc2_group: str | None,
    ep_size: int,
    ep_rank: int,
    topk: int,
    swiglu_limit: float,
    topk_group: int = 1,
    n_group: int = 1,
    norm_topk_prob: bool = True,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    is_dummy: bool = False,
) -> torch.Tensor:
    """Route a local token shard. The caller applies scaling after the EP collective."""
    from xllm.python import kernels

    if layout.valid_tokens and not is_dummy:
        weights, indices = kernels.moe_gate_routing(
            experts.gate(hidden.float()),
            experts.e_score_correction_bias,
            topk,
            topk_group,
            n_group,
            norm_topk_prob,
            routed_scaling_factor=1.0,
        )
    else:
        # Empty source ranks must still evaluate their experts for remote tokens.
        weights = hidden.new_zeros((layout.shard_tokens, topk), dtype=torch.float32)
        indices = hidden.new_zeros((layout.shard_tokens, topk), dtype=torch.int32)
    if mc2_group is not None:
        hidden = layout.pad_dispatch(hidden)
        weights = layout.pad_dispatch(weights)
        indices = layout.pad_dispatch(indices)
        # Some eager models build the dispatch-sized mask once per batch.
        if active_mask.shape[0] == layout.shard_tokens:
            active_mask = layout.pad_dispatch(active_mask)
    output = kernels.ep_moe_w8a8(
        hidden,
        weights,
        indices,
        experts.experts_w13,
        experts.experts_w2,
        experts.experts_w13_scale,
        experts.experts_w2_scale,
        group_ep=mc2_group if mc2_group is not None else "moe_ep",
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_experts=experts.gate.out_features,
        x_active_mask=active_mask,
        swiglu_limit=swiglu_limit,
        use_all_to_all=mc2_group is None,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )
    return output if mc2_group is None else output[: layout.shard_tokens]
