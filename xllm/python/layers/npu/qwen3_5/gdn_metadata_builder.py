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

import math
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.gdn.mega import shared_linear_state_indices_out

from xllm.python.attention.backend import (
    CacheRowTable,
    ExecutionMetadataSource,
    LayerCache,
    SharedKVCacheLayout,
    detect_shared_kv_cache_layout,
    resolve_linear_state_io_indices,
)
from xllm.python.layers.npu.qwen3_5.gdn_metadata import (
    GdnDecodeMetadata,
    GdnDummyMetadata,
    GdnMetadata,
    GdnPrefillMetadata,
    GdnStateCache,
    GdnVerifyMetadata,
)

if TYPE_CHECKING:
    from xllm.python.model_executor.input_batch import InputBatch
    from xllm.python.models.qwen3_5 import Qwen3_5Config

_MEGA_GDN_CHUNK_SIZE = 128


class Qwen3_5GdnMetadataBuilder:
    metadata_type: type[object] = GdnMetadata

    def __init__(self, cfg: Qwen3_5Config) -> None:
        if cfg.linear_conv_kernel_dim != 4:
            raise NotImplementedError("Qwen3.5 MegaGdn requires convolution width 4")
        if cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128:
            raise NotImplementedError("Qwen3.5 MegaGdn requires K/V head dimension 128")
        if not math.isclose(cfg.rms_norm_eps, 1e-6, rel_tol=1e-6):
            raise NotImplementedError("MegaGdn requires a fixed epsilon of 1e-6")
        key_heads = cfg.linear_num_key_heads // cfg.tp_size
        if key_heads not in (1, 2, 4, 8, 16):
            raise NotImplementedError("MegaGdn requires a power-of-two local key-head count up to 16")
        self._num_value_heads = cfg.linear_num_value_heads // cfg.tp_size
        if not 0 < self._num_value_heads <= 4 * key_heads or self._num_value_heads % key_heads:
            raise NotImplementedError("MegaGdn requires one to four value heads per key head")
        self._layer_ids = tuple(i for i, kind in enumerate(cfg.layer_types) if kind == "linear_attention")
        self._conv_dim = (2 * key_heads + self._num_value_heads) * 128
        self._state_caches: dict[int, GdnStateCache] | None = None
        self._checkpoint_stride: int | None = None
        self._device: torch.device | None = None
        self._shared_layout: SharedKVCacheLayout | None = None
        self._layer_groups: dict[int, int] = {}
        self._group_slots: tuple[torch.Tensor, ...] = ()
        self._row_table: CacheRowTable | None = None
        self._padding_state_index: torch.Tensor | None = None

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        state_caches: dict[int, GdnStateCache] = {}
        device: torch.device | None = None
        shared_layout = detect_shared_kv_cache_layout(layer_caches)
        stride = shared_layout.checkpoint_stride if shared_layout is not None else None
        for layer_id in self._layer_ids:
            if layer_id >= len(layer_caches):
                raise ValueError(f"GDN cache is missing for layer {layer_id}")
            conv, ssm = layer_caches[layer_id].conv, layer_caches[layer_id].ssm
            if conv is None or ssm is None:
                raise ValueError(f"GDN state cache is missing for layer {layer_id}")
            if conv.dim() != 3 or conv.shape[0] <= 0 or conv.shape[2] != self._conv_dim:
                raise ValueError(f"GDN Conv cache has invalid geometry for layer {layer_id}")
            if ssm.dim() != 4 or ssm.shape[0] <= 0 or ssm.shape[1:] != (self._num_value_heads, 128, 128):
                raise ValueError(f"GDN SSM cache has invalid geometry for layer {layer_id}")
            if conv.dtype != torch.bfloat16 or ssm.dtype != torch.float32:
                raise ValueError(f"GDN state cache has invalid dtype for layer {layer_id}")
            if conv.device != ssm.device or (device is not None and device != conv.device):
                raise ValueError("Qwen3.5 GDN state caches must use one device")
            layer_stride = conv.shape[1] - 2
            if stride is not None and layer_stride != stride:
                raise ValueError("Qwen3.5 GDN caches must use one checkpoint stride")
            if shared_layout is None and ssm.shape[0] != layer_stride * conv.shape[0]:
                raise ValueError(f"GDN SSM cache has invalid checkpoint rows for layer {layer_id}")
            stride = layer_stride
            device = conv.device
            state_caches[layer_id] = cast(GdnStateCache, layer_caches[layer_id])
        self._state_caches = state_caches
        self._checkpoint_stride = stride
        self._device = device
        self._shared_layout = shared_layout
        self._layer_groups = {}
        self._group_slots = ()
        self._row_table = None
        self._padding_state_index = None
        if shared_layout is not None:
            # Slab storage allocates Conv and SSM rows independently for each
            # layer. Legacy fixed pages instead share one map per lane group.
            self._layer_groups = {
                layer_id: index if shared_layout.num_slabs else index // shared_layout.pages_per_slot
                for index, layer_id in enumerate(self._layer_ids)
            }
            group_slots: list[torch.Tensor] = [None] * shared_layout.num_linear_groups  # type: ignore[list-item]
            for layer_id, group in self._layer_groups.items():
                slots = layer_caches[layer_id].linear_state_slots
                assert slots is not None
                group_slots[group] = slots
            self._group_slots = tuple(group_slots)
            self._row_table = CacheRowTable(
                tuple(row for slots in group_slots for row in slots.unbind(0))
                if shared_layout.num_slabs
                else self._group_slots
            )
            # The where(out=...) overload requires tensor operands. Keep its
            # padding scalar on-device instead of allocating it per update.
            self._padding_state_index = torch.full((), -1, dtype=torch.int32, device=device)

    @property
    def decode_graph_checkpoint_stride(self) -> int | None:
        return self._checkpoint_stride

    def allocate_persistent(self, input_batch: InputBatch, metadata: ExecutionMetadataSource) -> GdnMetadata:
        return self.build(input_batch, metadata)

    def update_persistent(
        self, persistent_metadata: object, input_batch: InputBatch, metadata: ExecutionMetadataSource
    ) -> None:
        # Graph capture keeps the metadata object and its tensor addresses.
        # Build packed physical indices directly into their persistent owner;
        # copy other tensors without replacing the dataclass or its views.
        if not isinstance(persistent_metadata, GdnMetadata):
            raise TypeError("Qwen3.5 GDN persistent metadata has an invalid type")
        updated = self.build(input_batch, metadata, persistent_metadata=persistent_metadata)
        if type(updated) is not type(persistent_metadata):
            raise ValueError("Qwen3.5 GDN graph metadata changed execution mode during replay")
        for field_name in (
            "packed_state_indices",
            "state_indices",
            "num_accepted_tokens",
            "packed_to_dense",
            "cu_seqlens",
            "conv_read_indices",
            "conv_write_indices",
            "ssm_read_indices",
            "ssm_write_indices",
        ):
            current = getattr(persistent_metadata, field_name, None)
            replacement = getattr(updated, field_name, None)
            if current is replacement or current is None or replacement is None:
                continue
            if isinstance(current, tuple):
                if len(current) != len(replacement):
                    raise ValueError(f"Qwen3.5 GDN graph metadata group count changed for {field_name}")
            else:
                current, replacement = (current,), (replacement,)
            for current_group, replacement_group in zip(current, replacement, strict=True):
                if current_group.shape != replacement_group.shape or current_group.dtype != replacement_group.dtype:
                    raise ValueError(f"Qwen3.5 GDN graph metadata shape changed for {field_name}")
                if current_group is not replacement_group:
                    current_group.copy_(replacement_group)

    def build(
        self,
        input_batch: InputBatch,
        metadata: ExecutionMetadataSource,
        *,
        persistent_metadata: GdnMetadata | None = None,
    ) -> GdnMetadata:
        if self._state_caches is None or self._checkpoint_stride is None:
            raise RuntimeError("Qwen3.5 GDN state caches must be bound before execution")
        q_cu_seq_lens = input_batch.query_start_loc
        num_reqs = len(q_cu_seq_lens) - 1
        # A padded graph entry must capture the stateful path for later replays.
        if not num_reqs and input_batch.is_padding is None:
            return GdnDummyMetadata(self._state_caches)
        device = input_batch.input_ids.device
        if device != self._device:
            raise ValueError("Qwen3.5 GDN input and state caches must use one device")
        has_initial_state = metadata.has_initial_state
        width = self._checkpoint_stride
        if has_initial_state is None and width > 17:
            raise ValueError("Qwen3.5 MegaGdnMtpDecode requires 2 to 17 checkpoints per state slot")
        read_indices, write_indices = resolve_linear_state_io_indices(metadata)
        if write_indices is None:
            raise RuntimeError("Qwen3.5 GDN requires state indices")
        if has_initial_state is None:
            tokens = input_batch.num_tokens_after_padding
            if width > 1:
                batch_size = metadata.q_cu_seq_lens.numel() - 1
                if write_indices.shape != (batch_size,):
                    raise ValueError("Qwen3.5 MTP requires one state slot per request")
                accepted = metadata.num_accepted_tokens
                if accepted is not None and accepted.shape != (batch_size,):
                    raise ValueError("Qwen3.5 MTP accepted counts must be sequence-scoped")
                counts = getattr(metadata, "num_accepted_tokens_host_values", ())
                packed_to_dense = None
                ragged = batch_size * width != tokens
                if counts or ragged:
                    if (
                        accepted is not None
                        and counts
                        and (len(counts) != batch_size or any(count < 1 or count > width for count in counts))
                    ):
                        raise ValueError("Qwen3.5 MTP accepted counts must be in [1, checkpoint stride]")
                    offsets = metadata.q_cu_seq_lens_host_values
                    if len(offsets) != batch_size + 1 or offsets[0] != 0 or offsets[-1] != tokens:
                        raise ValueError("Qwen3.5 MTP offsets must describe every request and packed token")
                    lengths = [end - start for start, end in pairwise(offsets)]
                    if any(length <= 0 or length > width for length in lengths):
                        raise ValueError("Qwen3.5 MTP query lengths must be in [1, checkpoint stride]")
                    if ragged:
                        packed_to_dense = torch.tensor(
                            [row * width + offset for row, length in enumerate(lengths) for offset in range(length)],
                            dtype=torch.int64,
                            device=device,
                        )
                    if accepted is not None:
                        accepted = accepted.to(device=device, dtype=torch.int32).contiguous()
                elif accepted is not None and (
                    accepted.dtype != torch.int32 or accepted.device != device or not accepted.is_contiguous()
                ):
                    raise ValueError("Qwen3.5 MTP requires contiguous int32 accepted lengths per logical sequence")
                indices = write_indices.to(device=device, dtype=torch.int32).contiguous()
                if accepted is None:
                    accepted = torch.ones_like(indices)
                packed_indices = None
                if self._shared_layout is not None:
                    packed_indices = self._shared_state_indices(
                        indices,
                        out=persistent_metadata.packed_state_indices
                        if isinstance(persistent_metadata, GdnVerifyMetadata)
                        else None,
                    )
                return GdnVerifyMetadata(
                    self._state_caches,
                    indices,
                    accepted,
                    width,
                    packed_to_dense,
                    layer_groups=self._layer_groups,
                    packed_state_indices=packed_indices,
                )
            if write_indices.shape != (tokens,):
                raise ValueError("Qwen3.5 GDN decode requires one state slot per token")
            indices = write_indices.to(device=device, dtype=torch.int32).contiguous()
            if self._shared_layout is None:
                return GdnDecodeMetadata(self._state_caches, indices)
            packed = (
                persistent_metadata.packed_state_indices if isinstance(persistent_metadata, GdnDecodeMetadata) else None
            )
            if packed is None:
                packed_read = self._shared_state_indices(indices)
                packed = packed_read, packed_read.clone()
            else:
                self._shared_state_indices(indices, out=packed[0])
                packed[1].copy_(packed[0])
            return GdnDecodeMetadata(self._state_caches, indices, self._layer_groups, packed)
        if write_indices.shape != (num_reqs,) or q_cu_seq_lens[-1] != input_batch.num_tokens:
            raise ValueError("Qwen3.5 packed tokens and state rows must match the execution batch")
        cu_seqlens = metadata.q_cu_seq_lens
        if cu_seqlens.shape != (len(q_cu_seq_lens),):
            raise ValueError("Qwen3.5 cu_seqlens must match the execution batch")
        if has_initial_state.shape != write_indices.shape:
            raise ValueError("Qwen3.5 state validity must be sequence-scoped")
        indices = write_indices.to(device=device, dtype=torch.int32).contiguous()
        conv_read, conv_write, ssm_read, ssm_write = self._prefill_indices(
            indices
            if read_indices is write_indices
            else cast("torch.Tensor", read_indices).to(device=device, dtype=torch.int32).contiguous(),
            indices,
            has_initial_state.to(device=device, dtype=torch.bool),
        )
        return GdnPrefillMetadata(
            self._state_caches,
            conv_read,
            conv_write,
            ssm_read,
            ssm_write,
            cu_seqlens.to(device=device, dtype=torch.int32).contiguous(),
            sum(
                (end - start + _MEGA_GDN_CHUNK_SIZE - 1) // _MEGA_GDN_CHUNK_SIZE
                for start, end in pairwise(q_cu_seq_lens)
            )
            * self._num_value_heads,
            layer_groups=self._layer_groups,
        )

    def _prefill_indices(
        self,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        layout = self._shared_layout
        if layout is None or not layout.num_slabs:
            valid = has_initial_state & (read_indices > 0)
            conv_read = torch.where(valid, read_indices, -1)
            if layout is not None:
                conv_reads, conv_writes, ssm_reads, ssm_writes = (
                    tuple(layout.linear_state_indices(indices, role=role, slots=slots) for slots in self._group_slots)
                    for role in ("conv", "ssm")
                    for indices in (conv_read, write_indices)
                )
                return conv_reads, conv_writes, ssm_reads, ssm_writes
            stride = cast("int", self._checkpoint_stride)
            if stride == 1:
                return (conv_read,), (write_indices,), (conv_read,), (write_indices,)
            return (
                (conv_read,),
                (write_indices,),
                (torch.where(valid, read_indices * stride, -1),),
                (write_indices * stride,),
            )
        packed = self._shared_state_indices(torch.cat((read_indices, write_indices)))
        batch_size = read_indices.numel()
        packed_read = torch.where(has_initial_state[None, :, None], packed[:, :batch_size], -1)
        # Decode maps every nonpositive ID to -1. Prefill writes retain negative
        # sentinels and resolve logical zero through its writable scratch rows.
        assert self._row_table is not None
        rows = self._row_table.rows()
        scratch_rows = rows.view(len(self._group_slots), 2, rows.shape[1])[:, :, 0].unsqueeze(1)
        logical_write = write_indices[None, :, None]
        nonpositive_write = torch.where(logical_write == 0, scratch_rows, logical_write)
        packed_write = torch.where(logical_write > 0, packed[:, batch_size:], nonpositive_write)
        # MegaGdnPrefill consumes contiguous per-layer role indices. Pack all
        # roles together before exposing rows, rather than copying each layer.
        role_indices = torch.stack(
            (packed_read[:, :, 0], packed_write[:, :, 0], packed_read[:, :, 1], packed_write[:, :, 1])
        )
        return tuple(tuple(role.unbind(0)) for role in role_indices.unbind(0))

    def _shared_state_indices(self, indices: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        """Resolve all layer/role rows once at the cache metadata boundary."""
        assert self._shared_layout is not None and self._row_table is not None and self._padding_state_index is not None
        layout = self._shared_layout
        groups = len(self._group_slots)
        if out is not None and (
            out.shape != (groups, indices.numel(), 2) or out.dtype != indices.dtype or out.device != indices.device
        ):
            raise ValueError("Qwen3.5 GDN graph packed state indices changed shape, dtype, or device")
        rows = self._row_table.rows()
        if (
            layout.num_slabs
            and indices.device.type == "npu"
            and indices.dtype == torch.int32
            and indices.is_contiguous()
            and rows.dtype == torch.int32
            and rows.stride(1) == 1
            and rows.stride(0) >= rows.shape[1]
            and (out is None or out.is_contiguous())
        ):
            if out is None:
                out = indices.new_empty((groups, indices.numel(), 2))
            shared_linear_state_indices_out(indices, rows, out)
            return out
        rows = rows.index_select(1, indices.clamp_min(0).to(torch.int64))
        if layout.num_slabs:
            packed = rows.view(groups, 2, -1).transpose(1, 2).contiguous()
        else:
            conv = layout.conv_state_indices(rows).to(indices.dtype)
            packed = torch.stack((conv, rows * layout.ssm_row_stride), dim=-1)
        # Zero is the shared warmup/padding slot, never a live request. Kernels
        # skip its state access so padded lanes cannot race or touch scratch.
        return torch.where(indices[None, :, None] > 0, packed.to(indices.dtype), self._padding_state_index, out=out)
