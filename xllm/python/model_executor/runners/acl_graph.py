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

"""Capture and task-update mechanics shared by the two ACL input owners."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python.attention.backend import AttentionBackend, AttentionMetadata, LinearVerifyGraphInputs
from xllm.python.attention.expanded_decode_metadata import ExpandedDecodeMetadata
from xllm.python.model_executor.forward_context import (
    AclGraphCaptureContext,
    AclGraphTask,
    EplbRuntimeState,
    ForwardContext,
    borrow_acl_graph_tensor,
    forward_context,
)
from xllm.python.model_executor.runners.base import BaseRunner, ModelExecutionOutput
from xllm.python.model_executor.runners.decode_cuda_graph import _CAPTURE_WARMUP_STEPS

_GRAPH_POOL: tuple[int, int] | None = None


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from xllm.python.model_executor.forward_context import AclGraphExecutionState
    from xllm.python.model_executor.input_batch import InputBatch


def _get_graph_pool() -> tuple[int, int]:
    global _GRAPH_POOL
    if _GRAPH_POOL is None:
        _GRAPH_POOL = torch.npu.graph_pool_handle()
    return _GRAPH_POOL


def device_capture_lock(device: torch.device) -> object:
    """Hold the worker's per-device capture lock for the duration of a capture.

    The worker takes this lock around the H2D copies that prepare the next
    batch, because they break an ACL graph capture even when the streams
    differ and the capture mode is thread-local. A build without the native
    bridge, such as a standalone test, has nothing to serialise against.
    """
    try:
        import xllm_runtime
    except ImportError:
        return nullcontext()
    lock = getattr(xllm_runtime, "DeviceCaptureLock", None)
    if lock is None:
        return nullcontext()
    return lock(device_index=device.index or 0)


@dataclass(slots=True)
class StaticGraphAttentionMetadata:
    slot_mapping: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_last_page_len: torch.Tensor
    qo_indptr: torch.Tensor | None = None
    q_cu_seq_lens: torch.Tensor | None = None
    q_cu_seq_lens_host_values: list[int] | None = None
    kv_cu_seq_lens: torch.Tensor | None = None
    kv_seq_lens_host: torch.Tensor | None = None
    kv_seq_lens_host_values: list[int] | None = None
    fia_workspace_kv_length: int | None = None
    fixed_graph_kv_bound: bool = False
    q_seq_lens_host: torch.Tensor | None = None
    new_cache_slots_host_values: list[int] | None = None
    paged_kv_indptr_host: torch.Tensor | None = None
    paged_kv_last_page_len_host: torch.Tensor | None = None
    block_table: torch.Tensor | None = None
    shared_full_block_table: torch.Tensor | None = None
    shared_full_slot_mapping: torch.Tensor | None = None
    shared_full_read_padding_page: int = 0
    kv_seq_lens: torch.Tensor | None = None
    linear_state_indices: torch.Tensor | None = None
    linear_verify_graph: LinearVerifyGraphInputs | None = None
    num_accepted_tokens: torch.Tensor | None = None
    num_accepted_tokens_host_values: Sequence[int] = ()
    linear_state_read_indices: torch.Tensor | None = None
    linear_state_write_indices: torch.Tensor | None = None
    has_initial_state: torch.Tensor | None = None
    dp_execution_token_counts: Sequence[int] = ()
    dp_global_sequence_nums: tuple[int, ...] = ()
    dp_is_decode: tuple[int, ...] = ()
    q_seq_lens: torch.Tensor | None = None
    kpool_query_lens: tuple[int, ...] = ()
    kpool_query_lens_device: torch.Tensor | None = None
    expanded_decode_metadata: ExpandedDecodeMetadata | None = None
    is_prefill: bool = False
    is_chunked_prefill: bool = False
    mega_moe_token_mask: torch.Tensor | None = None
    is_mixed: bool = False
    is_dummy: bool = False
    # KV rows address either individual tokens or complete query requests.
    decode_kv_per_request: bool = False
    decode_query_width: int | None = None
    is_target_verify: bool = False
    local_slot_mapping: torch.Tensor | None = None
    kv_split_size: int = 1
    kv_split_rank: int = 0
    has_kv_shard: bool = False
    multi_block_tables: Sequence[torch.Tensor | None] = ()
    dsa_metadata: object | None = None
    dsa_positions: torch.Tensor | None = None
    dsa_cos_sin: torch.Tensor | None = None
    dsa_c4_cos_sin: torch.Tensor | None = None
    dsa_c128_cos_sin: torch.Tensor | None = None
    dsa_graph_mode: bool = False
    dsa_graph_block_table_cols: int = 0
    dsa_graph_token_capacity: int = 0
    prepared_attention_state: object | None = None


class AclGraphEntry:
    batch_size: int
    graph: torch.npu.NPUGraph
    static_input_ids: torch.Tensor
    static_positions: torch.Tensor
    static_metadata: StaticGraphAttentionMetadata
    static_output: ModelExecutionOutput
    execution_state: AclGraphExecutionState
    graph_tasks: list[AclGraphTask]
    static_tensor_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    num_context_tokens: int

    __slots__ = (
        "batch_size",
        "slot",
        "mega_moe_token_counts",
        "graph",
        "static_output",
        "static_tensor_inputs",
        "num_context_tokens",
        "static_input_ids",
        "static_positions",
        "static_input_embedding",
        "static_mtp_topk_indices",
        "static_metadata",
        "kv_seq_lens_delta",
        "expanded_query_cu_seq_lens",
        "graph_tasks",
        "execution_state",
        "eplb",
        "layer_shared_cache",
        "is_padding",
        "replay_logged",
        "kv_capacity_pages",
    )

    def __init__(self) -> None:
        self.graph = None
        # Index of the runner slot whose static input storage this entry reads.
        self.slot = 0
        self.eplb: EplbRuntimeState | None = None
        self.kv_capacity_pages = 0
        self.is_padding: torch.Tensor | None = None
        self.layer_shared_cache: dict[object, object] = {}


class AclGraphRunner(BaseRunner):
    """Shared device operations; subclasses own input storage and cache policy."""

    def __init__(self, model: nn.Module, attention_backend: AttentionBackend, device: torch.device) -> None:
        super().__init__(model, attention_backend, device)
        self._update_stream: torch.npu.Stream | None = None
        self._replay_done_event: torch.npu.Event | None = None
        self._update_done_event: torch.npu.Event | None = None
        self._capture_error_mode = "global"

    def _bind_graph_input_batch(self, entry: AclGraphEntry, input_batch: InputBatch | None) -> None:
        if not self.execution_metadata_builders:
            return
        if input_batch is None:
            raise RuntimeError("execution metadata builders require upstream InputBatch metadata")
        is_padding = entry.is_padding
        if is_padding is None:
            with torch.inference_mode(False):
                is_padding = torch.empty(
                    entry.static_input_ids.numel(), dtype=torch.bool, device=entry.static_input_ids.device
                )
            entry.is_padding = is_padding
        is_padding.fill_(True)
        is_padding[: input_batch.query_start_loc[input_batch.num_reqs]].fill_(False)
        graph_input_batch = input_batch.bind_graph_inputs(
            entry.static_input_ids,
            entry.static_positions,
            is_padding,
        )
        execution_contexts = entry.layer_shared_cache
        if not execution_contexts:
            with torch.inference_mode(False):
                for builder in self.execution_metadata_builders:
                    execution_contexts[builder.metadata_type] = builder.allocate_persistent(
                        graph_input_batch, entry.static_metadata
                    )
        for builder in self.execution_metadata_builders:
            builder.update_persistent(
                execution_contexts[builder.metadata_type], graph_input_batch, entry.static_metadata
            )

    @staticmethod
    def _fill_mega_moe_token_mask(entry: AclGraphEntry, token_counts: Sequence[int]) -> None:
        mask = entry.static_metadata.mega_moe_token_mask
        if mask is None:
            return
        token_counts = tuple(token_counts)
        padded_batch_size = entry.batch_size
        dp_size = mask.numel() // padded_batch_size
        if len(token_counts) != dp_size or any(count < 0 or count > padded_batch_size for count in token_counts):
            raise RuntimeError(
                f"MegaMoe token counts must fit {dp_size} ACL graph batch buckets: "
                f"counts={token_counts}, bucket={padded_batch_size}"
            )
        if token_counts == getattr(entry, "mega_moe_token_counts", None):
            return
        mask.zero_()
        for rank, count in enumerate(token_counts):
            if count:
                start = rank * padded_batch_size
                mask[start : start + count].fill_(1)
        entry.mega_moe_token_counts = token_counts

    def _prepare_graph_eplb_state(
        self,
        entry: AclGraphEntry,
        eplb: EplbRuntimeState | None,
        metadata: AttentionMetadata,
    ) -> None:
        entry_eplb = entry.eplb
        if eplb is None:
            if entry_eplb is not None:
                raise RuntimeError("EPLB state changed after ACL graph capture")
            return
        source_mask = eplb.decode_token_mask
        if entry.graph is None:
            destination = None
            if source_mask is not None:
                with torch.inference_mode(False):
                    destination = torch.empty(
                        entry.batch_size * self.dp_size, dtype=source_mask.dtype, device=source_mask.device
                    )
            entry.eplb = EplbRuntimeState(
                expert_load_data=eplb.expert_load_data,
                decode_token_mask=destination,
                is_graph_warmup=eplb.is_graph_warmup,
            )
        else:
            if entry_eplb is None:
                raise RuntimeError("EPLB state changed after ACL graph capture")
            if entry_eplb.expert_load_data.data_ptr() != eplb.expert_load_data.data_ptr():
                raise RuntimeError("EPLB expert-load tensor changed after ACL graph capture")
            destination = entry_eplb.decode_token_mask
            if (destination is None) != (source_mask is None):
                raise RuntimeError("EPLB decode-mask availability changed after ACL graph capture")
            entry_eplb.is_graph_warmup = eplb.is_graph_warmup

        if destination is None:
            return
        source = cast("torch.Tensor", source_mask).reshape(-1)
        source_size = source.numel()
        destination.zero_()
        if self.dp_size == 1:
            if source_size > entry.batch_size:
                raise RuntimeError("EPLB decode mask exceeds graph bucket capacity")
            destination[:source_size].copy_(source)
            return

        raw_counts = tuple(metadata.raw_dp_execution_token_counts)
        if len(raw_counts) != self.dp_size:
            raise RuntimeError(f"DP decode step requires {self.dp_size} token counts, got {len(raw_counts)}")
        if any(count < 0 or count > entry.batch_size for count in raw_counts):
            raise RuntimeError(
                f"DP token counts must fit the ACL graph batch bucket: counts={raw_counts}, bucket={entry.batch_size}"
            )
        if source_size != sum(raw_counts):
            raise RuntimeError("EPLB decode mask does not match DP token counts")
        source_begin = 0
        for rank, count in enumerate(raw_counts):
            destination_begin = rank * entry.batch_size
            destination[destination_begin : destination_begin + count].copy_(
                source[source_begin : source_begin + count]
            )
            source_begin += count

    def _prepare_attention(self, entry: AclGraphEntry, metadata: AttentionMetadata, *, replay: bool = False) -> None:
        context = ForwardContext(
            self.attention_backend,
            self.device,
            metadata,
            self.layer_caches,
            execution_state=entry.execution_state,
            eplb=entry.eplb,
            layer_shared_cache=entry.layer_shared_cache,
        )
        with forward_context(context):
            if replay:
                self.attention_backend.prepare_graph_replay(metadata)
            else:
                self.attention_backend.prepare(metadata, graph_mode=True)

    def _update_after_replay(self, entry: AclGraphEntry, stream: torch.npu.Stream) -> None:
        if self._replay_done_event is None:
            self._replay_done_event = torch.npu.Event()
        if self._update_stream is None:
            self._update_stream = torch.npu.Stream(device=self.device, priority=-1)
        if self._update_done_event is None:
            self._update_done_event = torch.npu.Event()
        with torch.npu.stream(self._update_stream):
            self._update_stream.wait_event(self._replay_done_event)
            self._update_graph_tasks(self._update_stream, entry.graph_tasks)
            self._update_done_event.record(self._update_stream)
        self._replay_done_event.record(stream)

    def _record_replay_done(self, stream: torch.npu.Stream) -> None:
        """Mark the latest replay, which the next task update must not overtake."""
        if self._replay_done_event is None:
            self._replay_done_event = torch.npu.Event()
        self._replay_done_event.record(stream)

    @staticmethod
    def _validate_decode_token_layout(
        input_ids: torch.Tensor,
        positions: torch.Tensor | None,
        slot_mapping: torch.Tensor,
        metadata_row_count: int,
    ) -> None:
        if input_ids.dim() != 1 or input_ids.numel() != metadata_row_count:
            raise RuntimeError("ACL graph decode input_ids must contain one token per metadata row")
        if slot_mapping.dim() != 1 or slot_mapping.numel() != metadata_row_count:
            raise RuntimeError("ACL graph decode slot_mapping must contain one slot per token")
        if positions is not None and (positions.dim() != 1 or positions.numel() != metadata_row_count):
            raise RuntimeError("ACL graph decode positions must contain one value per token")

    @cached_property
    def _stream(self) -> torch.npu.Stream:
        return torch.npu.Stream(device=self.device)

    def _capture(
        self,
        entry: AclGraphEntry,
        forward: Callable[[AclGraphEntry], ModelExecutionOutput] | None = None,
    ) -> None:
        stream = self._stream
        context = None
        if forward is None:
            forward = self._forward_static
            logger.info(
                "Python ACL graph capture start: model=%s bucket=%d mtp_topk=%s",
                type(self.model).__name__,
                entry.batch_size,
                entry.static_mtp_topk_indices is not None,
            )
            # Warmup reads the inputs and metadata prepared on the caller's stream.
            stream.wait_stream(torch.npu.current_stream())
            context = ForwardContext(
                self.attention_backend,
                self.device,
                entry.static_metadata,
                self.layer_caches,
                execution_state=entry.execution_state,
                eplb=entry.eplb,
                # Rebuild warmup-derived tensors inside capture.
                layer_shared_cache=entry.layer_shared_cache.copy(),
            )
        with nullcontext() if context is None else forward_context(context), torch.npu.stream(stream):
            for _ in range(_CAPTURE_WARMUP_STEPS):
                forward(entry)

        if context is None:
            stream.synchronize()
        else:
            torch.npu.synchronize()
            capture_context = AclGraphCaptureContext(stream, [])
            context = replace(context, acl_graph=capture_context, layer_shared_cache=entry.layer_shared_cache)
            entry.graph_tasks = capture_context.tasks
        entry.graph = torch.npu.NPUGraph()
        with (
            nullcontext() if context is None else forward_context(context),
            torch.npu.graph(
                entry.graph,
                pool=_get_graph_pool(),
                stream=stream,
                capture_error_mode="global" if context is None else self._capture_error_mode,
            ),
        ):
            output = forward(entry)

        if context is not None:
            if entry.execution_state.serial_buffers is not None:
                # Let the graph pool reuse output storage for later captures.
                if isinstance(output, torch.Tensor):
                    output = borrow_acl_graph_tensor(output)
                else:
                    hidden = borrow_acl_graph_tensor(output[0])
                    auxiliary = None if output[1] is None else borrow_acl_graph_tensor(output[1])
                    if len(output) == 2:
                        output = cast("ModelExecutionOutput", (hidden, auxiliary))
                    else:
                        third = None if output[2] is None else borrow_acl_graph_tensor(output[2])
                        output = hidden, auxiliary, third
            logger.info(
                "Python ACL graph captured: model=%s bucket=%d mtp_topk=%s tasks=%d",
                type(self.model).__name__,
                entry.batch_size,
                entry.static_mtp_topk_indices is not None,
                len(entry.graph_tasks),
            )
        entry.static_output = output

    def _forward_static(self, entry: AclGraphEntry) -> ModelExecutionOutput:
        if entry.static_metadata.prepared_attention_state is not None:
            # Quant-indexer metadata must be computed inside capture against
            # the Slot length tensors, not reused from capture warmup.
            self.attention_backend.prepare(entry.static_metadata, graph_mode=True)
        if entry.static_input_embedding is None:
            if entry.static_mtp_topk_indices is None:
                return self.model(entry.static_input_ids, entry.static_positions)
            return self.model(
                entry.static_input_ids,
                entry.static_positions,
                None,
                entry.static_mtp_topk_indices,
            )
        if entry.static_mtp_topk_indices is None:
            return self.model(
                entry.static_input_ids,
                entry.static_positions,
                entry.static_input_embedding,
            )
        return self.model(
            entry.static_input_ids,
            entry.static_positions,
            entry.static_input_embedding,
            entry.static_mtp_topk_indices,
        )

    @staticmethod
    def _update_graph_tasks(
        stream: torch.npu.Stream,
        graph_tasks: list[AclGraphTask],
    ) -> None:
        for task in graph_tasks:
            torch.npu.graph_task_update_begin(stream, task.handle)
            task.update()
            torch.npu.graph_task_update_end(stream)
            task.event.record(stream)

    @staticmethod
    def _rebind_graph_tasks(
        stream: torch.npu.Stream,
        graph_tasks: list[AclGraphTask],
    ) -> None:
        """Write new parameters into captured tasks; their replay still waits for `_release_graph_tasks`."""
        for task in graph_tasks:
            torch.npu.graph_task_update_begin(stream, task.handle)
            task.update()
            torch.npu.graph_task_update_end(stream)

    @staticmethod
    def _release_graph_tasks(
        stream: torch.npu.Stream,
        graph_tasks: list[AclGraphTask],
    ) -> None:
        for task in graph_tasks:
            task.event.record(stream)
