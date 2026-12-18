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

"""FlashInfer attention backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import flashinfer
import torch
from flashinfer.decode import fast_decode_plan

from xllm.python import kernels
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    LayerCache,
    execution_q_cu_seq_lens,
    max_query_len,
)
from xllm.python.attention.xqa_decode import XQADecodePlan

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention

_WORKSPACE_SIZE = 128 * 1024 * 1024


class FlashInferBackend(AttentionBackend):
    _max_context_tokens: int | None = None

    def __init__(self, layer: Attention, device: torch.device, dtype: torch.dtype) -> None:
        self.num_heads = layer.num_heads
        self.num_kv_heads = layer.num_kv_heads
        self.head_dim = layer.head_dim
        self._kv_caches: list[LayerCache] = []
        self._metadata: AttentionMetadata | None = None
        self._page_size: int | None = None
        self.scale = layer.scale
        self._window_left = layer.sliding_window - 1 if layer.sliding_window > 0 else -1
        self.causal = layer.causal
        self.dtype = dtype
        self._paged_query_backend = "auto" if self._max_context_tokens is None else "fa3"
        self._decode_workspace = torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
        self.device = self._decode_workspace.device
        self._paged_dtype = dtype if self._max_context_tokens is None else torch.float8_e4m3fn
        self._prefill_paged_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device),
            "NHD",
            backend=self._paged_query_backend,
        )

        self._active_paged_wrapper: (
            flashinfer.BatchDecodeWithPagedKVCacheWrapper | flashinfer.BatchPrefillWithPagedKVCacheWrapper | None
        ) = None
        self._graph_paged_wrappers: dict[int, tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor]] = {}
        if self._max_context_tokens is not None:
            self._xqa_plans: dict[int | None, XQADecodePlan] = {}
            self._active_xqa_plan: XQADecodePlan
            self._decode_workspace.zero_()
            return
        self._decode_use_tensor_cores = (
            self.dtype in (torch.float16, torch.bfloat16) and layer.num_heads // layer.num_kv_heads >= 4
        )

        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace,
            "NHD",
            use_tensor_cores=self._decode_use_tensor_cores,
        )
        self._prefill_ragged_wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=self.device),
            "NHD",
        )
        self._graph_decode_wrappers: dict[
            int, tuple[flashinfer.BatchDecodeWithPagedKVCacheWrapper, tuple[int, int, int]]
        ] = {}

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        expected = (self.num_kv_heads, self.head_dim)
        page_size = None
        for layer_id, cache in enumerate(kv_caches):
            for tensor in (cache.key, cache.value):
                if tensor is not None and tensor.numel() and tensor.shape[-2:] != expected:
                    raise ValueError(
                        f"layer {layer_id}: expected KV cache head shape {expected}, got {tensor.shape[-2:]}"
                    )
            if page_size is None and cache.key is not None and cache.key.numel():
                page_size = cache.key.size(1)
        if page_size is None:
            raise ValueError("no full-attention KV cache is bound")
        self._page_size = page_size
        self._kv_caches = kv_caches

    @property
    def page_size(self) -> int:
        if self._page_size is None:
            raise RuntimeError("KV caches are not bound")
        return self._page_size

    def prepare(self, metadata: AttentionMetadata, *, graph_mode: bool = False) -> None:
        self._metadata = None
        self._plan_attention(metadata, graph_mode)
        self._metadata = metadata

    def _graph_prefill(
        self, metadata: AttentionMetadata
    ) -> tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor]:
        query_indptr = metadata.q_cu_seq_lens
        key = query_indptr.data_ptr()
        cached = self._graph_paged_wrappers.get(key)
        if cached is None:
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._decode_workspace,
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=query_indptr,
                paged_kv_indptr_buf=metadata.paged_kv_indptr,
                paged_kv_indices_buf=metadata.paged_kv_indices,
                paged_kv_last_page_len_buf=metadata.paged_kv_last_page_len,
                backend=self._paged_query_backend,
            )
            host_query_indptr = torch.tensor(
                execution_q_cu_seq_lens(metadata),
                dtype=query_indptr.dtype,
                device="cpu",
                pin_memory=True,
            )
            cached = wrapper, host_query_indptr
            self._graph_paged_wrappers[key] = cached
        return cached

    def _plan_attention(self, metadata: AttentionMetadata, graph_mode: bool) -> None:
        page_size = self.page_size
        if metadata.is_prefill and self._max_context_tokens is None:
            self._prefill_ragged_wrapper.plan(
                metadata.q_cu_seq_lens,
                metadata.q_cu_seq_lens,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                causal=self.causal,
                sm_scale=self.scale,
                window_left=self._window_left,
                q_data_type=self.dtype,
            )
            self._active_paged_wrapper = None
            return
        paged_query = (
            metadata.is_prefill or metadata.is_chunked_prefill or max_query_len(execution_q_cu_seq_lens(metadata)) > 1
        )
        if not paged_query and self._max_context_tokens is not None:
            batch_size = metadata.paged_kv_last_page_len.numel()
            key = batch_size if graph_mode else None
            xqa_plan = self._xqa_plans.get(key)
            if xqa_plan is None or xqa_plan.batch_size != batch_size:
                xqa_plan = XQADecodePlan(batch_size, page_size, self._max_context_tokens, self.device)
                self._xqa_plans[key] = xqa_plan
            xqa_plan.prepare(metadata, graph_mode=graph_mode)
            self._active_xqa_plan = xqa_plan
            self._active_paged_wrapper = None
            return

        if graph_mode:
            kv_indptr = metadata.paged_kv_indptr_host
            last_page = metadata.paged_kv_last_page_len_host
            if kv_indptr is None or last_page is None:
                raise RuntimeError("decode CUDA graph requires host planner metadata")
        else:
            kv_indptr, last_page = metadata.paged_kv_indptr, metadata.paged_kv_last_page_len

        pages = (
            kv_indptr,
            metadata.paged_kv_indices,
            last_page,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            page_size,
        )
        if paged_query:
            if graph_mode:
                paged, query_indptr = self._graph_prefill(metadata)
            else:
                paged, query_indptr = self._prefill_paged_wrapper, metadata.q_cu_seq_lens
            paged.plan(
                query_indptr,
                *pages,
                causal=self.causal,
                sm_scale=self.scale,
                window_left=self._window_left,
                q_data_type=self._paged_dtype,
                kv_data_type=self._paged_dtype,
                o_data_type=self.dtype,
            )
            self._active_paged_wrapper = paged
            return

        buffer_ptrs = None
        if graph_mode:
            batch_size = last_page.numel()
            buffer_ptrs = (
                metadata.paged_kv_indptr.data_ptr(),
                metadata.paged_kv_indices.data_ptr(),
                metadata.paged_kv_last_page_len.data_ptr(),
            )
            cached_plan = self._graph_decode_wrappers.get(batch_size)
            if cached_plan is not None:
                wrapper, captured_buffer_ptrs = cached_plan
                if captured_buffer_ptrs != buffer_ptrs:
                    raise RuntimeError("decode CUDA graph metadata address changed")
                fast_decode_plan(
                    wrapper,
                    *pages,
                    sm_scale=self.scale,
                    window_left=self._window_left,
                    q_data_type=self.dtype,
                    global_override_indptr_cpu=kv_indptr,
                )
                self._active_paged_wrapper = wrapper
                return
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._decode_workspace,
                "NHD",
                use_cuda_graph=True,
                paged_kv_indptr_buffer=metadata.paged_kv_indptr,
                paged_kv_indices_buffer=metadata.paged_kv_indices,
                paged_kv_last_page_len_buffer=metadata.paged_kv_last_page_len,
                use_tensor_cores=self._decode_use_tensor_cores,
            )
        else:
            wrapper = self._decode_wrapper
        wrapper.plan(*pages, sm_scale=self.scale, window_left=self._window_left, q_data_type=self.dtype)
        if buffer_ptrs is not None:
            self._graph_decode_wrappers[last_page.numel()] = wrapper, buffer_ptrs
        self._active_paged_wrapper = wrapper

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
    ) -> torch.Tensor:
        metadata = self._metadata
        if metadata is None:
            raise RuntimeError("FlashInferBackend.prepare() was not called")

        layer_cache = self._kv_caches[layer.layer_id]
        k_cache, v_cache = layer_cache.key, layer_cache.value
        if k_cache is None or v_cache is None:
            raise RuntimeError(f"full-attention KV cache is missing for layer {layer.layer_id}")
        q_3d = q.view(-1, layer.num_heads, layer.head_dim)
        # The cache writer requires packed head axes after Dynamo layout selection.
        k_3d = k.view(-1, layer.num_kv_heads, layer.head_dim).contiguous()
        v_3d = v.view(-1, layer.num_kv_heads, layer.head_dim).contiguous()
        kernels.reshape_paged_cache(metadata.slot_mapping, k_3d, v_3d, k_cache, v_cache)

        if self._active_paged_wrapper is None:
            output: torch.Tensor = self._prefill_ragged_wrapper.run(q_3d, k_3d, v_3d)
        else:
            output = self._active_paged_wrapper.run(q_3d, (k_cache, v_cache))
        return output.flatten(1)
