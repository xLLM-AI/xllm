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

from itertools import pairwise
from typing import TYPE_CHECKING

import flashinfer
import torch
import xllm_kernel
from flashinfer.decode import fast_decode_plan

from xllm.python.attention.backend import AttentionBackend

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata, LayerCache
    from xllm.python.layers.attention import Attention

_WORKSPACE_SIZE = 128 * 1024 * 1024


class FlashInferBackend(AttentionBackend):
    _paged_query_backend = "auto"
    _use_xqa = False

    def __init__(self, layer: Attention, device: torch.device, dtype: torch.dtype) -> None:
        self.num_heads, self.num_kv_heads, self.head_dim = layer.num_heads, layer.num_kv_heads, layer.head_dim
        self._page_size: int | None = None
        self._physical_dim = self.head_dim
        self._padding_stream: torch.cuda.Stream | None = None
        self._padded_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.scale = layer.scale
        self._window_left = max(0, layer.sliding_window) - 1
        self.causal = layer.causal
        self.dtype = dtype
        self._decode_workspace = torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
        self._paged_dtype = torch.float8_e4m3fn if self._use_xqa else dtype
        self._prefill_paged_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device), "NHD", backend=self._paged_query_backend
        )

        self._kv_caches: list[LayerCache] = []
        self._metadata: AttentionMetadata | None = None
        self._graph_paged_wrappers: dict[int, tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor]] = {}
        if self._use_xqa:
            return
        group_size = self.num_heads // self.num_kv_heads
        self._decode_use_tensor_cores = dtype in (torch.float16, torch.bfloat16) and group_size >= 4

        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace,
            "NHD",
            use_tensor_cores=self._decode_use_tensor_cores,
        )
        self._prefill_ragged_wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device),
            "NHD",
        )
        self._graph_decode_wrappers: dict[
            int, tuple[flashinfer.BatchDecodeWithPagedKVCacheWrapper, tuple[int, int, int]]
        ] = {}

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        geometry = None
        for layer_id, cache in enumerate(kv_caches):
            for tensor in (cache.key, cache.value):
                if tensor is None or not tensor.numel():
                    continue
                if geometry is None:
                    if tensor.size(-1) < self.head_dim:
                        raise ValueError("KV cache head width is smaller than the logical head dimension")
                    geometry = (tensor.size(0), tensor.size(1), self.num_kv_heads, tensor.size(-1))
                if tensor.shape != geometry:
                    raise ValueError(
                        f"layer {layer_id}: expected KV cache shape {geometry} with physical head_dim={geometry[-1]}"
                    )
                if not tensor.is_contiguous():
                    raise ValueError(f"layer {layer_id}: KV cache must be contiguous in NHD layout")
        if geometry is None or not any(c.key is not None and c.key.numel() for c in kv_caches):
            raise ValueError("no full-attention KV cache is bound")
        _, self._page_size, _, self._physical_dim = geometry
        self._padded_qkv = None
        self._kv_caches = kv_caches

    @property
    def page_size(self) -> int:
        if self._page_size is None:
            raise RuntimeError("KV caches are not bound")
        return self._page_size

    def _paged_query_plan_inputs(
        self, metadata: AttentionMetadata, graph_mode: bool
    ) -> tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor]:
        query_indptr = metadata.q_cu_seq_lens
        if not graph_mode:
            return self._prefill_paged_wrapper, query_indptr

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
                metadata.q_cu_seq_lens_host_values,
                dtype=query_indptr.dtype,
                device="cpu",
                pin_memory=True,
            )
            cached = wrapper, host_query_indptr
            self._graph_paged_wrappers[key] = cached
        return cached

    def _page_inputs(
        self, metadata: AttentionMetadata, graph_mode: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]:
        if graph_mode:
            kv_indptr, last_page = metadata.paged_kv_indptr_host, metadata.paged_kv_last_page_len_host
            if kv_indptr is None or last_page is None:
                raise RuntimeError("decode CUDA graph requires host planner metadata")
        else:
            kv_indptr, last_page = metadata.paged_kv_indptr, metadata.paged_kv_last_page_len

        return (
            kv_indptr,
            metadata.paged_kv_indices,
            last_page,
            self.num_heads,
            self.num_kv_heads,
            self._physical_dim,
            self.page_size,
        )

    def prepare(self, metadata: AttentionMetadata, *, graph_mode: bool = False) -> None:
        if not self._kv_caches:
            raise RuntimeError("KV caches are not bound")
        self._metadata = None
        head_dim = self._physical_dim
        self._graph_mode = graph_mode
        if self._padded_qkv is not None and (
            graph_mode or self._padded_qkv[0].size(0) > 2 * metadata.slot_mapping.numel()
        ):
            self._padded_qkv = None
        if head_dim > self.head_dim and not graph_mode:
            slots = metadata.slot_mapping
            tokens = slots.numel()
            stream = torch.cuda.current_stream(slots.device)
            if self._padded_qkv is None or self._padding_stream != stream or self._padded_qkv[0].size(0) < tokens:
                self._padded_qkv = None
                q = slots.new_zeros((tokens, self.num_heads, head_dim), dtype=self.dtype)
                k = slots.new_zeros((tokens, self.num_kv_heads, head_dim), dtype=self.dtype)
                self._padded_qkv = q, k, torch.zeros_like(k)
                self._padding_stream = stream
        if not graph_mode and not self._use_xqa and metadata.block_table is None:
            self._prefill_ragged_wrapper.plan(
                metadata.q_cu_seq_lens,
                metadata.q_cu_seq_lens,
                self.num_heads,
                self.num_kv_heads,
                self._physical_dim,
                causal=self.causal,
                sm_scale=self.scale,
                window_left=self._window_left,
                q_data_type=self.dtype,
            )
            self._active_paged_wrapper = None
        elif (
            len(offsets) > 1 and offsets.step > 1
            if isinstance(offsets := metadata.q_cu_seq_lens_host_values, range)
            else any(b - a > 1 for a, b in pairwise(offsets))
        ):
            pages = self._page_inputs(metadata, graph_mode)
            paged, query_indptr = self._paged_query_plan_inputs(metadata, graph_mode)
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
        else:
            self._active_paged_wrapper = self._prepare_decode(metadata, graph_mode)
        self._metadata = metadata

    def _prepare_decode(
        self, metadata: AttentionMetadata, graph_mode: bool
    ) -> flashinfer.BatchDecodeWithPagedKVCacheWrapper | None:
        pages = self._page_inputs(metadata, graph_mode)
        if not graph_mode:
            wrapper = self._decode_wrapper
            wrapper.plan(*pages, sm_scale=self.scale, window_left=self._window_left, q_data_type=self.dtype)
            return wrapper

        batch_size = metadata.paged_kv_last_page_len.numel()
        buffer_ptrs = (
            metadata.paged_kv_indptr.data_ptr(),
            metadata.paged_kv_indices.data_ptr(),
            metadata.paged_kv_last_page_len.data_ptr(),
        )
        cached_plan = self._graph_decode_wrappers.get(batch_size)
        if cached_plan is None:
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._decode_workspace,
                "NHD",
                use_cuda_graph=True,
                paged_kv_indptr_buffer=metadata.paged_kv_indptr,
                paged_kv_indices_buffer=metadata.paged_kv_indices,
                paged_kv_last_page_len_buffer=metadata.paged_kv_last_page_len,
                use_tensor_cores=self._decode_use_tensor_cores,
            )
            wrapper.plan(*pages, sm_scale=self.scale, window_left=self._window_left, q_data_type=self.dtype)
            self._graph_decode_wrappers[batch_size] = (wrapper, buffer_ptrs)
            return wrapper

        wrapper, captured_buffer_ptrs = cached_plan
        if captured_buffer_ptrs != buffer_ptrs:
            raise RuntimeError("decode CUDA graph metadata address changed")
        fast_decode_plan(
            wrapper,
            *pages,
            sm_scale=self.scale,
            window_left=self._window_left,
            q_data_type=self.dtype,
            global_override_indptr_cpu=metadata.paged_kv_indptr_host,
        )
        return wrapper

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
        head_dim = layer.head_dim
        q_3d = q.view(-1, layer.num_heads, head_dim)
        k_3d = k.view(-1, layer.num_kv_heads, head_dim)
        v_3d = v.view(-1, layer.num_kv_heads, head_dim)

        padding = self._physical_dim - head_dim
        if not self._graph_mode and self._padded_qkv is not None:
            q_buf = self._padded_qkv[0][: q_3d.size(0)]
            k_buf = self._padded_qkv[1][: k_3d.size(0)]
            v_buf = self._padded_qkv[2][: v_3d.size(0)]
            q_buf[..., :head_dim].copy_(q_3d)
            k_buf[..., :head_dim].copy_(k_3d)
            v_buf[..., :head_dim].copy_(v_3d)
            q_3d, k_3d, v_3d = q_buf, k_buf, v_buf
        elif padding:
            q_3d = torch.nn.functional.pad(q_3d, (0, padding))
            k_3d = torch.nn.functional.pad(k_3d, (0, padding))
            v_3d = torch.nn.functional.pad(v_3d, (0, padding))
        else:
            # The cache writer requires packed head axes after Dynamo layout selection.
            k_3d = k_3d.contiguous()
            v_3d = v_3d.contiguous()
        xllm_kernel.reshape_paged_cache(metadata.slot_mapping, k_3d, v_3d, k_cache, v_cache)

        if self._active_paged_wrapper is None:
            output: torch.Tensor = self._prefill_ragged_wrapper.run(q_3d, k_3d, v_3d)
        else:
            output = self._active_paged_wrapper.run(q_3d, (k_cache, v_cache))
        if padding:
            output = output[..., :head_dim]
        return output.flatten(1)
