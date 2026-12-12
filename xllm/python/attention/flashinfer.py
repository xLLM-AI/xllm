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
)

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention

_WORKSPACE_SIZE = 128 * 1024 * 1024


class FlashInferBackend(AttentionBackend):
    _paged_query_backend = "auto"

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scale: float,
        sliding_window: int,
        device: torch.device,
        dtype: torch.dtype,
        causal: bool = True,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = scale
        self.sliding_window = sliding_window
        self.causal = causal
        self.dtype = dtype
        self._decode_use_tensor_cores = dtype in (torch.float16, torch.bfloat16) and num_heads // num_kv_heads >= 4

        self._decode_workspace = torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace,
            "NHD",
            use_tensor_cores=self._decode_use_tensor_cores,
        )
        self._prefill_ragged_wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device),
            "NHD",
        )
        self._prefill_paged_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(_WORKSPACE_SIZE, dtype=torch.uint8, device=device),
            "NHD",
        )

        self._kv_caches: list[LayerCache] = []
        self._metadata: AttentionMetadata | None = None
        self._active_decode_wrapper = self._decode_wrapper
        self._active_paged_wrapper = self._prefill_paged_wrapper
        self._graph_paged_wrappers: dict[int, tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor]] = {}
        self._graph_decode_wrappers: dict[
            int, tuple[flashinfer.BatchDecodeWithPagedKVCacheWrapper, tuple[int, int, int]]
        ] = {}

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        if not kv_caches:
            raise ValueError("FlashInferBackend requires at least one KV cache")
        physical_dim = None
        for layer_id, cache in enumerate(kv_caches):
            for tensor in (cache.key, cache.value):
                if tensor is None or not tensor.numel():
                    continue
                if physical_dim is None:
                    physical_dim = tensor.size(-1)
                    if physical_dim < self.head_dim:
                        raise ValueError("KV cache head width is smaller than the logical head dimension")
                if tuple(tensor.shape[-2:]) != (self.num_kv_heads, physical_dim):
                    raise ValueError(f"layer {layer_id}: KV cache must use physical head_dim={physical_dim}")
        self._kernel_head_dim = physical_dim if physical_dim is not None else self.head_dim
        self._head_dim_padding = self._kernel_head_dim - self.head_dim
        self._kv_caches = kv_caches

    @property
    def num_kv_blocks(self) -> int:
        if not self._kv_caches:
            raise RuntimeError("KV caches are not bound")
        cache = next(
            (cache for cache in self._kv_caches if cache.key is not None and cache.key.numel()),
            None,
        )
        if cache is None:
            raise RuntimeError("no full-attention KV cache is bound")
        return cache.key.size(0)

    @property
    def page_size(self) -> int:
        if not self._kv_caches:
            raise RuntimeError("KV caches are not bound")
        cache = next(
            (cache for cache in self._kv_caches if cache.key is not None and cache.key.numel()),
            None,
        )
        if cache is None:
            raise RuntimeError("no full-attention KV cache is bound")
        k_cache = cache.key
        return k_cache.size(1) if k_cache.dim() >= 2 else 1

    def _paged_query_plan_inputs(
        self, metadata: AttentionMetadata, graph_mode: bool
    ) -> tuple[flashinfer.BatchPrefillWithPagedKVCacheWrapper, torch.Tensor, torch.Tensor, torch.Tensor]:
        query_indptr = metadata.qo_indptr if metadata.qo_indptr is not None else metadata.q_cu_seq_lens
        if query_indptr is None:
            raise RuntimeError("paged attention requires query offsets")
        if not graph_mode:
            return self._prefill_paged_wrapper, query_indptr, metadata.paged_kv_indptr, metadata.paged_kv_last_page_len

        kv_indptr = metadata.paged_kv_indptr_host
        last_page = metadata.paged_kv_last_page_len_host
        if kv_indptr is None or last_page is None:
            raise RuntimeError("decode CUDA graph requires host planner metadata")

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
            query_width = metadata.max_query_len
            host_query_indptr = torch.arange(
                0,
                query_indptr.numel() * query_width,
                query_width,
                dtype=query_indptr.dtype,
                device="cpu",
                pin_memory=True,
            )
            cached = wrapper, host_query_indptr
            self._graph_paged_wrappers[key] = cached
        wrapper, host_query_indptr = cached
        return wrapper, host_query_indptr, kv_indptr, last_page

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        if not self._kv_caches:
            raise RuntimeError("KV caches are not bound")

        self._metadata = metadata
        self._active_paged_wrapper = self._prefill_paged_wrapper
        if metadata.is_prefill:
            self._prefill_ragged_wrapper.plan(
                metadata.q_cu_seq_lens,
                metadata.kv_cu_seq_lens,
                self.num_heads,
                self.num_kv_heads,
                self._kernel_head_dim,
                causal=self.causal,
                sm_scale=self.scale,
                window_left=self.sliding_window - 1,
                q_data_type=self.dtype,
            )
            return
        if metadata.is_chunked_prefill or getattr(metadata, "max_query_len", 1) > 1:
            wrapper, query_indptr, kv_indptr, last_page = self._paged_query_plan_inputs(metadata, graph_mode)
            wrapper.plan(
                query_indptr,
                kv_indptr,
                metadata.paged_kv_indices,
                last_page,
                self.num_heads,
                self.num_kv_heads,
                self._kernel_head_dim,
                self.page_size,
                causal=self.causal,
                sm_scale=self.scale,
                window_left=self.sliding_window - 1,
                q_data_type=self.dtype,
            )
            self._active_paged_wrapper = wrapper
            return

        if not graph_mode:
            self._active_decode_wrapper = self._decode_wrapper
            self._decode_wrapper.plan(
                metadata.paged_kv_indptr,
                metadata.paged_kv_indices,
                metadata.paged_kv_last_page_len,
                self.num_heads,
                self.num_kv_heads,
                self._kernel_head_dim,
                self.page_size,
                sm_scale=self.scale,
                window_left=self.sliding_window - 1,
                q_data_type=self.dtype,
            )
            return

        indptr_host = metadata.paged_kv_indptr_host
        last_page_len_host = metadata.paged_kv_last_page_len_host
        if indptr_host is None or last_page_len_host is None:
            raise RuntimeError("decode CUDA graph requires host planner metadata")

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
            wrapper.plan(
                indptr_host,
                metadata.paged_kv_indices,
                last_page_len_host,
                self.num_heads,
                self.num_kv_heads,
                self._kernel_head_dim,
                self.page_size,
                sm_scale=self.scale,
                window_left=self.sliding_window - 1,
                q_data_type=self.dtype,
            )
            self._graph_decode_wrappers[batch_size] = (wrapper, buffer_ptrs)
            self._active_decode_wrapper = wrapper
            return

        wrapper, captured_buffer_ptrs = cached_plan
        if captured_buffer_ptrs != buffer_ptrs:
            raise RuntimeError("decode CUDA graph metadata address changed")
        fast_decode_plan(
            wrapper,
            indptr_host,
            metadata.paged_kv_indices,
            last_page_len_host,
            self.num_heads,
            self.num_kv_heads,
            self._kernel_head_dim,
            self.page_size,
            sm_scale=self.scale,
            window_left=self.sliding_window - 1,
            q_data_type=self.dtype,
            global_override_indptr_cpu=indptr_host,
        )
        self._active_decode_wrapper = wrapper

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
        k_3d = k.view(-1, layer.num_kv_heads, layer.head_dim)
        v_3d = v.view(-1, layer.num_kv_heads, layer.head_dim)

        if self._head_dim_padding:
            # Zero padding preserves Q.K and V; scale remains based on logical D.
            q_3d = torch.nn.functional.pad(q_3d, (0, self._head_dim_padding))
            k_3d = torch.nn.functional.pad(k_3d, (0, self._head_dim_padding))
            v_3d = torch.nn.functional.pad(v_3d, (0, self._head_dim_padding))
        else:
            # The cache writer requires packed head axes after Dynamo layout selection.
            k_3d = k_3d.contiguous()
            v_3d = v_3d.contiguous()
        kernels.reshape_paged_cache(metadata.slot_mapping, k_3d, v_3d, k_cache, v_cache)

        if metadata.is_prefill:
            output = self._prefill_ragged_wrapper.run(q_3d, k_3d, v_3d)
        elif metadata.is_chunked_prefill or getattr(metadata, "max_query_len", 1) > 1:
            output = self._active_paged_wrapper.run(q_3d, (k_cache, v_cache))
        else:
            output = self._active_decode_wrapper.run(q_3d, (k_cache, v_cache))

        if self._head_dim_padding:
            output = output[..., : self.head_dim].contiguous()
        return output.view(-1, layer.num_heads * layer.head_dim)
