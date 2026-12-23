# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A3 MiniMax-M3 attention with logical page selection local to each layer."""

from xllm_kernel.ops.attention.msa import (
    MINIMAX_M3_QKNORM_ROPE_CACHE,
    MINIMAX_M3_SPARSE_ATTENTION,
    has_minimax_m3_sparse_attention,
)
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

if has_minimax_m3_sparse_attention():
    import tilelang  # noqa: F401
    import torch
    import torch_npu  # noqa: F401

    def prepare_qknorm_rope_cache(
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_cache: torch.Tensor,
        num_q_heads: int,
        position_dtype: torch.dtype,
        slot_dtype: torch.dtype,
        weight_dtype: torch.dtype,
    ) -> None:
        from xllm_kernel.ops.attention.msa._tilelang.qknorm_rope_cache import cache_matrix, compile_qknorm_rope_cache

        with torch.npu.device(key_cache.device):
            pitches = tuple(cache_matrix(pool)[1] for pool in (key_cache, value_cache, index_cache))
            for single in (True, False):
                compile_qknorm_rope_cache(
                    num_q_heads, num_q_heads + 2, 2, position_dtype, slot_dtype, weight_dtype, *pitches, single
                )

    @register_kernel(
        name=MINIMAX_M3_QKNORM_ROPE_CACHE.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="A3 BF16 packed QKV and index QK, 64 rotary channels, 128-token KV and index pages.",
        solution="tilelang",
        binding="python",
        contract=MINIMAX_M3_QKNORM_ROPE_CACHE.contract,
    )
    def _minimax_m3_qknorm_rope_cache(
        qkv: torch.Tensor,
        index_qk: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        iq_weight: torch.Tensor,
        ik_weight: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_cache: torch.Tensor,
        slots: torch.Tensor,
        index_slots: torch.Tensor,
        num_actual_tokens: int,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Q and index Q in token, head, channel order for sparse attention.

        Nonnegative destinations must be unique in each pool.
        Use valid positions for every projected token, including graph padding.
        Negative slots suppress cache writes independently for KV and index K.
        """
        from xllm_kernel.ops.attention.msa._tilelang.qknorm_rope_cache import (
            cache_matrix,
            compile_qknorm_rope_cache,
            projection_matrix,
        )

        weights = q_weight, k_weight, iq_weight, ik_weight
        data = qkv, index_qk, cos_sin, k_cache, v_cache, index_cache
        metadata = positions, slots, index_slots
        if qkv.device.type != "npu" or any(t.device != qkv.device for t in (*data, *weights, *metadata)):
            raise ValueError("MiniMax-M3 QK normalization requires all tensors on one NPU")
        if any(t.dtype != torch.bfloat16 for t in data):
            raise TypeError("MiniMax-M3 requires BF16 projections, rotary table and caches")
        if qkv.ndim != 2 or qkv.size(1) not in (768, 1280, 2304):
            raise ValueError("MiniMax-M3 expects four, eight or sixteen local query heads and one KV head")
        tokens, width = qkv.shape
        heads = width // 128 - 2
        if index_qk.shape != (tokens, 256) or positions.shape != (tokens,):
            raise ValueError("Expected one index Q/K pair and one position per token")
        if cos_sin.ndim != 2 or cos_sin.size(1) != 64 or not cos_sin.is_contiguous():
            raise ValueError("Expected a contiguous table of 32 cos and 32 sin values")
        if any(t.ndim != 1 or not t.is_contiguous() for t in (*weights, *metadata)):
            raise ValueError("Slot maps, positions and norm weights must be contiguous vectors")
        if slots.dtype != index_slots.dtype:
            raise TypeError("Both slot maps must have the same dtype")
        if not 0 <= num_actual_tokens <= min(tokens, slots.numel(), index_slots.numel()):
            raise ValueError("Actual token count exceeds the input or slot mapping lengths")
        if any(w.dtype != q_weight.dtype or w.shape != (128,) for w in weights):
            raise ValueError("Expected four matching norm weight vectors of length 128")
        if not tokens:
            return qkv.new_empty((0, heads, 128)), qkv.new_empty((0, 1, 128))

        with torch.npu.device(qkv.device):
            x, stride = projection_matrix(qkv, heads + 2)
            ix, index_stride = projection_matrix(index_qk, 2)
            k, k_pitch = cache_matrix(k_cache)
            v, v_pitch = cache_matrix(v_cache)
            ik, index_pitch = cache_matrix(index_cache)
            kernel = compile_qknorm_rope_cache(
                heads,
                stride,
                index_stride,
                positions.dtype,
                slots.dtype,
                q_weight.dtype,
                k_pitch,
                v_pitch,
                index_pitch,
                tokens <= 48,
            )
            q, iq = kernel(
                x, ix, cos_sin, positions, *weights, k, v, ik, slots, index_slots, num_actual_tokens, float(eps)
            )
            return q, iq.unsqueeze(1)

    def prepare_msa(
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_cache: torch.Tensor,
        num_q_heads: int,
        scale: float,
    ) -> None:
        """Prepare decode and prefill at the transition from direct to ranked pages."""
        from xllm_kernel.ops.attention.msa._tilelang import gbsa, index_score
        from xllm_kernel.ops.attention.msa._tilelang.index_score_layout import page_matrix

        pool = key_cache.size(0)
        if key_cache.shape != value_cache.shape:
            raise ValueError("MiniMax-M3 requires matching key and value pools")
        for cache in (key_cache, value_cache, index_cache):
            if cache.shape[1:] != (128, 1, 128) or not cache.size(0):
                raise ValueError("MiniMax-M3 requires nonempty [P, 128, 1, 128] pages")
            if cache.dtype != torch.bfloat16 or cache.device != key_cache.device:
                raise ValueError("MiniMax-M3 requires BF16 key, value and index pages on one device")
        with torch.npu.device(key_cache.device):
            _, k_pitch = page_matrix(key_cache)
            _, v_pitch = page_matrix(value_cache)
            index, pitch = page_matrix(index_cache)
            available = min(pool, index_cache.size(0))
            pages = min(available, 16)
            shapes = [(1, 1), (128 * pages, pages)]
            if available > 16:
                # The first 16 visible pages bypass scoring and sorting.
                shapes.extend(((1, 17), (128 * 17, 17)))
            for tokens, width in shapes:
                index_score._compile(tokens, 1, width, index.size(0), pitch, "int32")
                gbsa._compile(tokens, 1, width, pool, k_pitch, v_pitch, "int32", scale, num_q_heads)

    @register_kernel(
        name=MINIMAX_M3_SPARSE_ATTENTION.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="A3 BF16 TND, 4/8/16 Q heads per KV head, 128-token pages, causal Top16.",
        solution="tilelang",
        binding="python",
        contract=MINIMAX_M3_SPARSE_ATTENTION.contract,
    )
    def _minimax_m3_sparse_attention(
        query: torch.Tensor,
        index_query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_cache: torch.Tensor,
        block_table: torch.Tensor,
        offsets: torch.Tensor,
        seq_lens: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        from xllm_kernel.ops.attention.msa._tilelang import gbsa, index_score

        if index_query.shape[0] != query.shape[0]:
            raise ValueError("MiniMax-M3 query and index query must cover the same tokens")
        if index_query.device != query.device:
            raise ValueError("MiniMax-M3 query and index query must share a device")
        with torch.npu.device(query.device):
            indices, counts = index_score.paged_index_score(index_query, index_cache, block_table, offsets, seq_lens)
            return gbsa.paged_gbsa(
                query, key_cache, value_cache, block_table, offsets, seq_lens, indices, counts, scale
            )
