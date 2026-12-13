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

from xllm_kernel.ops.attention.msa import MINIMAX_M3_SPARSE_ATTENTION
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu() and current_platform.get_ascend_soc_generation(resolve_ambiguous=True) == "a3":
    import tilelang  # noqa: F401
    import torch
    import torch_npu  # noqa: F401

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
