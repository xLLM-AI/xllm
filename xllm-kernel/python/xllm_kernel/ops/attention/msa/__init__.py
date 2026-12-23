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

"""MiniMax-M3 paged sparse attention."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

MINIMAX_M3_SPARSE_ATTENTION = Operation(
    OpContract("minimax_m3_sparse_attention", 1, (), False, "minimax_m3_bf16_causal_top16"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.msa.tilelang",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "tilelang"),
            implementations=("npu.tilelang.minimax_m3_sparse_attention",),
        ),
    ),
    include_by_default=False,
)
MINIMAX_M3_QKNORM_ROPE_CACHE = Operation(
    OpContract(
        "minimax_m3_qknorm_rope_cache",
        1,
        ("k_cache", "v_cache", "index_cache"),
        False,
        "minimax_m3_gemma_bf16_neox64",
    ),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.msa.tilelang",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "tilelang"),
            implementations=("npu.tilelang.minimax_m3_qknorm_rope_cache",),
        ),
    ),
    include_by_default=False,
)
OPERATIONS = (MINIMAX_M3_SPARSE_ATTENTION, MINIMAX_M3_QKNORM_ROPE_CACHE)


def has_minimax_m3_sparse_attention() -> bool:
    """Only request the TileLang backend on supported Ascend hardware."""
    return (
        current_platform.is_npu()
        and find_spec("tilelang") is not None
        and current_platform.get_ascend_soc_generation(resolve_ambiguous=True) == "a3"
    )


def prepare_minimax_m3_sparse_attention(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_cache: torch.Tensor,
    num_q_heads: int,
    scale: float,
) -> None:
    """Prepare the selected backend once the worker has bound its physical page pools."""
    if MINIMAX_M3_SPARSE_ATTENTION.get_prepared().spec.solution == "tilelang":
        from xllm_kernel.ops.attention.msa.tilelang import prepare_msa

        prepare_msa(key_cache, value_cache, index_cache, num_q_heads, scale)


def prepare_minimax_m3_qknorm_rope_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_cache: torch.Tensor,
    num_q_heads: int,
    position_dtype: torch.dtype,
    slot_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> None:
    """Compile both token ranges before capturing the packed projection path."""
    if MINIMAX_M3_QKNORM_ROPE_CACHE.get_prepared().spec.solution == "tilelang":
        from xllm_kernel.ops.attention.msa.tilelang import prepare_qknorm_rope_cache

        prepare_qknorm_rope_cache(
            key_cache, value_cache, index_cache, num_q_heads, position_dtype, slot_dtype, weight_dtype
        )
