# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""Rotate V4.1 KV and store valid rows in the sliding-window cache."""

from typing import Any

import tilelang.language as T

from xllm_kernel.ops.positional_encoding._tilelang.deepseek_v41_partial_rope import MAX_TOKENS, ROPE_WIDTH
from xllm_kernel.ops.positional_encoding._tilelang.deepseek_v41_partial_rope import PASS_CONFIGS as ROPE_PASS_CONFIGS

PASS_CONFIGS = {
    **ROPE_PASS_CONFIGS,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}


def build_v41_swa_rope_cache_kernel(head_dim: int, vec_cores: int) -> Any:
    width = ROPE_WIDTH
    copy_row = f"tl::ascend::copy_ub_to_gm<bfloat16_t, {head_dim}, 1>"

    @T.prim_func
    def v41_swa_rope_cache(
        value: T.Tensor((MAX_TOKENS, head_dim), "bfloat16"),
        cos: T.Tensor((MAX_TOKENS, width), "float32"),
        signed_sin: T.Tensor((MAX_TOKENS, width), "float32"),
        swap_offsets: T.Tensor((8, width), "uint32"),
        slots: T.Tensor((MAX_TOKENS,), "int32"),
        cache_handle: T.handle,
        tokens: T.int32,
        cache_rows: T.int64,
    ):
        cache = T.match_buffer(cache_handle, (T.max(cache_rows, T.int64(1)), head_dim), "bfloat16")
        with T.Kernel(vec_cores // 2, is_npu=True) as (cid, vid), T.Scope("V"):
            kv = T.alloc_ub((1, head_dim), "bfloat16")
            tail = T.alloc_ub((1, width), "bfloat16")
            rotated = T.alloc_ub((1, width), "float32")
            swapped = T.alloc_ub((1, width), "float32")
            coefficients = T.alloc_ub((1, width), "float32")
            offsets = T.alloc_ub((1, width), "uint32")
            T.copy(swap_offsets[0:1, :], offsets)
            for iteration in T.serial(T.ceildiv(tokens, vec_cores)):
                row = cid * 2 + vid + iteration * vec_cores
                if row < tokens:
                    T.copy(value[row, :], kv[0, :])
                    T.copy(kv[0, head_dim - width :], tail[0, :])
                    T.tile.cast(rotated, tail, "CAST_NONE", width)
                    T.tile.gather(swapped, rotated, offsets, 0)
                    T.copy(cos[row, :], coefficients[0, :])
                    T.tile.mul(rotated, rotated, coefficients)
                    T.copy(signed_sin[row, :], coefficients[0, :])
                    T.tile.mul(swapped, swapped, coefficients)
                    T.tile.add(rotated, rotated, swapped)
                    T.tile.cast(tail, rotated, "CAST_RINT", width)
                    T.copy(tail[0, :], value[row, head_dim - width :])
                    slot = T.Cast("int64", slots[row])
                    if slot >= 0 and slot < cache_rows:
                        T.copy(tail[0, :], kv[0, head_dim - width :])
                        # Describe a single DMA row and keep the GM address in 64 bits.
                        T.call_extern(
                            "handle",
                            copy_row,
                            kv.access_ptr("r"),
                            cache.access_ptr("w", offset=slot * T.int64(head_dim), extent=head_dim),
                            head_dim,
                            1,
                            head_dim,
                            1,
                            head_dim,
                        )

    return v41_swa_rope_cache
