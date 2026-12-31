#!/usr/bin/env python3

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

import tilelang.language as T
from tilelang import tvm

from xllm_kernel._tilelang_config import SUPPORTED_PACKED_DECODE_WIDTHS

SYMBOL_BUFFER_CAPACITY = T.symbolic("buffer_capacity")


def build_pack_uniform_decode_tokens_kernel(query_width: int) -> tvm.tir.PrimFunc:
    if query_width not in SUPPORTED_PACKED_DECODE_WIDTHS:
        raise ValueError(f"unsupported decode token packing width: {query_width}")

    @T.prim_func
    def pack_uniform_decode_tokens(
        base_tokens: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int32"),
        step_token_0: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int64"),
        step_token_1: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int64"),
        step_token_2: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int64"),
        step_token_3: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int64"),
        step_token_4: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int64"),
        persistent_tokens: T.Tensor((SYMBOL_BUFFER_CAPACITY,), "int32"),
        batch_size: T.int32,
    ) -> None:
        with T.Kernel(1, is_npu=True) as (_, vid):
            if batch_size == 1:
                if vid == 0:
                    with T.Scope("V"):
                        # Use one 256-bit store for the latency-critical batch-1
                        # path. The wrapper contract requires eight writable
                        # int32 elements; clear the unused tail so replay never
                        # observes stale token values.
                        packed_ub = T.alloc_ub((8,), "int32")
                        packed_ub[0] = base_tokens[0]
                        packed_ub[1] = T.Cast("int32", step_token_0[0])
                        packed_ub[2] = T.Cast("int32", step_token_1[0])
                        packed_ub[3] = T.Cast("int32", step_token_2[0])
                        if query_width >= 5:
                            packed_ub[4] = T.Cast("int32", step_token_3[0])
                        else:
                            packed_ub[4] = 0
                        if query_width >= 6:
                            packed_ub[5] = T.Cast("int32", step_token_4[0])
                        else:
                            packed_ub[5] = 0
                        packed_ub[6] = 0
                        packed_ub[7] = 0
                        T.copy(packed_ub, persistent_tokens[0])
            else:
                for batch_idx in T.serial(batch_size):
                    output_offset = batch_idx * query_width
                    persistent_tokens[output_offset] = base_tokens[output_offset]
                    persistent_tokens[output_offset + 1] = T.Cast("int32", step_token_0[batch_idx])
                    persistent_tokens[output_offset + 2] = T.Cast("int32", step_token_1[batch_idx])
                    persistent_tokens[output_offset + 3] = T.Cast("int32", step_token_2[batch_idx])
                    if query_width >= 5:
                        persistent_tokens[output_offset + 4] = T.Cast("int32", step_token_3[batch_idx])
                    if query_width >= 6:
                        persistent_tokens[output_offset + 5] = T.Cast("int32", step_token_4[batch_idx])

    return pack_uniform_decode_tokens
