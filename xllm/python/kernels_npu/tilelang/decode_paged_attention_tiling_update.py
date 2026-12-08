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

SYMBOL_NUM_ROWS = T.symbolic("num_rows")
SYMBOL_TILING_WORDS = T.symbolic("tiling_words")


def build_decode_paged_attention_tiling_update_kernel(dtype: str) -> tvm.tir.PrimFunc:
    @T.prim_func
    def decode_paged_attention_tiling_update(
        src_kv_seq_lens: T.Tensor((SYMBOL_NUM_ROWS,), dtype),
        tiling_data: T.Tensor((SYMBOL_TILING_WORDS,), dtype),
        max_kv: T.int32,
        max_kv_offset: T.int32,
        mask_capacity_word_idx: T.int32,
        request_kv_len_word_idx: T.int32,
        request_mask_word_idx: T.int32,
        row_stride: T.int32,
    ) -> None:
        with T.Kernel(1, is_npu=True):
            tiling_data[max_kv_offset] = max_kv
            mask_capacity = tiling_data[mask_capacity_word_idx]
            for request in T.serial(SYMBOL_NUM_ROWS):
                kv_len = src_kv_seq_lens[request]
                tiling_data[request_kv_len_word_idx + request * row_stride] = kv_len
                tiling_data[request_mask_word_idx + request * row_stride] = mask_capacity - kv_len

    return decode_paged_attention_tiling_update
