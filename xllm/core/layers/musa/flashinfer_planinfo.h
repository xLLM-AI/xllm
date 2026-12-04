/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>
#include <string>

#include "layers/common/attention_metadata.h"

namespace xllm::layer::musa::flashinfer {

void update_prefill_plan_info(const AttentionMetadata& attn_meta,
                              torch::ScalarType query_dtype,
                              torch::ScalarType key_dtype,
                              torch::ScalarType output_dtype,
                              int32_t head_dim,
                              int32_t num_qo_heads,
                              int32_t num_kv_heads);

void update_chunked_prefill_plan_info(const AttentionMetadata& attn_meta,
                                      torch::ScalarType query_dtype,
                                      torch::ScalarType key_dtype,
                                      torch::ScalarType output_dtype,
                                      int32_t head_dim,
                                      int32_t num_qo_heads,
                                      int32_t num_kv_heads,
                                      int32_t block_size,
                                      int32_t sliding_window);

// Graph plans use max_kv_blocks_per_seq to cover future block growth.
void update_decode_plan_info(const AttentionMetadata& attn_meta,
                             torch::ScalarType query_dtype,
                             torch::ScalarType key_dtype,
                             torch::ScalarType output_dtype,
                             int32_t head_dim,
                             int32_t num_qo_heads,
                             int32_t num_kv_heads,
                             int32_t block_size,
                             int32_t sliding_window,
                             int32_t max_kv_blocks_per_seq = 0);

}  // namespace xllm::layer::musa::flashinfer
