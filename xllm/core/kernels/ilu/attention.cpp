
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

#include "ilu_ops_api.h"
#include "ixinfer.h"
#include "utils.h"

using namespace ixformer;

namespace xllm::kernel::ilu {

void reshape_paged_cache(torch::Tensor& key,
                         std::optional<torch::Tensor>& value,
                         torch::Tensor& key_cache,
                         std::optional<torch::Tensor>& value_cache,
                         torch::Tensor& slot_mapping) {
  auto value_ = value.value_or(torch::Tensor());
  auto value_cache_ = value_cache.value_or(torch::Tensor());

  int64_t key_token_stride = key.stride(0);
  int64_t value_token_stride = 0;
  if (value_.defined()) {
    value_token_stride = value_.stride(0);
  }
  slot_mapping = slot_mapping.to(at::kLong);
  infer::xllm_reshape_and_cache(key,
                                value_,
                                key_cache,
                                value_cache_,
                                slot_mapping,
                                key_token_stride,
                                value_token_stride);
}

void batch_prefill(torch::Tensor& query,
                   const torch::Tensor& key,
                   const std::optional<torch::Tensor>& value,
                   torch::Tensor& output,
                   const std::optional<torch::Tensor>& q_cu_seq_lens,
                   const std::optional<torch::Tensor>& kv_cu_seq_lens,
                   const torch::Tensor& block_tables,
                   int64_t max_query_len,
                   int64_t max_seq_len,
                   float scale,
                   bool is_causal,
                   int64_t sliding_window) {
  auto q_cu_seq_lens_ = q_cu_seq_lens.value_or(torch::Tensor());
  auto kv_cu_seq_lens_ = kv_cu_seq_lens.value_or(torch::Tensor());
  auto block_tables_ = block_tables;
  auto key_ = key;
  auto value_ = value.value();
  std::optional<torch::Tensor> output_lse;
  infer::ixinfer_flash_attn_unpad_with_block_tables(
      query,
      key_,
      value_,
      output,
      block_tables_,
      q_cu_seq_lens_,
      kv_cu_seq_lens_,
      max_query_len,
      max_seq_len,
      is_causal,
      /*window_left=*/sliding_window - 1,
      /*window_right=*/is_causal ? 0 : -1,
      static_cast<double>(scale),
      /*softcap=*/0.0,
      /*sqrt_alibi=*/false,
      /*alibi_slopes=*/std::nullopt,
      /*sinks=*/std::nullopt,
      output_lse);
}

void batch_decode(torch::Tensor& query,
                  const torch::Tensor& k_cache,
                  torch::Tensor& output,
                  const torch::Tensor& block_table,
                  const torch::Tensor& seq_lens,
                  const std::optional<torch::Tensor>& v_cache,
                  float scale,
                  bool is_causal,
                  int64_t sliding_window) {
  auto v_cache_ = v_cache.value_or(torch::Tensor());
  const int64_t page_block_size = k_cache.size(/*dim=*/2);
  auto block_table_ = block_table;
  auto k_cache_ = k_cache;
  auto seq_lens_ = seq_lens;
  infer::xllm_paged_attention(
      output,
      query,
      k_cache_,
      v_cache_,
      k_cache.size(/*dim=*/1),
      scale,
      block_table_,
      seq_lens_,
      page_block_size,
      /*max_context_len=*/block_table.size(/*dim=*/-1) * page_block_size,
      /*alibi_slopes=*/std::nullopt,
      is_causal,
      /*window_left=*/static_cast<int32_t>(sliding_window - 1),
      /*window_right=*/is_causal ? 0 : -1,
      /*softcap=*/0.0,
      /*enable_cuda_graph=*/false,
      /*use_sqrt_alibi=*/false,
      /*sinks=*/std::nullopt);
}

}  // namespace xllm::kernel::ilu
