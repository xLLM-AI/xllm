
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

#include <cmath>

#include "core/layers/common/attention_metadata.h"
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

torch::Tensor attention_forward(const layer::AttentionMetadata& attn_metadata,
                                torch::Tensor& query,
                                const torch::Tensor& k_cache,
                                const torch::Tensor& v_cache) {
  auto output = torch::empty(query.sizes(), query.options());
  const float scale = std::sqrt(1.0f / query.size(/*dim=*/-1));
  const int64_t max_query_len = attn_metadata.max_query_len();
  const auto sliding_window = attn_metadata.sliding_window();
  auto block_table = attn_metadata.block_table;
  auto key = k_cache;
  auto value = v_cache;
  if (attn_metadata.queries_are_ragged() || max_query_len > 1) {
    auto query_offsets = attn_metadata.q_cu_seq_lens;
    auto kv_offsets = attn_metadata.kv_cu_seq_lens;
    std::optional<torch::Tensor> output_lse;
    infer::ixinfer_flash_attn_unpad_with_block_tables(
        query,
        key,
        value,
        output,
        block_table,
        query_offsets,
        kv_offsets,
        max_query_len,
        attn_metadata.max_seq_len(),
        attn_metadata.is_causal,
        /*window_left=*/sliding_window - 1,
        /*window_right=*/attn_metadata.is_causal ? int64_t{0} : int64_t{-1},
        static_cast<double>(scale),
        /*softcap=*/0.0,
        /*sqrt_alibi=*/false,
        /*alibi_slopes=*/std::nullopt,
        /*sinks=*/std::nullopt,
        output_lse);
    return output;
  }

  query = query.contiguous();
  const int64_t page_block_size = k_cache.size(/*dim=*/2);
  auto seq_lens = attn_metadata.kv_seq_lens;
  infer::xllm_paged_attention(
      output,
      query,
      key,
      value,
      k_cache.size(/*dim=*/1),
      scale,
      block_table,
      seq_lens,
      page_block_size,
      /*max_context_len=*/block_table.size(/*dim=*/-1) * page_block_size,
      /*alibi_slopes=*/std::nullopt,
      /*is_causal=*/false,
      /*window_left=*/static_cast<int32_t>(sliding_window - 1),
      /*window_right=*/-1,
      /*softcap=*/0.0,
      /*enable_cuda_graph=*/false,
      /*use_sqrt_alibi=*/false,
      /*sinks=*/std::nullopt);
  return output;
}

}  // namespace xllm::kernel::ilu
