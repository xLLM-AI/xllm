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

#include "layers/dcu/flash_attention.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <utility>

#include "core/kv_cache/storage/kv_cache.h"
#include "kernels/dcu/attention_runner.h"
#include "kernels/dcu/dcu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/attention_metadata.h"

namespace xllm {
namespace layer {

FlashAttentionImpl::FlashAttentionImpl(int64_t num_heads,
                                       int64_t head_size,
                                       float scale,
                                       int64_t num_kv_heads,
                                       int64_t sliding_window)
    : BaseAttentionImpl(num_heads,
                        head_size,
                        scale,
                        num_kv_heads,
                        sliding_window) {}

void FlashAttentionImpl::paged_forward(const AttentionMetadata& attn_metadata,
                                       torch::Tensor& query,
                                       torch::Tensor& output,
                                       const torch::Tensor& k_cache,
                                       const torch::Tensor& v_cache) {
  const bool is_prefill = attn_metadata.is_prefill;

  auto kv_seq_lens = (is_prefill && !attn_metadata.kv_seq_lens.defined()
                          ? torch::diff(attn_metadata.kv_cu_seq_lens)
                          : attn_metadata.kv_seq_lens)
                         .to(/*dtype=*/torch::kInt32)
                         .contiguous();
  torch::Tensor block_table;
  if (is_prefill && !attn_metadata.block_table.defined()) {
    block_table = kernel::dcu::build_block_table_from_paged_kv_cuda(
        attn_metadata.paged_kv_indptr, attn_metadata.paged_kv_indices);
  } else {
    const auto& table = attn_metadata.block_table;
    const int64_t page_size = k_cache.size(/*dim=*/1);
    const auto index_options = torch::TensorOptions()
                                   .dtype(/*dtype=*/torch::kInt64)
                                   .device(table.device());
    const auto page_counts =
        (kv_seq_lens.to(index_options) + page_size - 1) / page_size;
    const auto page_columns =
        torch::arange(table.size(/*dim=*/1), index_options)
            .view(/*size=*/{1, -1});
    // Page ID zero is valid, so mask padding by column.
    block_table = table.clone();
    block_table.masked_fill_(page_columns >= page_counts.view(/*size=*/{-1, 1}),
                             /*value=*/-1);
  }

  const bool is_decode = !is_prefill && !attn_metadata.is_chunked_prefill;
  const auto cu_seqlens_q =
      is_decode ? torch::arange(attn_metadata.q_seq_lens.size(/*dim=*/0) + 1,
                                torch::TensorOptions()
                                    .dtype(/*dtype=*/torch::kInt32)
                                    .device(query.device()))
                : attn_metadata.q_cu_seq_lens.to(/*dtype=*/torch::kInt32)
                      .contiguous();
  output.copy_(kernel::dcu::flash_attention_paged_forward(
      query,
      k_cache,
      v_cache,
      cu_seqlens_q,
      kv_seq_lens,
      block_table,
      /*max_seqlen_q=*/
      is_decode ? 1 : static_cast<int32_t>(attn_metadata.max_query_len),
      /*max_seqlen_k=*/static_cast<int32_t>(attn_metadata.max_seq_len),
      scale_,
      sliding_window_,
      !is_decode && attn_metadata.is_causal,
      is_prefill));
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
FlashAttentionImpl::forward(const AttentionMetadata& attn_metadata,
                            torch::Tensor& query,
                            torch::Tensor& key,
                            torch::Tensor& value,
                            torch::Tensor& output,
                            KVCache& kv_cache) {
  std::optional<torch::Tensor> output_lse = std::nullopt;

  if (attn_metadata.max_seq_len == 0) {
    output = output.view({-1, num_heads_ * head_size_});
    return std::make_tuple(output, output_lse);
  }

  const bool use_dense = attn_metadata.use_dense_flash_attention;
  CHECK(!use_dense || attn_metadata.is_prefill)
      << "dense flash-attn C API is only supported for prefill";

  // Reshape inputs
  query = query.view({-1, num_heads_, head_size_});
  key = key.view({-1, num_kv_heads_, head_size_});
  value = value.view({-1, num_kv_heads_, head_size_});
  output = output.view({-1, num_heads_, head_size_});

  if (use_dense) {
    output.copy_(kernel::dcu::flash_attention_varlen_forward(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        attn_metadata.q_cu_seq_lens.to(query.device(), /*dtype=*/torch::kInt32)
            .contiguous(),
        attn_metadata.kv_cu_seq_lens.to(query.device(), /*dtype=*/torch::kInt32)
            .contiguous(),
        attn_metadata.max_query_len,
        attn_metadata.max_seq_len,
        scale_,
        attn_metadata.is_causal));
    output = output.view({-1, num_heads_ * head_size_});
    return {output, output_lse};
  }

  torch::Tensor k_cache = kv_cache.get_k_cache();
  torch::Tensor v_cache = kv_cache.get_v_cache();

  CHECK(k_cache.defined() && k_cache.dim() >= 2 && v_cache.defined() &&
        v_cache.dim() >= 2)
      << "Paged DCU attention requires key and value caches.";

  xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
  reshape_paged_cache_params.key = key;
  reshape_paged_cache_params.value = value;
  reshape_paged_cache_params.k_cache = k_cache;
  reshape_paged_cache_params.v_cache = v_cache;
  reshape_paged_cache_params.slot_mapping = attn_metadata.slot_mapping;
  xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);

  if (attn_metadata.is_prefill) {
    return kernel::dcu::prefill_with_optional_piecewise_capture(
        [this, attn_metadata, query, output, k_cache, v_cache](
            const kernel::dcu::AttentionReplayParams& params) mutable {
          paged_forward(
              params.attn_metadata ? *params.attn_metadata : attn_metadata,
              query,
              output,
              k_cache,
              v_cache);
          return std::make_tuple(output.view({-1, num_heads_ * head_size_}),
                                 std::nullopt);
        },
        output.view({-1, num_heads_ * head_size_}));
  }
  paged_forward(attn_metadata, query, output, k_cache, v_cache);

  output = output.view({-1, num_heads_ * head_size_});
  return {output, output_lse};
}

}  // namespace layer
}  // namespace xllm
