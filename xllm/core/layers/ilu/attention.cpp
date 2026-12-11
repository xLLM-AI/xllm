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

#include "attention.h"

#include "kernels/ilu/ilu_ops_api.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {
AttentionImpl::AttentionImpl(int64_t num_heads, int64_t num_kv_heads)
    : num_heads_(num_heads), num_kv_heads_(num_kv_heads) {}

torch::Tensor AttentionImpl::forward(const AttentionMetadata& attn_metadata,
                                     torch::Tensor& query,
                                     torch::Tensor& key,
                                     torch::Tensor& value,
                                     KVCache& kv_cache) {
  if (!attn_metadata.has_query_tokens()) {
    return torch::zeros_like(query);
  }
  const int64_t head_size =
      query.size(/*dim=*/-1) / (query.dim() == 2 ? num_heads_ : 1);
  query = query.view({query.size(/*dim=*/0), num_heads_, head_size});

  const auto k_cache = kv_cache.get_k_cache();
  const auto v_cache = kv_cache.get_v_cache();
  xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
  reshape_paged_cache_params.key = key.view({-1, num_kv_heads_, head_size});
  reshape_paged_cache_params.value = value.view({-1, num_kv_heads_, head_size});
  reshape_paged_cache_params.k_cache = k_cache;
  reshape_paged_cache_params.v_cache = v_cache;
  reshape_paged_cache_params.slot_mapping = attn_metadata.slot_mapping;
  xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);

  return kernel::ilu::attention_forward(attn_metadata, query, k_cache, v_cache)
      .flatten(/*start_dim=*/1);
}

}  // namespace layer
}  // namespace xllm
