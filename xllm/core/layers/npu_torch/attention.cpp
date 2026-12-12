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

#include "core/layers/npu_torch/attention.h"

#include <glog/logging.h>

#include <numeric>
#include <optional>
#include <vector>

#include "core/layers/common/attention_metadata.h"
#include "core/platform/npu/acl_graph_task_update_context.h"
#include "core/platform/platform.h"
#include "kernels/npu/npu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/npu_torch/dcp_attention.h"

namespace xllm {
namespace layer {

AttentionImpl::AttentionImpl(int64_t num_heads,
                             int64_t num_kv_heads,
                             bool enable_fia_decode,
                             ProcessGroup* dcp_group)
    : num_heads_(num_heads),
      num_kv_heads_(num_kv_heads),
      enable_fia_decode_(enable_fia_decode),
      dcp_group_(dcp_group) {}

torch::Tensor AttentionImpl::forward(const AttentionMetadata& attn_metadata,
                                     torch::Tensor& query,
                                     torch::Tensor& key,
                                     torch::Tensor& value,
                                     KVCache& kv_cache) {
  if (!attn_metadata.has_query_tokens() || query.size(/*dim=*/0) == 0) {
    return torch::zeros_like(query);
  }

  CHECK(dcp_group_ == nullptr || attn_metadata.sliding_window() == 0)
      << "Dense DCP attention does not support sliding windows";
  torch::Tensor query_heads = query.unflatten(/*dim=*/-1, {num_heads_, -1});
  const int64_t head_size = query_heads.size(/*dim=*/-1);
  if (attn_metadata.prefill_without_cache &&
      attn_metadata.slot_mapping.defined()) {
    auto output = kernel::padded_prefill_attention(
        query_heads,
        key.view({-1, num_kv_heads_, head_size}),
        value.view({-1, num_kv_heads_, head_size}),
        attn_metadata);
    return output.view({-1, num_heads_ * head_size});
  }

  const torch::Tensor k_cache = kv_cache.get_k_cache();
  const torch::Tensor v_cache = kv_cache.get_v_cache();

  const torch::Tensor* physical_block_table = nullptr;
  const torch::Tensor* physical_slot_mapping = nullptr;
  if (kv_cache.is_static_shared()) {
    CHECK(attn_metadata.kv_shard_batch_metadata == nullptr);
    CHECK(attn_metadata.shared_full_block_table.defined());
    CHECK(attn_metadata.shared_full_slot_mapping.defined());
    physical_block_table = &attn_metadata.shared_full_block_table;
    physical_slot_mapping = &attn_metadata.shared_full_slot_mapping;
  }

  const torch::Tensor* paged_block_table = nullptr;
  if (!attn_metadata.prefill_without_cache &&
      (attn_metadata.block_table.defined() ||
       (physical_block_table != nullptr &&
        (attn_metadata.total_kv_len() > query.size(/*dim=*/0) ||
         attn_metadata.has_paged_decode_plan())))) {
    paged_block_table = physical_block_table != nullptr
                            ? physical_block_table
                            : &attn_metadata.block_table;
  }
  const bool paged_dcp = paged_block_table && dcp_group_;
  if (paged_dcp) {
    CHECK(attn_metadata.kv_shard_batch_metadata)
        << "Paged DCP attention requires shared cache-shard metadata";
  }
  if (physical_block_table || paged_dcp) {
    CHECK(v_cache.defined())
        << "Shared or DCP paged attention requires a value cache";
  }
  const bool run_prefill =
      paged_block_table == nullptr ||
      (!attn_metadata.acl_graph_task_update_context &&
       ((attn_metadata.queries_are_ragged() &&
         !attn_metadata.packed_kv_cu_seq_lens().defined()) ||
        (attn_metadata.sliding_window() > 0 &&
         !attn_metadata.has_paged_decode_plan())));

  if (paged_block_table == nullptr && attn_metadata.sliding_window() > 0) {
    CHECK(!Platform::is_ascend950()) << "Ascend950 torch attention fallback "
                                        "does not support sliding windows";
  }

  query = std::move(query_heads);
  if (!attn_metadata.prefill_without_cache) {
    xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
    reshape_paged_cache_params.key = key.view({-1, num_kv_heads_, head_size});
    reshape_paged_cache_params.value =
        value.view({-1, num_kv_heads_, head_size});
    reshape_paged_cache_params.k_cache = k_cache;
    reshape_paged_cache_params.v_cache = v_cache;
    const auto& shard_metadata = attn_metadata.kv_shard_batch_metadata;
    reshape_paged_cache_params.slot_mapping =
        physical_slot_mapping != nullptr ? *physical_slot_mapping
        : shard_metadata != nullptr      ? shard_metadata->local_slot_mapping
                                         : attn_metadata.slot_mapping;
    xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);
  }

  auto output =
      run_prefill
          ? prefill_forward(query,
                            key,
                            value,
                            k_cache,
                            v_cache,
                            attn_metadata,
                            paged_block_table)
          : decoder_forward(
                query, k_cache, v_cache, attn_metadata, paged_block_table);
  return output.view({-1, num_heads_ * head_size});
}

torch::Tensor AttentionImpl::prefill_forward(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const AttentionMetadata& attn_metadata,
    const torch::Tensor* paged_block_table) {
  const int64_t head_size = query.size(/*dim=*/-1);

  if (paged_block_table != nullptr && dcp_group_ != nullptr) {
    const int64_t num_tokens = query.size(/*dim=*/0);
    return dcp_chunked_prefill(
        query,
        key.view({num_tokens, num_kv_heads_, head_size}),
        value.view({num_tokens, num_kv_heads_, head_size}),
        k_cache,
        v_cache,
        attn_metadata,
        *dcp_group_);
  }

  if (paged_block_table != nullptr) {
    return kernel::npu::npu_fused_infer_attention(
        query, k_cache, v_cache, attn_metadata, paged_block_table);
  }
  return kernel::npu::npu_fused_infer_attention(
      query,
      key.view({-1, num_kv_heads_, head_size}),
      value.view({-1, num_kv_heads_, head_size}),
      attn_metadata,
      /*block_table=*/nullptr);
}

torch::Tensor AttentionImpl::decoder_forward(
    const torch::Tensor& query,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const AttentionMetadata& attn_metadata,
    const torch::Tensor* paged_block_table) {
  if (dcp_group_ != nullptr) {
    return dcp_decode(query, k_cache, v_cache, attn_metadata, *dcp_group_);
  }

  if (!enable_fia_decode_ && attn_metadata.sliding_window() == 0 &&
      (attn_metadata.has_paged_decode_plan() ||
       attn_metadata.max_query_len() <= 1)) {
    return kernel::npu::batch_decode(
        query, k_cache, v_cache, attn_metadata, paged_block_table);
  }

  return kernel::npu::npu_fused_infer_attention(
      query, k_cache, v_cache, attn_metadata, paged_block_table);
}

}  // namespace layer
}  // namespace xllm
