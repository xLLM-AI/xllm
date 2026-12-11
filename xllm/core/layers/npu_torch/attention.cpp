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

#include "core/platform/npu/acl_graph_task_update_context.h"
#include "kernels/npu/npu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/attention_metadata.h"
#include "layers/npu_torch/dcp_attention.h"
#include "layers/npu_torch/fused_infer_attention_graph.h"

namespace xllm {
namespace layer {

AttentionImpl::AttentionImpl(int64_t num_heads,
                             int64_t head_size,
                             float scale,
                             int64_t num_kv_heads,
                             bool enable_fia_decode,
                             ProcessGroup* dcp_group)
    : num_heads_(num_heads),
      head_size_(head_size),
      scale_(scale),
      num_kv_heads_(num_kv_heads),
      enable_fia_decode_(enable_fia_decode),
      dcp_group_(dcp_group) {}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> AttentionImpl::forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    torch::Tensor& key,
    torch::Tensor& value,
    KVCache& kv_cache) {
  torch::Tensor output = torch::empty_like(query);
  if (attn_metadata.q_cu_seq_lens_host_.size() == 1) {
    return {output, std::nullopt};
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
    CHECK(v_cache.defined());
  }

  if (!attn_metadata.prefill_without_cache) {
    xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
    reshape_paged_cache_params.key = key.view({-1, num_kv_heads_, head_size_});
    reshape_paged_cache_params.value =
        value.view({-1, num_kv_heads_, head_size_});
    reshape_paged_cache_params.k_cache = k_cache;
    reshape_paged_cache_params.v_cache = v_cache;
    const auto& shard_metadata = attn_metadata.kv_shard_batch_metadata;
    reshape_paged_cache_params.slot_mapping =
        physical_slot_mapping != nullptr ? *physical_slot_mapping
        : shard_metadata != nullptr      ? shard_metadata->local_slot_mapping
                                         : attn_metadata.slot_mapping;
    xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);
  }

  const bool use_prefill_kernel =
      attn_metadata.is_prefill() ||
      (attn_metadata.is_chunked_prefill() &&
       (util::max_query_len(attn_metadata.q_cu_seq_lens_host_) != 1 ||
        dcp_group_ != nullptr || attn_metadata.sliding_window > 0));
  if (use_prefill_kernel) {
    prefill_forward(query,
                    key,
                    value,
                    output,
                    k_cache,
                    v_cache,
                    attn_metadata,
                    physical_block_table);
  } else {
    decoder_forward(
        query, output, k_cache, v_cache, attn_metadata, physical_block_table);
  }

  output = output.view({-1, num_heads_ * head_size_});
  return {output, std::nullopt};
}

void AttentionImpl::prefill_forward(torch::Tensor& query,
                                    torch::Tensor& key,
                                    torch::Tensor& value,
                                    torch::Tensor& output,
                                    const torch::Tensor& k_cache,
                                    const torch::Tensor& v_cache,
                                    const AttentionMetadata& attn_metadata,
                                    const torch::Tensor* physical_block_table) {
  query = query.view({-1, num_heads_, head_size_});
  output = output.view({-1, num_heads_, head_size_});

  if (attn_metadata.is_chunked_prefill() && dcp_group_ != nullptr) {
    CHECK(v_cache.defined()) << "DCP chunked prefill requires a value cache";
    const int64_t num_tokens = query.size(/*dim=*/0);
    dcp_chunked_prefill(query,
                        key.view({num_tokens, num_kv_heads_, head_size_}),
                        value.view({num_tokens, num_kv_heads_, head_size_}),
                        output,
                        k_cache,
                        v_cache,
                        attn_metadata,
                        scale_,
                        *dcp_group_);
    return;
  }

  if (attn_metadata.is_prefill()) {
    key = key.view({-1, num_kv_heads_, head_size_});
    value = value.view({-1, num_kv_heads_, head_size_});

    auto fia_result = xllm::kernel::npu::npu_fused_infer_attention(
        query,
        key,
        value,
        attn_metadata.fia_attn_mask.defined()
            ? std::make_optional(attn_metadata.fia_attn_mask)
            : std::nullopt,
        std::nullopt,
        attn_metadata.q_cu_seq_lens_host_,
        attn_metadata.kv_cu_seq_lens_host_vec,
        scale_,
        /*is_decode=*/false,
        /*softmax_lse_flag=*/false,
        /*is_causal=*/attn_metadata.is_causal,
        attn_metadata.sliding_window);
    output.copy_(std::get<0>(fia_result).view_as(output));
  } else {
    torch::Tensor k = k_cache.view({k_cache.size(0), k_cache.size(1), -1});
    torch::Tensor v =
        v_cache.view({v_cache.size(/*dim=*/0), v_cache.size(/*dim=*/1), -1});
    auto fia_result = xllm::kernel::npu::npu_fused_infer_attention(
        query,
        k,
        v,
        attn_metadata.fia_attn_mask.defined()
            ? std::make_optional(attn_metadata.fia_attn_mask)
            : std::nullopt,
        physical_block_table != nullptr
            ? std::make_optional(*physical_block_table)
        : attn_metadata.block_table.defined()
            ? std::make_optional(attn_metadata.block_table)
            : std::nullopt,
        attn_metadata.q_cu_seq_lens_host_,
        attn_metadata.kv_seq_lens_host_vec,
        scale_,
        /*is_decode=*/false,
        /*softmax_lse_flag=*/false,
        /*is_causal=*/attn_metadata.is_causal,
        attn_metadata.sliding_window);
    output.copy_(std::get<0>(fia_result).view_as(output));
  }
}

void AttentionImpl::decoder_forward(torch::Tensor& query,
                                    torch::Tensor& output,
                                    const torch::Tensor& k_cache,
                                    const torch::Tensor& v_cache,
                                    const AttentionMetadata& attn_metadata,
                                    const torch::Tensor* physical_block_table) {
  const int64_t max_query_len =
      util::max_query_len(attn_metadata.q_cu_seq_lens_host_);
  if (dcp_group_ != nullptr) {
    CHECK(v_cache.defined()) << "DCP decode requires a value cache";
    query = query.view({-1, num_heads_, head_size_});
    output = output.view({-1, num_heads_, head_size_});
    dcp_decode(
        query, output, k_cache, v_cache, attn_metadata, scale_, *dcp_group_);
    return;
  }

  query = query.view({-1, num_heads_, head_size_});
  output = output.view({-1, num_heads_, head_size_});
  const torch::Tensor& block_table = physical_block_table != nullptr
                                         ? *physical_block_table
                                         : attn_metadata.block_table;
  const torch::Tensor& tiling_data = attn_metadata.paged_attention_tiling_data;
  const torch::Tensor& mask = attn_metadata.paged_attention_mask;
  const bool has_tiling = tiling_data.defined();
  const auto& kv_seq_lens_vec = attn_metadata.kv_seq_lens_host_vec;

  if (!enable_fia_decode_ && (has_tiling || max_query_len <= 1)) {
    const torch::Tensor& kv_seq_lens = attn_metadata.kv_seq_lens_host.defined()
                                           ? attn_metadata.kv_seq_lens_host
                                           : attn_metadata.kv_seq_lens;
    if (has_tiling) {
      xllm::kernel::npu::batch_decode_acl_graph(query,
                                                k_cache,
                                                v_cache,
                                                scale_,
                                                block_table,
                                                kv_seq_lens,
                                                tiling_data,
                                                mask,
                                                output);
    } else {
      xllm::kernel::npu::batch_decode(
          query, k_cache, v_cache, scale_, block_table, kv_seq_lens, output);
    }
    return;
  }

  torch::Tensor key_view =
      k_cache.view({k_cache.size(/*dim=*/0), k_cache.size(/*dim=*/1), -1});
  torch::Tensor value_view =
      v_cache.view({v_cache.size(/*dim=*/0), v_cache.size(/*dim=*/1), -1});
  if (attn_metadata.acl_graph_task_update_context) {
    const int64_t requests = block_table.size(/*dim=*/0);
    const int64_t query_width = query.size(/*dim=*/0) / requests;
    std::vector<int64_t> query_ends(requests);
    for (int64_t request = 0; request < requests; ++request) {
      query_ends[request] = (request + 1) * query_width;
    }
    detail::run_fused_infer_attention_graph(
        attn_metadata.acl_graph_task_update_context,
        query,
        key_view,
        value_view,
        block_table,
        query_ends,
        kv_seq_lens_vec,
        scale_,
        /*dcp_group=*/nullptr,
        output,
        query_width > 1 && attn_metadata.is_causal ? attn_metadata.fia_attn_mask
                                                   : torch::Tensor(),
        query_width > 1 ? attn_metadata.sliding_window : 0);
    return;
  }
  if (max_query_len > 1) {
    const auto fia_result = xllm::kernel::npu::npu_fused_infer_attention(
        query,
        key_view,
        value_view,
        attn_metadata.is_causal && attn_metadata.fia_attn_mask.defined()
            ? std::make_optional(attn_metadata.fia_attn_mask)
            : std::nullopt,
        block_table,
        attn_metadata.q_cu_seq_lens_host_,
        kv_seq_lens_vec,
        scale_,
        /*is_decode=*/false,
        /*softmax_lse_flag=*/false,
        attn_metadata.is_causal,
        attn_metadata.sliding_window);
    output.copy_(std::get<0>(fia_result));
    return;
  }

  const int64_t num_query_tokens = query.size(/*dim=*/0);
  CHECK_EQ(static_cast<int64_t>(kv_seq_lens_vec.size()), num_query_tokens)
      << "FIA decode KV lengths must match query tokens";
  std::vector<int64_t> actual_q_lens(num_query_tokens);
  std::iota(actual_q_lens.begin(), actual_q_lens.end(), int64_t{1});

  xllm::kernel::npu::npu_fused_infer_attention_decode_out_cached(
      query,
      key_view,
      value_view,
      block_table,
      actual_q_lens,
      kv_seq_lens_vec,
      scale_,
      output);
}

}  // namespace layer
}  // namespace xllm
