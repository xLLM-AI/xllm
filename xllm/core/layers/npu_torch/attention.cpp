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

#include <optional>

#include "core/framework/model/seq_lens.h"
#include "core/platform/npu/acl_graph_task_update_context.h"
#include "kernels/npu/npu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/attention_metadata.h"
#include "layers/npu_torch/fused_infer_attention_graph.h"

namespace xllm {
namespace layer {

AttentionImpl::AttentionImpl(int64_t num_heads,
                             int64_t head_size,
                             float scale,
                             int64_t num_kv_heads,
                             bool enable_fia_decode)
    : num_heads_(num_heads),
      head_size_(head_size),
      scale_(scale),
      num_kv_heads_(num_kv_heads),
      enable_fia_decode_(enable_fia_decode) {}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> AttentionImpl::forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    torch::Tensor& key,
    torch::Tensor& value,
    KVCache& kv_cache) {
  if (attn_metadata.q_cu_seq_lens_host_.size() == 1) {
    return {torch::empty_like(query), std::nullopt};
  }

  const torch::Tensor k_cache = kv_cache.get_k_cache();
  const torch::Tensor v_cache = kv_cache.get_v_cache();

  const bool ragged = attn_metadata.use_ragged_kv_;
  if (!attn_metadata.prefill_without_cache) {
    xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
    reshape_paged_cache_params.key = key.view({-1, num_kv_heads_, head_size_});
    reshape_paged_cache_params.value =
        value.view({-1, num_kv_heads_, head_size_});
    reshape_paged_cache_params.k_cache = k_cache;
    reshape_paged_cache_params.v_cache = v_cache;
    reshape_paged_cache_params.slot_mapping = attn_metadata.slot_mapping;
    xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);
  }

  query = query.view({-1, num_heads_, head_size_});
  const auto& block_table = attn_metadata.block_table;
  const auto& tiling_data = attn_metadata.paged_attention_tiling_data;
  const auto& graph = attn_metadata.acl_graph_task_update_context;
  const auto& kv_seq_lens_vec = attn_metadata.kv_seq_lens_host_vec;
  if (ragged ||
      (!graph && !tiling_data.defined() &&
       ((attn_metadata.sliding_window > 0 &&
         attn_metadata.fia_attn_mask.defined()) ||
        util::has_multi_token_query(attn_metadata.q_cu_seq_lens_host_)))) {
    if (ragged) {
      key = key.view({-1, num_kv_heads_, head_size_});
      value = value.view({-1, num_kv_heads_, head_size_});
    }
    const auto result = xllm::kernel::npu::npu_fused_infer_attention(
        query,
        ragged ? key : k_cache.flatten(/*start_dim=*/2),
        ragged ? value : v_cache.flatten(/*start_dim=*/2),
        attn_metadata.is_causal && attn_metadata.fia_attn_mask.defined()
            ? std::make_optional(attn_metadata.fia_attn_mask)
            : std::nullopt,
        ragged ? std::nullopt : std::make_optional(block_table),
        attn_metadata.q_cu_seq_lens_host_,
        ragged ? attn_metadata.kv_cu_seq_lens_host_vec : kv_seq_lens_vec,
        scale_,
        /*softmax_lse_flag=*/false,
        attn_metadata.is_causal,
        attn_metadata.sliding_window);
    return {std::get<0>(result).view({-1, num_heads_ * head_size_}),
            std::nullopt};
  }

  torch::Tensor output = torch::empty_like(query);
  if (tiling_data.defined() || (!graph && !enable_fia_decode_)) {
    const auto& lengths = attn_metadata.kv_seq_lens_host.defined()
                              ? attn_metadata.kv_seq_lens_host
                              : attn_metadata.kv_seq_lens;
    if (tiling_data.defined()) {
      const auto& mask = attn_metadata.paged_attention_mask;
      xllm::kernel::npu::batch_decode_acl_graph(query,
                                                k_cache,
                                                v_cache,
                                                scale_,
                                                block_table,
                                                lengths,
                                                tiling_data,
                                                mask,
                                                output);
    } else {
      xllm::kernel::npu::batch_decode(
          query, k_cache, v_cache, scale_, block_table, lengths, output);
    }
  } else {
    auto key_view = k_cache.flatten(/*start_dim=*/2);
    auto value_view = v_cache.flatten(/*start_dim=*/2);
    const auto query_ends =
        torch::IntArrayRef(attn_metadata.q_cu_seq_lens_host_)
            .slice(/*start=*/1);
    if (graph) {
      const bool grouped = query_ends.front() > 1;
      detail::run_fused_infer_attention_graph(
          graph,
          query,
          key_view,
          value_view,
          block_table,
          query_ends,
          kv_seq_lens_vec,
          scale_,
          output,
          grouped && attn_metadata.is_causal ? attn_metadata.fia_attn_mask
                                             : torch::Tensor(),
          grouped ? attn_metadata.sliding_window : 0);
    } else {
      CHECK_EQ(std::ssize(kv_seq_lens_vec), query.size(/*dim=*/0))
          << "FIA decode KV lengths must match query tokens";
      xllm::kernel::npu::npu_fused_infer_attention_decode_out_cached(
          query,
          key_view,
          value_view,
          block_table,
          query_ends,
          kv_seq_lens_vec,
          scale_,
          output);
    }
  }
  return {output.view({-1, num_heads_ * head_size_}), std::nullopt};
}

}  // namespace layer
}  // namespace xllm
