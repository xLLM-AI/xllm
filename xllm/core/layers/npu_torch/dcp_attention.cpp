/* Copyright 2026 The xLLM Authors.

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

#include "layers/npu_torch/dcp_attention.h"

#include <glog/logging.h>

#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "core/layers/common/dcp_attention_merge.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/parallel_state/process_group.h"
#include "kernels/npu/npu_ops_api.h"
#include "layers/common/attention_metadata.h"
#include "layers/npu_torch/fused_infer_attention_graph.h"
#include "platform/npu/acl_graph_task_update_context.h"

namespace xllm::layer {
namespace {

std::pair<torch::Tensor, torch::Tensor> run_local_dcp_cache_attention(
    const torch::Tensor& gathered_query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const AttentionMetadata& attention_metadata,
    double scale,
    ProcessGroup& dcp_group) {
  const auto& shard_metadata = *attention_metadata.kv_shard_batch_metadata;
  const auto& query_end_offsets = shard_metadata.query_end_offsets;
  const auto& local_lengths = attention_metadata.is_chunked_prefill
                                  ? shard_metadata.local_context_lengths
                                  : shard_metadata.local_kv_lengths;
  const int64_t block_size = key_cache.size(1);
  const torch::Tensor key_view =
      key_cache.view({key_cache.size(0), block_size, -1});
  const torch::Tensor value_view =
      value_cache.view({value_cache.size(0), block_size, -1});

  if (attention_metadata.paged_attention_tiling_data.defined()) {
    torch::Tensor partial_output = torch::empty_like(gathered_query);
    torch::Tensor partial_lse = detail::run_fused_infer_attention_graph(
        attention_metadata.acl_graph_task_update_context,
        gathered_query,
        key_view,
        value_view,
        attention_metadata.block_table,
        query_end_offsets,
        local_lengths,
        scale,
        &dcp_group,
        npu::FusedInferAttentionGraphBranch::kDecode,
        partial_output);
    const torch::Tensor& empty_shards = shard_metadata.empty_shard_mask;
    partial_lse.copy_(torch::where(
        empty_shards,
        torch::full_like(partial_lse, -std::numeric_limits<float>::infinity()),
        partial_lse));
    return {partial_output, partial_lse};
  }

  auto [partial_output, partial_lse] = kernel::npu::npu_fused_infer_attention(
      gathered_query,
      key_view,
      value_view,
      /*atten_mask=*/std::nullopt,
      std::make_optional(attention_metadata.block_table),
      query_end_offsets,
      local_lengths,
      scale,
      /*is_decode=*/true,
      /*softmax_lse_flag=*/true);
  int64_t previous_query_end = 0;
  const size_t request_count = local_lengths.size();
  for (size_t request_index = 0; request_index < request_count;
       ++request_index) {
    const int64_t query_end = query_end_offsets[request_index];
    if (local_lengths[request_index] == 0) {
      partial_lse
          .narrow(/*dim=*/0, previous_query_end, query_end - previous_query_end)
          .fill_(-std::numeric_limits<float>::infinity());
    }
    previous_query_end = query_end;
  }
  return {partial_output, partial_lse};
}

}  // namespace

void dcp_decode(const torch::Tensor& query,
                torch::Tensor& output,
                const torch::Tensor& key_cache,
                const torch::Tensor& value_cache,
                const AttentionMetadata& attention_metadata,
                double scale,
                ProcessGroup& dcp_group) {
  CHECK(attention_metadata.kv_shard_batch_metadata != nullptr)
      << "DCP decode requires shared cache-shard batch metadata";
  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const auto [local_output, local_lse] =
      run_local_dcp_cache_attention(gathered_query,
                                    key_cache,
                                    value_cache,
                                    attention_metadata,
                                    scale,
                                    dcp_group);
  const auto merged = merge_dcp_attention_shards(
      dcp_group.allgather_base_sync(local_output.contiguous()),
      dcp_group.allgather_base_sync(local_lse.contiguous()));
  const int64_t local_num_heads = output.size(/*dim=*/1);
  const int64_t head_begin = dcp_group.rank() * local_num_heads;
  output.copy_(merged.slice(
      /*dim=*/1, head_begin, head_begin + local_num_heads));
}

void dcp_chunked_prefill(const torch::Tensor& query,
                         const torch::Tensor& key,
                         const torch::Tensor& value,
                         torch::Tensor& output,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const AttentionMetadata& attention_metadata,
                         double scale,
                         ProcessGroup& dcp_group) {
  CHECK(attention_metadata.kv_shard_batch_metadata != nullptr)
      << "DCP prefill requires shared cache-shard batch metadata";
  const KVShardBatchMetadata& shard_metadata =
      *attention_metadata.kv_shard_batch_metadata;
  const auto& query_end_offsets = shard_metadata.query_end_offsets;
  const bool has_context = shard_metadata.has_context;
  const auto [current_output_raw, current_lse_raw] =
      kernel::npu::npu_fused_infer_attention(
          query,
          key,
          value,
          attention_metadata.fia_attn_mask.defined()
              ? std::make_optional(attention_metadata.fia_attn_mask)
              : std::nullopt,
          /*block_table=*/std::nullopt,
          query_end_offsets,
          query_end_offsets,
          scale,
          /*is_decode=*/false,
          /*softmax_lse_flag=*/has_context,
          attention_metadata.is_causal);
  if (!has_context) {
    output.copy_(current_output_raw);
    return;
  }

  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const auto [context_output, context_lse] =
      run_local_dcp_cache_attention(gathered_query,
                                    key_cache,
                                    value_cache,
                                    attention_metadata,
                                    scale,
                                    dcp_group);
  const int64_t head_begin = dcp_group.rank() * query.size(1);
  const auto merged = merge_dcp_attention_shards(
      torch::cat({dcp_group.allgather_base_sync(context_output.contiguous())
                      .narrow(/*dim=*/2, head_begin, query.size(1)),
                  current_output_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0),
      torch::cat({dcp_group.allgather_base_sync(context_lse.contiguous())
                      .narrow(/*dim=*/2, head_begin, query.size(1)),
                  current_lse_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0));
  output.copy_(merged);
}

}  // namespace xllm::layer
