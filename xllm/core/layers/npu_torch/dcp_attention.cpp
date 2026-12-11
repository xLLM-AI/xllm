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

#include <vector>

#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/dcp_attention_merge.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/parallel_state/process_group.h"
#include "kernels/npu/npu_ops_api.h"

namespace xllm::layer {
torch::Tensor dcp_decode(const torch::Tensor& query,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const AttentionMetadata& attention_metadata,
                         ProcessGroup& dcp_group) {
  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const auto [local_output, local_lse] = kernel::npu::dcp_paged_attention(
      gathered_query, key_cache, value_cache, attention_metadata);
  const auto merged = merge_dcp_attention_shards(
      dcp_group.allgather_base_sync(local_output.contiguous()),
      dcp_group.allgather_base_sync(local_lse.contiguous()));
  const int64_t local_num_heads = query.size(/*dim=*/1);
  const int64_t head_begin = dcp_group.rank() * local_num_heads;
  return merged.slice(/*dim=*/1, head_begin, head_begin + local_num_heads)
      .contiguous();
}

torch::Tensor dcp_chunked_prefill(const torch::Tensor& query,
                                  const torch::Tensor& key,
                                  const torch::Tensor& value,
                                  const torch::Tensor& key_cache,
                                  const torch::Tensor& value_cache,
                                  const AttentionMetadata& attention_metadata,
                                  ProcessGroup& dcp_group) {
  const KVShardBatchMetadata& shard_metadata =
      *attention_metadata.kv_shard_batch_metadata;
  const bool has_context = shard_metadata.has_context;
  const auto [current_output_raw, current_lse_raw] =
      kernel::npu::dcp_prefill_attention(query, key, value, attention_metadata);
  if (!has_context) {
    return current_output_raw;
  }

  const torch::Tensor gathered_query =
      parallel_state::gather(query, &dcp_group, /*dim=*/1);
  const auto [context_output, context_lse] = kernel::npu::dcp_paged_attention(
      gathered_query, key_cache, value_cache, attention_metadata);
  const int64_t head_begin = dcp_group.rank() * query.size(1);
  return merge_dcp_attention_shards(
      torch::cat({dcp_group.allgather_base_sync(context_output.contiguous())
                      .narrow(/*dim=*/2, head_begin, query.size(1)),
                  current_output_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0),
      torch::cat({dcp_group.allgather_base_sync(context_lse.contiguous())
                      .narrow(/*dim=*/2, head_begin, query.size(1)),
                  current_lse_raw.unsqueeze(/*dim=*/0)},
                 /*dim=*/0));
}

}  // namespace xllm::layer
