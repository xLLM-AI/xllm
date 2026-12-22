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

#include "core/kv_cache/layout/cache_partition_builder.h"

#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

std::optional<PagedCachePartition> build_paged_cache_partition(
    const std::string& model_id,
    const ModelCacheLayout& layout,
    bool enable_prefix_cache) {
  if (!layout.paged_partition()) {
    return std::nullopt;
  }
  const auto& partition = *layout.paged_partition();
  return PagedCachePartition(CachePartitionId{model_id, partition.id().ordinal},
                             partition.token_stride(),
                             enable_prefix_cache,
                             partition.components(),
                             partition.compression_ratio(),
                             partition.sliding_window());
}

std::vector<PagedCachePartition> build_grouped_cache_partitions(
    const std::string& model_id,
    const ModelCacheLayout& layout) {
  std::vector<PagedCachePartition> partitions;
  partitions.reserve(layout.grouped_partitions().size());
  for (const auto& partition : layout.grouped_partitions()) {
    partitions.emplace_back(CachePartitionId{model_id, partition.id().ordinal},
                            partition.token_stride(),
                            partition.enable_prefix_cache(),
                            partition.components(),
                            partition.compression_ratio(),
                            partition.sliding_window());
  }
  return partitions;
}

std::optional<RecurrentCachePartition> build_recurrent_cache_partition(
    const std::string& model_id,
    const ModelCacheLayout& layout,
    int32_t checkpoint_stride,
    bool enable_prefix_cache) {
  if (!layout.recurrent_partition()) {
    return std::nullopt;
  }
  const auto& partition = *layout.recurrent_partition();
  return RecurrentCachePartition(
      CachePartitionId{model_id, partition.id().ordinal},
      checkpoint_stride,
      partition.ssm_snapshots_per_slot(),
      enable_prefix_cache,
      partition.components(),
      partition.tail_tokens_per_slot());
}

}  // namespace xllm
