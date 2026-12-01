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

#pragma once

#include <algorithm>
#include <optional>

#include "core/kv_cache/manager/block_manager_pool.h"

namespace xllm::test {

inline bool contains_checkpoint(const BlockManager* leaf, const XXH3Key& hash) {
  return std::ranges::any_of(
      leaf->prefix_cache_entries(),
      [&hash](const PrefixCacheEntry& entry) { return entry.hash == hash; });
}

inline std::optional<CachePartitionCapacity> recurrent_capacity(
    const BlockManagerPool& pool) {
  const auto snapshot = pool.capacity_snapshot(/*dp_rank=*/0);
  if (!snapshot) {
    return std::nullopt;
  }
  const auto& partitions = snapshot->partitions;
  const auto recurrent = std::ranges::find(partitions,
                                           /*value=*/CacheRetention::RECURRENT,
                                           &CachePartitionCapacity::retention);
  if (recurrent == partitions.end()) {
    return std::nullopt;
  }
  return *recurrent;
}

}  // namespace xllm::test
