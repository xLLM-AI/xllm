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

#include "core/kv_cache/block/block_manager.h"

#include "core/framework/request/sequence_kv_state.h"

namespace xllm {

std::optional<std::vector<Block>> BlockManager::allocate_for_sequence(
    Sequence* seq,
    KVCacheState& kv_state,
    size_t num_tokens) {
  auto reserved = reserve_for_sequence(seq, kv_state, num_tokens);
  if (!reserved.has_value()) {
    return std::nullopt;
  }
  commit_for_sequence(seq, kv_state, *reserved);
  release_out_of_window(seq, kv_state);
  return std::move(*reserved).take_blocks();
}

CacheBlockGrowthRequirements BlockManager::cache_growth_requirements(
    const Sequence& /*sequence*/,
    const KVCacheState& kv_state,
    size_t num_tokens) const {
  const HistoryGrowthPlan plan = plan_history_growth(kv_state, num_tokens);
  return {.additional_blocks = plan.additional_blocks()};
}

CacheBlockCapacity BlockManager::capacity_snapshot() const {
  return {.configured_blocks = num_total_blocks(),
          .free_blocks = num_free_blocks(),
          .used_blocks = num_used_blocks(),
          .prefix_cached_blocks = num_blocks_in_prefix_cache(),
          .admission_blocks = admission_capacity()};
}

HistoryGrowthPlan BlockManager::plan_history_growth(
    const KVCacheState& kv_state,
    size_t num_tokens) const {
  return HistoryGrowthPlan(
      block_size(), kv_state.num_blocks(partition_id()), num_tokens);
}

}  // namespace xllm
