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

#include "core/kv_cache/block/sliding_window_block_manager.h"

#include <utility>

#include "core/kv_cache/prefix/prefix_cache.h"

namespace xllm {

SlidingWindowBlockManager::SlidingWindowBlockManager(Options options)
    : BlockManagerImpl(options.cache_retention(CacheRetention::WINDOW)) {
  CHECK_GT(options_.swa_blocks_per_seq(), 0u)
      << "swa_blocks_per_seq must be positive";
}

std::optional<CacheGrowthReservation>
SlidingWindowBlockManager::reserve_window_blocks(size_t count,
                                                 const Slice<Block>& expired) {
  std::vector<size_t> recycled_positions;
  auto blocks = reserve_growth_blocks(
      count, /*placement_hint=*/nullptr, expired, &recycled_positions);
  if (blocks.size() != count) {
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(blocks),
                                std::move(recycled_positions));
}

std::vector<Block> SlidingWindowBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  if (!options_.enable_prefix_cache()) {
    return {};
  }
  AUTO_COUNTER(prefix_cache_latency_seconds_match);
  std::vector<Block> result = prefix_cache_->match(token_ids,
                                                   /*existed_shared_blocks=*/{},
                                                   mm_data,
                                                   block_hashes,
                                                   consumer);
  activate_cached_blocks(result);
  return result;
}

}  // namespace xllm
