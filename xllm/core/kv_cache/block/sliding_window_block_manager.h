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

#include "core/kv_cache/block/block_manager_impl.h"

namespace xllm {

// Allocate the live window and borrow eligible expired blocks under pressure.
// Only the sequence owner can retire their original positions after commit.
class SlidingWindowBlockManager : public BlockManagerImpl {
 public:
  explicit SlidingWindowBlockManager(Options options);

  size_t num_recyclable_window_blocks(const Slice<Block>& expired,
                                      size_t limit) const override;
  std::optional<CacheGrowthReservation> reserve_window_blocks(
      size_t count,
      const Slice<Block>& expired,
      WindowAllocation allocation = WindowAllocation::PREFER_FREE) override;

  // Gap-tolerant SWA probe. Delegates to LinearStatePrefixCache::match; see
  // that class for the shape returned. Composite owns the tail-continuity
  // check and the min-across-leaves clamp.
  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& consumer = {}) override;
};

}  // namespace xllm
