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

#include <cstdint>
#include <optional>
#include <vector>

#include "core/kv_cache/block/block_manager_impl.h"
#include "util/hash_util.h"

namespace xllm {

// Live recurrent slots and cached checkpoints share the same physical pool.
// The composite supplies checkpoint hashes and chooses when to publish them.
class LinearStateBlockManager final : public BlockManagerImpl {
 public:
  explicit LinearStateBlockManager(BlockManager::Options options);
  ~LinearStateBlockManager() override = default;

  std::optional<CacheGrowthReservation> reserve_recurrent_slot(
      const Slice<Block>& recyclable,
      SlabPlacement* placement = nullptr) override;
  bool has_checkpoint(
      const XXH3Key& hash,
      const std::shared_ptr<PrefixCacheProducer>& consumer) const override;
  void cache_checkpoint(
      const Block& source,
      const std::shared_ptr<PrefixCacheProducer>& producer) override;

  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& consumer = {}) override;
  void cache(
      const Slice<int32_t>& token_ids,
      std::vector<Block>& blocks,
      size_t existed_shared_blocks_num = 0,
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& producer = {}) override;
  using BlockManagerImpl::cache;
};

}  // namespace xllm
