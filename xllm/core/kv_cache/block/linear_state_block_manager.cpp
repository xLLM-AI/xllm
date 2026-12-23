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

#include "core/kv_cache/block/linear_state_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace xllm {

LinearStateBlockManager::LinearStateBlockManager(BlockManager::Options options)
    : BlockManagerImpl(options.block_type(BlockType::LINEAR)
                           .num_lookahead_tokens(/*value=*/0)
                           .cache_retention(CacheRetention::RECURRENT)) {
  CHECK_GT(options.num_blocks(), 1u)
      << "linear-state leaf needs at least one usable slot (plus padding)";
}

std::optional<CacheGrowthReservation>
LinearStateBlockManager::reserve_recurrent_slot(const Slice<Block>& recyclable,
                                                const void* placement_hint) {
  std::vector<size_t> recycled_positions;
  auto blocks = reserve_growth_blocks(
      /*count=*/1, placement_hint, recyclable, &recycled_positions);
  if (blocks.empty()) {
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(blocks));
}

bool LinearStateBlockManager::has_checkpoint(
    const XXH3Key& hash,
    const std::shared_ptr<PrefixCacheProducer>& consumer) const {
  return prefix_cache_->contains(hash, consumer);
}

void LinearStateBlockManager::cache_checkpoint(
    const Block& source,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  prefix_cache_->insert(Slice<Block>(&source, /*size=*/1), producer);
}

std::vector<Block> LinearStateBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& /*mm_data*/,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  // Leave a token for forward execution; KV block boundaries cannot constrain
  // sparse linear checkpoints without losing the matching recurrent state.
  if (token_ids.size() == 0) {
    return {};
  }
  return BlockManagerImpl::allocate_shared(
      token_ids.slice(0, token_ids.size() - 1),
      {},
      MMData(),
      block_hashes,
      consumer);
}

void LinearStateBlockManager::cache(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (blocks.empty() || !options_.enable_prefix_cache()) {
    return;
  }
  const size_t publish_end =
      std::min(token_ids.size() / block_size(), blocks.size() - 1);
  if (publish_end <= existed_shared_blocks_num) {
    return;
  }
  CHECK_GE(block_hashes.size(), publish_end);
  BlockManagerImpl::cache(token_ids.slice(0, publish_end * block_size()),
                          blocks,
                          existed_shared_blocks_num,
                          mm_data,
                          block_hashes,
                          producer);
}

}  // namespace xllm
