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

#include <algorithm>
#include <iterator>

#include "core/framework/request/sequence.h"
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

bool SlidingWindowBlockManager::allocate_for_prefetch(Sequence* seq,
                                                      size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }
  const size_t block_size = options_.block_size();
  const size_t target_blocks = num_tokens / block_size;
  constexpr size_t c128_span_blocks = 128;
  const size_t window_span =
      std::min<size_t>(options_.swa_blocks_per_seq(), c128_span_blocks);

  KVCacheState& host_state = seq->host_kv_state();
  const CachePartitionId& partition_id = this->partition_id();
  const BlockType block_type = this->block_type();
  host_state.bind_partition(
      partition_id, legacy_cache_retention(block_type), block_type);
  const size_t cached_cursor =
      std::min(host_state.num_cached_blocks(partition_id), target_blocks);
  const size_t shared_blocks = host_state.shared_blocks_num(partition_id);
  std::vector<Block> old = host_state.take_blocks(partition_id);
  old.resize(target_blocks);

  std::vector<Block> blocks(target_blocks);
  for (size_t index = 0; index < old.size(); ++index) {
    if (index % c128_span_blocks >= c128_span_blocks - window_span) {
      blocks[index] = std::move(old[index]);
    }
  }
  deallocate(old);
  old.clear();

  const Slice<XXH3Key> hashes = seq->block_hashes(
      static_cast<uint32_t>(block_size), options_.num_lookahead_tokens());
  CHECK_GE(hashes.size(), target_blocks);
  std::vector<size_t> missing;
  for (size_t index = cached_cursor; index < target_blocks; ++index) {
    if (index % c128_span_blocks >= c128_span_blocks - window_span &&
        !blocks[index].is_valid()) {
      missing.emplace_back(index);
    }
  }

  const bool complete = allocate_missing_blocks(missing, hashes, blocks);
  if (!blocks.empty()) {
    host_state.replace_composite_blocks(partition_id,
                                        std::move(blocks),
                                        std::min(shared_blocks, target_blocks),
                                        target_blocks);
  }
  return complete;
}

void SlidingWindowBlockManager::trim_prefetch_blocks(Sequence& seq,
                                                     size_t max_hit_tokens) {
  KVCacheState& host_state = seq.host_kv_state();
  const CachePartitionId& partition_id = this->partition_id();
  const BlockType block_type = this->block_type();
  host_state.bind_partition(
      partition_id, legacy_cache_retention(block_type), block_type);
  std::vector<Block> blocks = host_state.take_blocks(partition_id);
  const size_t block_size = this->block_size();
  const size_t keep = std::min(max_hit_tokens / block_size, blocks.size());
  size_t window_end = 0;
  for (size_t index = keep; index > 0; --index) {
    if (blocks[index - 1].is_valid()) {
      window_end = index;
      break;
    }
  }
  const size_t window_begin =
      window_end - std::min<size_t>(window_end, options_.swa_blocks_per_seq());
  std::vector<Block> window(
      std::make_move_iterator(blocks.begin() + window_begin),
      std::make_move_iterator(blocks.begin() + window_end));
  deallocate(blocks);
  blocks.clear();
  if (window.empty()) {
    return;
  }

  const Slice<XXH3Key> hashes = seq.block_hashes(
      static_cast<uint32_t>(block_size), options_.num_lookahead_tokens());
  CHECK_GE(hashes.size(), window_end);
  for (size_t i = 0; i < window.size(); ++i) {
    window[i].set_hash_value(hashes[window_begin + i].data);
  }
  BlockManagerImpl::cache(window);

  blocks.resize(window_end);
  std::move(window.begin(), window.end(), blocks.begin() + window_begin);
  host_state.replace_composite_blocks(
      partition_id, std::move(blocks), window_end, window_end);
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
