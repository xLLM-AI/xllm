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

#include <memory>
#include <mutex>

#include "core/kv_cache/block/block_manager.h"

namespace xllm {

// Concurrency adapter: wraps an inner leaf BlockManager and serializes every
// entry point under one recursive mutex. Used for modes whose sequence-level
// calls run off the scheduler thread (disagg PD / kvcache store prefill
// threadpools).
//
// Composition, not inheritance: the inner manager is always a leaf
// (BlockManagerImpl / EmbeddingBlockManager / ...), never a
// CompositeBlockManager. The composite constructs this wrapper around the
// leaves that need it.
class ConcurrentBlockManagerImpl : public BlockManager {
 public:
  explicit ConcurrentBlockManagerImpl(std::unique_ptr<BlockManager> inner);
  ~ConcurrentBlockManagerImpl() override = default;

  // Block-level primitives.
  std::vector<Block> allocate(size_t num_blocks,
                              SlabPlacement* placement = nullptr) override;
  void deallocate(const Slice<Block>& blocks) override;
  void release(std::span<Block> blocks) override;
  void free(int32_t block_id) override;

  Block acquire_cached(const XXH3Key& hash) override;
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
  void cache(const std::vector<Block>& blocks,
             std::vector<PrefixCacheEventData> event_data = {}) override;

  CacheBlockCapacity capacity_snapshot() const override;

  size_t num_recyclable_window_blocks(const Slice<Block>& expired,
                                      size_t limit) const override;
  std::optional<CacheGrowthReservation> reserve_history_blocks(
      size_t count,
      SlabPlacement* placement = nullptr) override;
  std::optional<CacheGrowthReservation> reserve_window_blocks(
      size_t count,
      const Slice<Block>& expired,
      WindowAllocation allocation = WindowAllocation::PREFER_FREE) override;
  std::optional<CacheGrowthReservation> reserve_recurrent_slot(
      const Slice<Block>& recyclable,
      SlabPlacement* placement = nullptr) override;
  bool has_checkpoint(
      const XXH3Key& hash,
      const std::shared_ptr<PrefixCacheProducer>& consumer) const override;
  void cache_checkpoint(
      const Block& source,
      const std::shared_ptr<PrefixCacheProducer>& producer) override;
  std::vector<Block> allocate_prefetch_blocks(size_t max_blocks) override;

  size_t num_blocks_in_prefix_cache() const override;
  size_t evict_prefix_cache(size_t num_blocks) override;
  std::vector<PrefixCacheEntry> prefix_cache_entries() const override;
  bool evict_cached_block(const XXH3Key& hash) override;
  void set_prefix_dependency(const XXH3Key& hash,
                             const XXH3Key& dependency) override;
  size_t num_free_blocks() const override;
  size_t num_used_blocks() const override;
  size_t num_total_blocks() const override;
  size_t admission_capacity() const override;
  double kv_cache_utilization() const override;
  void reserve_virtual_memory_padding_blocks() override;

 private:
  // Recursive: Block dtors call free() through this wrapper (we rewrite each
  // returned Block's manager_ to this), and inner_->allocate() may trigger
  // prefix-cache eviction which destroys cached Blocks while we still hold the
  // lock from the outer wrapper call. Outlive inner_ because cached Blocks also
  // call back during its destruction.
  mutable std::recursive_mutex mutex_;
  std::unique_ptr<BlockManager> inner_;  // always a leaf, never a composite
};

}  // namespace xllm
