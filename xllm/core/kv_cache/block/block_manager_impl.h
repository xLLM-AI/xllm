/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/block/static_kv_block_pool.h"
#include "core/kv_cache/prefix/prefix_cache.h"

namespace xllm {

class BlockManagerImpl : public BlockManager {
 public:
  explicit BlockManagerImpl(const Options& options);
  virtual ~BlockManagerImpl() {
    prefix_cache_.reset();
    if (options_.shared_block_pool()) {
      CHECK_EQ(num_used_blocks_, 0u) << "Not all blocks have been freed";
    } else {
      CHECK_EQ(num_free_blocks_, free_blocks_.size() - 1)
          << "Not all blocks have been freed";
    }
  };

  // Try to allocate blocks with num_blocks,
  // return {} if not enough blocks
  std::vector<Block> allocate(size_t num_blocks) override;

  void deallocate(const Slice<Block>& blocks) override;
  void release(std::span<Block> blocks) override;

  // Reserve flat history growth without changing the sequence. Window,
  // recurrent and sequence-scoped leaves provide their own resource demand.
  std::optional<CacheGrowthReservation> reserve_for_sequence(
      Sequence* seq,
      const KVCacheState& kv_state,
      size_t num_tokens) override;
  bool allocate_for_prefetch(Sequence* seq, size_t num_tokens) override;
  void trim_prefetch_blocks(Sequence& seq, size_t max_hit_tokens) override;

  // allocate shared blocks when enable prefix cache
  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {}) override;

  // cache blocks when enable prefix cache
  void cache(const Slice<int32_t>& token_ids,
             std::vector<Block>& blocks,
             size_t existed_shared_blocks_num = 0,
             const MMData& mm_data = MMData(),
             const Slice<XXH3Key>& block_hashes = {}) override;
  void cache(const std::vector<Block>& blocks) override;

  size_t num_blocks_in_prefix_cache() const override {
    if (options_.enable_prefix_cache()) {
      return prefix_cache_->num_blocks();
    }
    return 0;
  }

  CacheBlockCapacity capacity_snapshot() const override;

  // free blocks num
  size_t num_free_blocks() const override {
    return options_.shared_block_pool()
               ? options_.shared_block_pool()->num_free_blocks(block_type())
               : num_free_blocks_.load(std::memory_order_relaxed);
  }
  size_t evict_prefix_cache(size_t num_blocks) override;
  std::vector<PrefixCacheEntry> prefix_cache_entries() const override;
  bool evict_cached_block(const XXH3Key& hash) override;
  void set_prefix_dependency(const XXH3Key& hash,
                             const XXH3Key& dependency) override;

  // used blocks num
  size_t num_used_blocks() const override {
    const size_t blocks = num_used_blocks_.load(std::memory_order_relaxed);
    return options_.shared_block_pool()
               ? blocks *
                     options_.shared_block_pool()->slots_per_block(block_type())
               : blocks;
  }

  // current kv cache utilization.
  double kv_cache_utilization() const override {
    return static_cast<double>(num_used_blocks()) / num_total_blocks();
  }

  // call BlockManager to free block used by Block.
  void free(int32_t block_id) override;

  // allocate a list of blocks
  // std::vector<Block> allocate(uint32_t n_blocks) override;

  // allocate a block
  Block allocate() override;

  // total blocks num
  size_t num_total_blocks() const override {
    return options_.shared_block_pool()
               ? options_.shared_block_pool()->num_total_slots()
               : free_blocks_.size() - 1;
  }

 protected:
  // Prefer free blocks. Under pressure, borrow obsolete sequence slots after
  // removing their cache aliases; the sequence keeps its original handles
  // until commit, so an abandoned reservation preserves the old state.
  std::vector<Block> reserve_growth_blocks(
      size_t count,
      Sequence* seq,
      const Slice<Block>& recyclable,
      std::vector<size_t>* recycled_positions);
  std::vector<Block> allocate_with_placement(size_t num_blocks,
                                             const void* placement_hint);

  // Flip a block's entry in `usage_ids` from 0 to 1. Returns true if the flip
  // happened; false if the entry was already 1 (i.e. block was already marked
  // used). Shared with subclasses (e.g. SlidingWindowBlockManager) that need
  // to reproduce the base allocate_shared refcount bookkeeping over their own
  // custom probe path. Static-friendly signature keeps callers free of `this`.
  static bool mark_used(std::vector<uint8_t>& usage_ids, int32_t block_id);
  bool allocate_prefetch_range(Sequence* seq,
                               size_t num_tokens,
                               size_t required_begin_block);
  bool allocate_missing_blocks(const std::vector<size_t>& missing,
                               const Slice<XXH3Key>& hashes,
                               std::vector<Block>& blocks);

 private:
  // check if has enough slots, if not, try to evict some blocks
  // from the prefix cache
  bool has_enough_blocks(uint32_t num_blocks);

 protected:
  // prefix cache
  std::unique_ptr<PrefixCache> prefix_cache_;

  // reserved block id for padding
  Block padding_block_;

  // number of used blocks
  std::atomic<size_t> num_used_blocks_{0};

  // free block count
  std::atomic<size_t> num_free_blocks_{0};

  // block size
  size_t block_size_ = 0;

  // free block list
  std::vector<int32_t> free_blocks_;

  // Whether a block is already counted in num_used_blocks_.
  std::vector<uint8_t> usage_accounted_ids_;
};

}  // namespace xllm
