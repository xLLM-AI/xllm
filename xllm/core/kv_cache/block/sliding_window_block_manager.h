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
#include "core/kv_cache/layout/sliding_window_retention.h"

namespace xllm {

// Sliding-window leaf of CompositeBlockManager. Reuses BlockManagerImpl's
// physical pool and flat-append growth. Rolling retention boundaries come from
// SlidingWindowRetention; this leaf applies them to sequence-owned resources.
// SWA-specific behavior:
//   - release_out_of_window() drops leading slid-out blocks; released
//     positions stay as invalid placeholders so DSA modulo indexing
//     (`(pos/block_size) % semantic_cols`) remains stable.
//   - Prefix cache is gap-tolerant (LinearStatePrefixCache backend); the
//     tail-continuity check lives on the composite. TEXT hasher only.
class SlidingWindowBlockManager : public BlockManagerImpl {
 public:
  explicit SlidingWindowBlockManager(Options options,
                                     bool start_at_restored_prefix = false);
  ~SlidingWindowBlockManager() override = default;

  CacheBlockGrowthRequirements cache_growth_requirements(
      const Sequence& sequence,
      const KVCacheState& kv_state,
      size_t num_tokens) const override;

  std::optional<CacheGrowthReservation> reserve_for_sequence(
      Sequence* seq,
      const KVCacheState& kv_state,
      size_t num_tokens) override;
  void commit_for_sequence(Sequence* seq,
                           KVCacheState& kv_state,
                           const CacheGrowthReservation& reserved) override;
  bool allocate_for_prefetch(Sequence* seq, size_t num_tokens) override;
  void trim_prefetch_blocks(Sequence& seq, size_t max_hit_tokens) override;

  // Deallocate leading blocks that have slid out of the window; leaves
  // invalid placeholders in their slots. Called by the composite after a
  // successful allocate commit.
  void release_out_of_window(Sequence* seq, KVCacheState& kv_state) override;

  // Gap-tolerant SWA probe. Delegates to LinearStatePrefixCache::match; see
  // that class for the shape returned. Composite owns the tail-continuity
  // check and the min-across-leaves clamp.
  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& consumer = {}) override;

  uint32_t swa_blocks_per_seq() const { return options_.swa_blocks_per_seq(); }

 private:
  size_t growth_begin_block(const Sequence& sequence,
                            const KVCacheState& kv_state,
                            size_t num_tokens) const;
  void release_out_of_window(KVCacheState& kv_state, size_t cached_tokens);

  SlidingWindowRetention retention_;
  // Decoder windows have no shared history to restore before the first suffix
  // block.
  const bool start_at_restored_prefix_;
};

}  // namespace xllm
