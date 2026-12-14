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
#include "core/kv_cache/layout/recurrent_state_growth_plan.h"
#include "util/hash_util.h"

namespace xllm {

class Sequence;

// CompositeBlockManager leaf for Qwen3.5 GDN linear-state checkpoints.
// Registered under BlockType::LINEAR, enable_prefix_cache=true.
//
// Inherits BlockManagerImpl for the slot id pool and prefix cache. The
// inherited prefix_cache_ serves as the checkpoint index (LRU + eviction that
// skips is_shared() slots). Hash domain is INDEPENDENT of the KV leaf — keys
// are chained per prefill chunk (Sequence::update_linear_state_hashes), not
// from KV block hashes.
//
// The id pool is unified: slot ids [1, num_slots) serve LIVE slots (held by a
// sequence under composite_blocks_[LINEAR]) AND committed CHECKPOINT slots
// (owned by prefix_cache_) interchangeably under reference counting. Slot 0 is
// the inherited padding block.
class LinearStateBlockManager final : public BlockManagerImpl {
 public:
  explicit LinearStateBlockManager(BlockManager::Options options);
  ~LinearStateBlockManager() override = default;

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
  // The pre-hashed cache(const std::vector<Block>&) primitive is reused
  // verbatim for checkpoint insertion, so keep the base version instead of a
  // bespoke one.
  using BlockManagerImpl::cache;

 private:
  RecurrentStateGrowthPlan plan_state_growth(
      const Sequence& sequence,
      const KVCacheState& kv_state) const;
};

class HostLinearStateBlockManager final : public BlockManagerImpl {
 public:
  explicit HostLinearStateBlockManager(BlockManager::Options options);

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

  void trim_prefetch_blocks(Sequence& seq, size_t max_hit_tokens) override;

 private:
  size_t target_checkpoint_index(const Sequence& sequence,
                                 size_t num_tokens) const;
};

}  // namespace xllm
