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
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/layout/cache_growth_requirements.h"
#include "core/kv_cache/prefix/prefix_cache_producer.h"

namespace xllm {

class KVCacheState;
class Sequence;
class VmmKVPageAllocator;

// Owns resource leaves by stable partition identity. Legacy worker-slot views
// borrow those leaves for existing prefix/Host protocols only.
class CompositeBlockManager final {
 public:
  struct LeafEntry {
    std::unique_ptr<BlockManager> leaf;
    bool participates_in_admission = true;
    std::optional<BlockType> legacy_type;
  };
  using PartitionMap = std::map<CachePartitionId, LeafEntry>;

  // Borrowed compatibility entries; the PartitionMap is the sole leaf owner.
  struct LegacyLeafEntry {
    BlockManager* leaf;
    bool supports_prefix_cache;
  };
  using LegacyLeafMap = std::map<BlockType, LegacyLeafEntry>;

  // Raw prefix-cache aliases returned by one leaf. The caller must either
  // mount every valid alias or return it with release_probes().
  struct ProbeResult {
    BlockType type = BlockType::KV;
    BlockManager* leaf = nullptr;
    std::vector<Block> blocks;
  };

  // Which prefix-cache-supported leaf shape this composite carries. Classified
  // once at construction and cached in `combination_`; the sequence-level
  // orchestrators dispatch on it to pick the trim / mount strategy.
  //   FLAT_KV        Plain KV. No cross-leaf trim.
  //   FLAT_KV_LINEAR KV + LINEAR restore. Clamp KV to LINEAR's recoverable
  //                  budget and select its deepest checkpoint.
  //   SWA_COMPRESSED SWA + C4 + C128. Cross-leaf min, C128-stride clamp,
  //                  SWA tail-continuity, exact-repeat pop.
  //   UNSUPPORTED    No prefix-capable leaf or --enable_prefix_cache=false.
  enum class LeafCombination : int8_t {
    FLAT_KV,
    FLAT_KV_LINEAR,
    SWA_COMPRESSED,
    UNSUPPORTED,
  };

  enum class CacheTier : int8_t {
    DEVICE,
    HOST,
  };

  CompositeBlockManager(PartitionMap partitions,
                        BlockManager::Options options,
                        CacheTier cache_tier = CacheTier::DEVICE);

  // Sequence-level orchestration drives each leaf's own primitives and writes
  // results back into KVCacheState
  // under the leaf's partition_id().
  bool allocate_sequence(Sequence* seq,
                         size_t num_tokens,
                         bool cache_prefix = true);
  void release_out_of_window_for_sequence(Sequence* seq);
  void deallocate_for_sequence(Sequence* seq, bool cache_prefix = true);
  void allocate_shared_for_sequence(Sequence* seq);
  std::shared_ptr<KVCacheBlockLease> begin_prefix_batch();
  void publish_prefix(Sequence* seq);
  void publish_prefix(Sequence* seq, size_t num_tokens);
  // A null producer is reserved for externally confirmed contents, such as a
  // completed Host restore. Ordinary publication passes the sequence producer.
  void publish_prefix_up_to(
      Sequence* seq,
      size_t token_limit,
      const std::shared_ptr<PrefixCacheProducer>& producer = {});
  // Commit the common Host prefix after Store writes have stopped. Rolling
  // back an unsubmitted read keeps the previously confirmed prefix.
  void finish_prefetch(Sequence& seq, size_t hit_tokens, Block checkpoint = {});

  // Probe every prefix-capable leaf without mounting the returned aliases.
  std::vector<ProbeResult> probe_prefix_cache(Sequence& seq) const;
  static void release_probes(std::vector<ProbeResult>& probes);

  const LegacyLeafMap& leaf_entries() const { return leaves_; }
  const PartitionMap& partition_entries() const { return partitions_; }
  LeafCombination leaf_combination() const { return combination_; }
  const BlockManager::Options& options() const { return options_; }

  BlockManager* leaf_of(BlockType type) const;

  CacheGrowthRequirements cache_growth_requirements(
      const Sequence& sequence,
      size_t num_tokens,
      int32_t dp_rank,
      std::optional<size_t> chunk_end_tokens = std::nullopt) const;
  CacheCapacitySnapshot capacity_snapshot(int32_t dp_rank) const;

  // Stats use the shared pool when enabled, otherwise the capacity leaf.
  size_t num_blocks_in_prefix_cache() const;
  size_t num_free_blocks() const;
  size_t num_used_blocks() const;
  double kv_cache_utilization() const;
  size_t num_total_blocks() const;
  size_t admission_capacity() const;

  void reserve_virtual_memory_padding_blocks();

 private:
  // The admission leaf whose raw block count defines the pool's
  // scheduler-facing capacity unit. Picks the finest-grained admission leaf
  // (smallest block_size): KV for flat layouts, C4 for compressed layouts.
  const LeafEntry* capacity_leaf() const;

  LeafCombination classify_leaf_combination() const;

  KVCacheState& kv_state_for(Sequence& seq) const;
  void bind_sequence_state(KVCacheState& state) const;
  bool uses_recurrent_slots(CacheRetention retention) const;

  bool reclaim_shared_cache();
  bool reclaim_shared_prefix();
  void record_shared_checkpoint(Sequence& seq, size_t checkpoint_index);

  const uint64_t prefix_execution_domain_ = PrefixCacheProducer::new_domain();
  uint64_t prefix_step_ = 0;
  BlockManager::Options options_;
  std::shared_ptr<StaticKVBlockPool> shared_block_pool_;
  std::shared_ptr<VmmKVBlockPool> virtual_block_pool_;
  PartitionMap partitions_;
  LegacyLeafMap leaves_;
  // Preserve legacy acquisition order, including EMBEDDING before LINEAR.
  std::vector<BlockManager*> growth_order_;
  LeafCombination combination_;
  CacheTier cache_tier_;
};

// Build the identity-keyed resource composition for one DP rank.
CompositeBlockManager::PartitionMap build_composite_partitions(
    const BlockManager::Options& options,
    int32_t dp_rank = 0,
    VmmKVPageAllocator* page_allocator = nullptr);

}  // namespace xllm
