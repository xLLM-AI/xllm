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

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/global_flags.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/block/cache_growth_reservation.h"
#include "core/kv_cache/block/cache_partition_binding.h"
#include "core/kv_cache/events/kv_cache_event_journal.h"
#include "core/kv_cache/layout/cache_capacity_snapshot.h"
#include "core/kv_cache/layout/cache_growth_requirements.h"
#include "core/kv_cache/layout/history_growth_plan.h"
#include "core/kv_cache/layout/paged_cache_partition.h"
#include "core/kv_cache/prefix/block_hasher.h"
#include "core/kv_cache/prefix/prefix_cache_entry.h"
#include "util/timer.h"

namespace xllm {

class Sequence;
class KVCacheState;
class StaticKVBlockPool;
class StaticKVLayout;

class BlockManager {
 public:
  struct Options {
    PROPERTY(uint32_t, num_blocks) = 0;
    PROPERTY(int32_t, block_size) = 0;
    PROPERTY(bool, enable_prefix_cache) = true;
    PROPERTY(bool, enable_disagg_pd) = false;
    // Token-level sliding window size for composite SWA allocation.
    PROPERTY(uint32_t, sliding_window_size) = 0;
    // Base SWA/cache-state block rows retained per sequence.
    PROPERTY(uint32_t, swa_blocks_per_seq) = 0;
    // Total physical SWA rows computed by the KV cache estimator.
    PROPERTY(uint32_t, swa_num_blocks) = 0;
    // Scheduler token budget used to size the shared SWA burst pool.
    PROPERTY(uint32_t, max_tokens_per_batch) = 0;
    // For CompositeBlockManager (passed from upstream).
    PROPERTY(std::vector<PagedCachePartition>, grouped_partitions) = {};
    PROPERTY(uint32_t, max_seqs_per_batch) = 0;
    // Hasher type bound to the engine (TEXT for LLM, MM for VLM).
    PROPERTY(BlockHasherType, hasher_type) = BlockHasherType::TEXT;
    // Physical pool/protocol category; never the runtime partition identity.
    PROPERTY(BlockType, block_type) = BlockType::KV;
    PROPERTY(std::optional<CachePartitionId>, partition_id);
    PROPERTY(std::optional<CachePartitionId>, linear_partition_id);
    PROPERTY(CacheRetention, cache_retention) = CacheRetention::HISTORY;
    // Whether the kvcache-store (host offload) path is enabled. Composite
    // leaves are wrapped in ConcurrentBlockManagerImpl when this (or
    // enable_disagg_pd) is set.
    PROPERTY(bool, enable_kvcache_store) = false;
    // Whether host prefix-cache offload (host_blocks_factor > 1) is enabled.
    // The D2H offload-completion callback frees device/host blocks from a folly
    // executor thread, so leaves are wrapped in ConcurrentBlockManagerImpl when
    // this is set to make those mutations thread-safe against the scheduler.
    PROPERTY(bool, enable_host_offload) = false;
    // Virtual memory (VMM) KV leaf parameters. When enable_vmm_kvcache is
    // set, the KV leaf is a VmmKVBlockManager; these carry the
    // construction args the spec builder needs.
    PROPERTY(bool, enable_vmm_kvcache) = false;
    PROPERTY(bool, enable_shared_kv_cache) = false;
    PROPERTY(uint32_t, shared_linear_state_slots) = 1;
    PROPERTY(std::shared_ptr<const StaticKVLayout>, shared_layout);
    PROPERTY(std::shared_ptr<StaticKVBlockPool>, shared_block_pool);
    PROPERTY(int64_t, num_layers) = 0;
    PROPERTY(int64_t, slot_size) = 0;
    PROPERTY(size_t, virtual_block_bytes) = 0;
    PROPERTY(std::string, model_id);
    PROPERTY(std::shared_ptr<KVCacheEventJournal>, event_journal);
    PROPERTY(KVCacheEventScope, event_scope);
    // Linear-state (Qwen3.5 GDN) resource leaf. When enable_linear_state is
    // set, build_composite_leaves appends a LINEAR leaf on top of the KV
    // family. linear_state_num_slots is the total physical slot count [0, N)
    // for the unified slot pool. Both are ignored unless linear state is on.
    PROPERTY(bool, enable_linear_state) = false;
    PROPERTY(int32_t, linear_state_num_slots) = 0;
    // Effective prefill chunk size used as the state checkpoint interval.
    PROPERTY(int32_t, linear_state_chunk_stride) = -1;
    // Number of speculative tokens for MTP decode (passed from
    // runtime::Options). Used by CompositeBlockManager to adjust SWA block
    // release accounting.
    PROPERTY(uint32_t, num_speculative_tokens) = 0;
    PROPERTY(bool, instance_is_decode) = false;
  };

  explicit BlockManager(Options options) : options_(std::move(options)) {
    if (!options_.partition_id().has_value()) {
      options_.partition_id(legacy_cache_partition_id(options_.block_type()));
    }
  }
  virtual ~BlockManager() = default;

  virtual void deallocate(const Slice<Block>& blocks) = 0;

  // Consume these aliases, invalidating every handle before returning. Leaf
  // concurrency adapters hold their existing lock across accounting and the
  // reference drop so another releaser observes the updated ownership count.
  virtual void release(std::span<Block> blocks) {
    for (Block& block : blocks) {
      deallocate(Slice<Block>(&block, /*size=*/1));
      block = Block();
    }
  }

  virtual std::vector<Block> allocate(size_t num_blocks) = 0;

  // Returns the shared-prefix vector for the caller's Sequence. The vector's
  // shape is leaf-defined:
  //   - KV / C4 / C128 return a solid prefix `[valid, valid, ..., valid]`;
  //     length in blocks × block_size() is the matched-token count.
  //   - SWA returns a gap-tolerant `[opt_valid, ..., valid_last]` where the
  //     length equals last-hit-index + 1 in base blocks (attention only reads
  //     the last swa_blocks_per_seq base blocks; the composite enforces the
  //     tail-continuity check).
  //   - LINEAR (constraint leaf) returns `[inv, inv, ..., deepest_valid]` at
  //     chunk-stride granularity; the deepest slot is the class-A checkpoint
  //     restore source, and length in chunks × block_size() is the recoverable
  //     prefix length. The composite pulls that block out and never mounts
  //     LINEAR blocks into the sequence's live LINEAR vector.
  //
  // Matched-token count is `returned.size() * block_size()`; callers derive
  // it directly, so no separate out-param is needed.
  virtual std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {}) = 0;

  virtual void cache(const Slice<int32_t>& token_ids,
                     std::vector<Block>& blocks,
                     size_t existed_shared_blocks_num = 0,
                     const MMData& mm_data = MMData(),
                     const Slice<XXH3Key>& block_hashes = {}) = 0;
  virtual void cache(const std::vector<Block>& blocks) = 0;

  virtual size_t num_blocks_in_prefix_cache() const = 0;
  // The composite reclaims across groups without holding another leaf lock.
  virtual size_t evict_prefix_cache(size_t /*num_blocks*/) { return 0; }
  virtual std::vector<PrefixCacheEntry> prefix_cache_entries() const {
    return {};
  }
  virtual bool evict_cached_block(const XXH3Key& /*hash*/) { return false; }
  virtual void set_prefix_dependency(const XXH3Key& /*hash*/,
                                     const XXH3Key& /*dependency*/) {}
  virtual size_t num_free_blocks() const = 0;
  virtual size_t num_used_blocks() const = 0;
  virtual double kv_cache_utilization() const = 0;

  // get the options for the block manager
  const Options& options() const { return options_; }

  // get number of slots per block
  size_t block_size() const { return options_.block_size(); }

  // Physical category retained by shared pools and legacy transfer protocols.
  BlockType block_type() const { return options_.block_type(); }
  const CachePartitionId& partition_id() const {
    return *options_.partition_id();
  }

  CacheRetention cache_retention() const { return options_.cache_retention(); }

  // call BlockManager to free block used by Block.
  virtual void free(int32_t block_id) = 0;

  // allocate a list of blocks, used for unit test
  // virtual std::vector<Block> allocate(uint32_t n_blocks) = 0;

  // allocate a block, used for unit test
  virtual Block allocate() = 0;

  // get number of total blocks
  virtual size_t num_total_blocks() const = 0;
  // Physical KV keeps its static capacity; VmmKV supplies a live budget.
  virtual size_t admission_capacity() const { return num_total_blocks(); }

  virtual CacheBlockGrowthRequirements cache_growth_requirements(
      const Sequence& sequence,
      const KVCacheState& kv_state,
      size_t num_tokens) const;
  virtual CacheBlockCapacity capacity_snapshot() const;

  // Read logical demand without reserving, evicting or changing sequence state.
  // Window leaves use this only for their flat append and logical coverage;
  // their sparse restoration and reclamation remain window-specific.
  HistoryGrowthPlan plan_history_growth(const KVCacheState& kv_state,
                                        size_t num_tokens) const;

  // Reserve physical resources without changing sequence blocks or cursors.
  // Cache eviction and hash memoization may occur while reserving resources.
  virtual std::optional<CacheGrowthReservation> reserve_for_sequence(
      Sequence* seq,
      const KVCacheState& kv_state,
      size_t num_tokens) = 0;

  // Apply leaf-specific state changes after every partition has reserved its
  // resources. This must not acquire additional physical blocks.
  virtual void commit_for_sequence(Sequence* /*seq*/,
                                   KVCacheState& /*kv_state*/,
                                   const CacheGrowthReservation& /*reserved*/) {
  }

  // Immediate-use adapter for standalone callers. Returned blocks remain owned
  // by the caller, which mounts them in its chosen KVCacheState.
  std::optional<std::vector<Block>> allocate_for_sequence(
      Sequence* seq,
      KVCacheState& kv_state,
      size_t num_tokens);

  virtual bool allocate_for_prefetch(Sequence* /*seq*/, size_t /*num_tokens*/) {
    return false;
  }

  // Finalize a Store prefetch on the Host tier. The leaf owns the physical
  // block accounting and prefix-cache insertion policy for its block type;
  // `max_hit_tokens` is the common gate-derived logical boundary.
  virtual void trim_prefetch_blocks(Sequence& /*seq*/,
                                    size_t /*max_hit_tokens*/) {}

  // Sliding-window hook: release leading blocks that have slid out of the
  // window. The composite calls this on every leaf after a successful commit;
  // Non-SWA leaves keep the empty default (no-op).
  virtual void release_out_of_window(Sequence* /*seq*/,
                                     KVCacheState& /*kv_state*/) {}

  // Post-construction init hook: only the virtual memory leaf needs it (KV
  // tensors must be created on the worker before VMM physical pages can be
  // mapped to reserve the padding block). Empty base default; the composite
  // fans it out to every leaf, so non-virtual memory leaves are a no-op. This
  // keeps the out-of-band timing free of any dynamic_cast through the
  // composite.
  virtual void reserve_virtual_memory_padding_blocks() {}

 protected:
  // the options for the block manager
  Options options_;
};

}  // namespace xllm
