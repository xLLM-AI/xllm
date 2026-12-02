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

#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "core/kv_cache/manager/block_manager_pool.h"
#include "core/kv_cache/manager/composite_block_manager.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "util/blockingconcurrentqueue.h"
#include "util/timer.h"

namespace xllm {

// OffloadBlockPair carries the src/dst blocks (device + host) plus the block
// type so the completion callback can publish success to the correct Host leaf.
struct OffloadBlockPair {
  Block src;
  Block dst;
  BlockType block_type = BlockType::KV;
};

class HierarchyBlockManagerPool : public BlockManagerPool {
 public:
  using OffloadBlockPairQueue =
      moodycamel::BlockingConcurrentQueue<std::shared_ptr<OffloadBlockPair>>;

  explicit HierarchyBlockManagerPool(
      const BlockManagerPool::Options& options,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
      int32_t dp_size = 1,
      VmmKVPageAllocator* page_allocator = nullptr,
      std::optional<PagedCachePartition> paged_partition = std::nullopt,
      std::optional<RecurrentCachePartition> recurrent_partition =
          std::nullopt);
  ~HierarchyBlockManagerPool() override;

  bool allocate(Sequence* sequence, size_t num_tokens) override;

  void allocate_shared(Sequence* sequence) override;
  bool needs_shared_reprobe(Sequence* sequence) const override {
    return should_probe_prefix_cache(sequence);
  }
  bool supports_host_cache_restore() const override { return true; }
  bool has_pending_async_block_release() const override;
  HostCacheRestorePoint select_host_cache_restore(
      Sequence* sequence,
      size_t max_copy_units) override;
  void trim_host_cache(Sequence* sequence,
                       const HostCacheRestorePoint& selected_restore) override;

  void deallocate(Sequence* sequence) override;
  void deallocate_without_cache(Sequence* sequence) override;
  void publish_prefix(Sequence* sequence) override;
  void publish_prefix(Sequence* sequence, size_t num_tokens) override;

  void transfer_blocks(BatchGroup& batches) override;
  void transfer_blocks() override;

  bool has_storage_prefetch() const override {
    return options_.enable_kvcache_store();
  }
  void prefetch_from_storage(std::shared_ptr<Request> request,
                             PrefetchDoneCallback done) override;
  void set_prefetch_completion_callback(
      PrefetchCompletionCallback callback) override;
  void drain_prefetch_completions() override;

 private:
  void deallocate_sequence(Sequence* sequence, bool cache_prefix);
  struct PendingLoadTransfer {
    Sequence* sequence;
    size_t restore_tokens;
    BlockTransferInfo transfer_info;
  };

  struct RestoringSequence {
    Sequence* sequence;
    size_t restore_tokens;
    std::shared_ptr<KVCacheBlockLease> lease;
  };

  struct RestoreCompletion {
    int32_t dp_rank;
    uint64_t batch_id;
    bool success;
  };

  friend class HierarchyPoolTestPeer;
  void release_host_match(Sequence* sequence);
  void quarantine_prefetch(Sequence* sequence, int32_t dp_rank);
  void collect_offload_pairs(Sequence* sequence);
  bool should_probe_prefix_cache(Sequence* sequence) const;
  void transfer_offload_blocks();
  void transfer_load_blocks(int32_t dp_rank, uint64_t batch_id);
  void complete_restore(const RestoreCompletion& completion);

 private:
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  // Per-DP Host block managers discovered from the device prefix-cache leaves.
  std::vector<std::unique_ptr<CompositeBlockManager>> host_block_managers_;

  // An interrupted stream cannot certify remote-write completion. Keep those
  // block ids reserved until pool destruction and stop further storage reads
  // on the affected DP. Declared after the managers so blocks release first.
  std::vector<Block> quarantined_prefetch_blocks_;
  std::vector<bool> storage_prefetch_disabled_;

  // Per-DP H2D descriptions waiting to be registered with workers. Blocks stay
  // pinned by the sequence and then its batch's restore lease. The scheduler
  // owns restore registration, cancellation and publication; completion threads
  // only enqueue events under prefetch_completion_mutex_.
  std::vector<std::vector<PendingLoadTransfer>> load_block_transfer_infos_;
  std::vector<std::weak_ptr<KVCacheBlockLease>> host_restore_leases_;
  std::unordered_map<Sequence*, std::weak_ptr<KVCacheBlockLease>>
      restoring_sequences_;
  std::vector<std::unordered_map<uint64_t, std::vector<RestoringSequence>>>
      inflight_restores_;
  std::vector<OffloadBlockPairQueue> offload_block_pair_queues_;

  // Guards the destruction-time invariant for asynchronous prefetch callbacks.
  std::atomic<size_t> prefetching_requests_{0};

  std::mutex prefetch_completion_mutex_;
  PrefetchCompletionCallback prefetch_completion_callback_;
  std::deque<std::function<void()>> prefetch_completions_;
  std::deque<RestoreCompletion> restore_completions_;

  // Declared last so destruction waits for callbacks before any manager or
  // block storage captured by those callbacks is released.
  KVTransferTracker offload_transfers_;
  KVTransferTracker restore_transfers_;
};

}  // namespace xllm
