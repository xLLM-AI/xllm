/* Copyright 2026 The xLLM Authors.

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

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/kv_cache/manager/composite_block_manager.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"

namespace xllm {

// Owns Host restore selection, copy registration and publication. The caller
// assigns the sequence's DP rank. Only drain_completions mutates sequence state
// after asynchronous submission; worker callbacks enqueue physical results.
class HostCacheRestoreCoordinator final {
 public:
  HostCacheRestoreCoordinator(
      const std::vector<std::unique_ptr<CompositeBlockManager>>&
          device_managers,
      const std::vector<std::unique_ptr<CompositeBlockManager>>& host_managers,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);

  bool needs_probe(Sequence* sequence) const;
  void allocate_shared(Sequence* sequence);
  HostCacheRestorePoint select_restore(Sequence* sequence,
                                       size_t max_copy_units) const;
  void trim(Sequence* sequence, const HostCacheRestorePoint& selected_restore);
  bool allocate(Sequence* sequence, size_t num_tokens);

  bool is_restoring(Sequence* sequence) const;
  // Withdraw publication on cancellation; dispatched copies retain their lease.
  bool cancel(Sequence* sequence);
  bool has_pending() const;
  void dispatch(BatchGroup& batches);
  void set_completion_callback(
      KVCacheManager::PrefetchCompletionCallback callback);
  void drain_completions();

 private:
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
  static void release_host_match(Sequence* sequence);
  void dispatch(int32_t dp_rank, uint64_t batch_id);
  void complete_restore(const RestoreCompletion& completion);

  // Borrowed pools outlive this component and its retained transfer leases.
  const std::vector<std::unique_ptr<CompositeBlockManager>>& device_managers_;
  const std::vector<std::unique_ptr<CompositeBlockManager>>& host_managers_;
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  std::vector<std::vector<PendingLoadTransfer>> pending_loads_;
  std::vector<std::weak_ptr<KVCacheBlockLease>> host_restore_leases_;
  std::unordered_map<Sequence*, std::weak_ptr<KVCacheBlockLease>>
      restoring_sequences_;
  std::vector<std::unordered_map<uint64_t, std::vector<RestoringSequence>>>
      inflight_restores_;

  std::mutex completion_mutex_;
  KVCacheManager::PrefetchCompletionCallback completion_callback_;
  std::deque<RestoreCompletion> completions_;
  // Wait before destroying callback targets, retained aliases or borrowed
  // pools.
  KVTransferTracker transfers_;
};

}  // namespace xllm
