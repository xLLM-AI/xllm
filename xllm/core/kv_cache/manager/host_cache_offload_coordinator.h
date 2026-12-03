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

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include "core/kv_cache/manager/composite_block_manager.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "util/blockingconcurrentqueue.h"

namespace xllm {

struct OffloadBlockPair {
  Block src;
  Block dst;
  BlockType block_type = BlockType::KV;
};

// Coordinates Host offloads without retaining requests or sequences. Physical
// copies report completion; the scheduler publishes Host contents when
// draining.
class HostCacheOffloadCoordinator final {
 public:
  HostCacheOffloadCoordinator(
      const std::vector<std::unique_ptr<CompositeBlockManager>>& host_managers,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);
  ~HostCacheOffloadCoordinator();

  void collect(Sequence* sequence);
  void dispatch();
  bool has_pending() const;
  void set_completion_callback(
      KVCacheManager::PrefetchCompletionCallback callback);
  void drain_completions();

 private:
  using OffloadBlockPairQueue =
      moodycamel::BlockingConcurrentQueue<std::shared_ptr<OffloadBlockPair>>;

  struct OffloadCompletion {
    int32_t dp_rank;
    bool success;
    std::vector<Block> host_blocks;
    std::vector<BlockType> block_types;
    std::shared_ptr<KVCacheBlockLease> lease;
  };

  friend class HierarchyPoolTestPeer;
  // Borrowed pools outlive completion publication and all resource leases.
  const std::vector<std::unique_ptr<CompositeBlockManager>>& host_managers_;
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  std::vector<OffloadBlockPairQueue> pending_;
  mutable std::mutex completion_mutex_;
  KVCacheManager::PrefetchCompletionCallback completion_callback_;
  std::deque<OffloadCompletion> completions_;
  KVTransferTracker transfers_;
};

}  // namespace xllm
