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

#include <folly/Function.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/connector/kv_cache_lookup_executor.h"
#include "core/kv_cache/connector/kv_connector.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"

namespace xllm {

class GlobalKVConnector final : public KVConnector {
 public:
  GlobalKVConnector(SchedulerTaskQueue& scheduler_tasks,
                    std::shared_ptr<KVTransferCoordinatorBase> workers);
  ~GlobalKVConnector() override;

  class ReadOption final : public TransferOption {
   public:
    using OnRead = folly::Function<void(const PrefetchSummary&, bool) const>;

    ReadOption(int32_t rank,
               std::shared_ptr<const StoragePrefetchRequest> transfers,
               PrefetchResult::StopPredicate stop_requested,
               std::unique_ptr<StoreReadLease> lease,
               KVCacheLookupExecutor executor,
               OnRead on_read)
        : rank(rank),
          transfers(std::move(transfers)),
          stop_requested(std::move(stop_requested)),
          lease(std::move(lease)),
          executor(std::move(executor)),
          on_read(std::move(on_read)) {}

    int32_t rank;
    std::shared_ptr<const StoragePrefetchRequest> transfers;
    PrefetchResult::StopPredicate stop_requested;
    std::unique_ptr<StoreReadLease> lease;
    KVCacheLookupExecutor executor;
    OnRead on_read;
  };

  class SnapshotOption final : public TransferOption {
   public:
    SnapshotOption(int32_t rank,
                   std::vector<Block> pages,
                   std::vector<BlockTransferInfo> mappings)
        : dp_rank(rank),
          blocks(std::move(pages)),
          mappings(std::move(mappings)) {}
    ~SnapshotOption() override { Block::release(std::move(blocks)); }
    int32_t dp_rank;
    std::vector<Block> blocks;
    std::vector<BlockTransferInfo> mappings;
  };

  void configure_lookup(KVStoreLookupConfig config);
  KVStoreMetadata::LookupFuture match_store_prefix(
      uint32_t dp_rank,
      const StoragePrefetchRequest& keys,
      size_t required_tail_units,
      StoreLookupContext::Clock::time_point start,
      PrefetchResult::StopPredicate stop_requested) const;
  BuildResult build_transfer_plan(TransferOption&& option) override;
  void wait_for_io();

 private:
  class ReadPlan;
  class WritePlan;
  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  std::unique_ptr<KVStoreMetadata> metadata_;
  uint32_t lookup_timeout_ms_ = 0;
};

}  // namespace xllm
