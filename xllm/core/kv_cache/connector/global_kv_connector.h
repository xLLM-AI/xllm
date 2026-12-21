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

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/kv_cache/connector/kv_cache_lookup_executor.h"
#include "core/kv_cache/transfer/kv_store_backend.h"

namespace xllm {

class Request;

class GlobalKVConnector final : public KVConnector {
 public:
  GlobalKVConnector(SchedulerTaskQueue& scheduler_tasks,
                    std::shared_ptr<KVTransferCoordinatorBase> workers);
  ~GlobalKVConnector() override;

  class ReadOption final : public TransferOption {
   public:
    ReadOption(int32_t rank,
               std::shared_ptr<Request> request,
               std::unique_ptr<HostKVConnector::StoreReservation> dest,
               std::unique_ptr<StoreReadLease> lease,
               KVCacheLookupExecutor executor)
        : rank(rank),
          request(std::move(request)),
          dest(std::move(dest)),
          lease(std::move(lease)),
          executor(std::move(executor)) {}
    int32_t rank;
    std::shared_ptr<Request> request;
    std::unique_ptr<HostKVConnector::StoreReservation> dest;
    std::unique_ptr<StoreReadLease> lease;
    KVCacheLookupExecutor executor;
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
      const HostKVConnector::StoreProbe& probe,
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
  std::atomic<bool> stopping_{false};
};

}  // namespace xllm
