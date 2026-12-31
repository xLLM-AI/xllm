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
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/connector/kv_cache_lookup_executor.h"
#include "core/kv_cache/connector/kv_connector.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"

namespace xllm {

class GlobalKVConnector final : private KVConnector {
 public:
  GlobalKVConnector(SchedulerTaskQueue& scheduler_tasks,
                    std::shared_ptr<KVTransferCoordinatorBase> workers);
  ~GlobalKVConnector() override;

  struct StoreRead {
    std::shared_ptr<const StoragePrefetchRequest> transfers;
    PrefetchResult::StopPredicate stop_requested;
    std::unique_ptr<StoreReadLease> lease;
    KVCacheLookupExecutor executor;
    folly::Function<void(const PrefetchSummary&, bool) const> on_read;
  };

  void configure_lookup(KVStoreLookupConfig config);
  KVStoreMetadata::LookupFuture match_store_prefix(
      uint32_t dp_rank,
      const StoragePrefetchRequest& keys,
      size_t required_tail_units,
      StoreLookupContext::Clock::time_point start,
      PrefetchResult::StopPredicate stop_requested) const;
  Status submit_read(uint32_t dp_rank, StoreRead read);
  Status write_snapshot(uint32_t dp_rank,
                        std::vector<Block> blocks,
                        std::vector<BlockTransferInfo> mappings);
  void wait_for_io();

 private:
  class ReadPlan;
  class WritePlan;
  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  std::unique_ptr<KVStoreMetadata> metadata_;
  uint32_t lookup_timeout_ms_ = 0;
};

}  // namespace xllm
