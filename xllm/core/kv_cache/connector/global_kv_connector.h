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
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/kv_cache/transfer/kv_store_backend.h"

namespace xllm {

class Request;
class ThreadPool;

class GlobalKVConnector final : public KVConnector {
 public:
  GlobalKVConnector(SchedulerTaskQueue& scheduler_tasks,
                    std::shared_ptr<KVTransferCoordinatorBase> workers);
  ~GlobalKVConnector() override;

  class ReadOption final : public TransferOption {
   public:
    ReadOption(int32_t rank,
               std::shared_ptr<Request> request,
               std::unique_ptr<HostKVConnector::StoreReservation> dest)
        : rank(rank), request(std::move(request)), dest(std::move(dest)) {}
    int32_t rank;
    std::shared_ptr<Request> request;
    std::unique_ptr<HostKVConnector::StoreReservation> dest;
  };

  struct SnapshotOption final : TransferOption {
    SnapshotOption(int32_t rank,
                   std::vector<Block> pages,
                   std::vector<BlockType> types)
        : dp_rank(rank), blocks(std::move(pages)), types(std::move(types)) {}
    ~SnapshotOption() override { Block::release(std::move(blocks)); }
    int32_t dp_rank;
    std::vector<Block> blocks;
    std::vector<BlockType> types;
  };

  using KeyPrefixes = std::map<BlockType, std::set<std::string>>;
  void initialize_store_lookup(std::unique_ptr<KVStoreMetadata> metadata,
                               std::vector<KeyPrefixes> layouts,
                               uint32_t timeout_ms);
  using LookupResult = folly::Expected<StoragePrefetchRequest, std::string>;
  using LookupDone = std::function<void(LookupResult)>;
  using KVConnector::lookup_prefix;
  void lookup_prefix(uint32_t dp_rank,
                     std::shared_ptr<const HostKVConnector::StoreProbe> probe,
                     PrefetchResult::StopPredicate stop_requested,
                     LookupDone done);
  BuildResult build_transfer_plan(TransferOption&& option) override;
  void shutdown();

 private:
  friend class GlobalKVConnectorTestPeer;
  LookupResult match_store_prefix(
      uint32_t dp_rank,
      const HostKVConnector::StoreProbe& probe) const;
  class ReadPlan;
  class WritePlan;
  std::shared_ptr<KVTransferCoordinatorBase> workers_;
  std::unique_ptr<KVStoreMetadata> metadata_;
  std::vector<KeyPrefixes> layouts_;
  uint32_t lookup_timeout_ms_ = 0;
  std::unique_ptr<ThreadPool> lookup_thread_;
  KVTransferTracker lookups_;
  std::atomic<bool> stopping_{false};
};

}  // namespace xllm
