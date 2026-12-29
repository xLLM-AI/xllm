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

#include <functional>
#include <map>
#include <memory>
#include <stop_token>

#include "core/common/types.h"
#include "core/kv_cache/connector/kv_cache_lookup_executor.h"
#include "core/kv_cache/layout/cache_partition.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"

namespace xllm {

class BatchGroup;
class GlobalKVConnector;
class HostKVConnector;
class SchedulerTaskQueue;
class PrefillRestoreBatch;
class PrefillRestoreSources;
class Request;
class Sequence;

// Owns and operates the optional cache tiers above HBM.
class HierarchyCacheConnector final {
 public:
  using DoneCallback = std::function<void(std::shared_ptr<Request>, Status)>;

  HierarchyCacheConnector(SchedulerTaskQueue& scheduler_tasks,
                          std::unique_ptr<HostKVConnector> host,
                          std::unique_ptr<GlobalKVConnector> global);
  ~HierarchyCacheConnector();

  void configure_store(KVStoreLookupConfig config);
  bool has_store() const { return global_ != nullptr; }
  void prefetch(std::shared_ptr<Request> request,
                DoneCallback done,
                const KVCacheLookupExecutor& execute_lookup);
  void bind_batch(BatchGroup* batches);
  bool submit_restore(Sequence& sequence);
  bool is_restoring(Sequence* sequence) const;
  bool needs_match(Sequence* sequence) const;
  void match_prefix(Sequence& sequence);
  HostCacheRestorePoint select_restore(
      Sequence* sequence,
      size_t max_copy_units,
      const PrefillRestoreSources* sources) const;
  void trim_restore(Sequence* sequence, const HostCacheRestorePoint& selected);
  void release_match(Sequence* sequence);
  void prepare_restore(
      Sequence* sequence,
      size_t num_tokens,
      size_t restore_tokens,
      const std::map<CachePartitionId, size_t>& previous_device_cached_blocks,
      PrefillRestoreBatch* batch);
  // Cancel a pending restore or save the sequence's computed KV.
  void release_sequence(Sequence* sequence,
                        const std::function<void()>& publish_device = {});
  bool has_pending_hbm_release() const;
  void shutdown();

 private:
  friend class CacheTierTestPeer;
  SchedulerTaskQueue& scheduler_tasks_;
  // Global transfers retire before the Host pages backing their reservations.
  std::unique_ptr<HostKVConnector> host_;
  std::unique_ptr<GlobalKVConnector> global_;
  size_t pending_lookups_ = 0;
  std::stop_source shutdown_;
};

}  // namespace xllm
