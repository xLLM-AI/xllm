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
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"

namespace xllm {

class Request;

// Loads reusable prefixes from a remote shared cache into the Host cache.
// Completion commits the accepted prefix on the scheduler thread; the Host
// cache outlives this loader and its quarantined destinations.
class RemotePrefixLoader final {
 public:
  using DoneCallback = std::function<void(std::shared_ptr<Request>)>;
  using CompletionCallback = std::function<void()>;

  RemotePrefixLoader(
      HostKVConnector& host_cache,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);
  ~RemotePrefixLoader();

  // The manager assigns every sequence's DP rank before calling prefetch.
  void prefetch(std::shared_ptr<Request> request, DoneCallback done);
  void set_completion_callback(CompletionCallback callback);
  void drain_completions();
  void shutdown();

 private:
  struct PrefetchOperation {
    std::shared_ptr<Request> request;
    Sequence* sequence;
    size_t base_tokens;
    size_t unit_size;
    size_t unit_count;
    std::shared_ptr<KVCacheBlockLease> lease;
    std::function<void()> finish_sequence;
  };

  struct PrefetchCompletion {
    PrefetchOperation operation;
    PrefetchSummary summary;
    bool workers_quiescent;
  };

  void complete(PrefetchCompletion completion);
  void quarantine(PrefetchOperation& operation);

  HostKVConnector& host_cache_;
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  // Unknown remote writes keep their destinations reserved until teardown and
  // disable subsequent Store reads on the affected DP rank.
  std::vector<std::shared_ptr<KVCacheBlockLease>> quarantined_leases_;
  std::vector<bool> prefetch_disabled_;
  std::atomic<bool> stopping_{false};
  std::mutex completion_mutex_;
  CompletionCallback completion_callback_;
  std::deque<PrefetchCompletion> completions_;
  KVTransferTracker transfers_;
};

}  // namespace xllm
