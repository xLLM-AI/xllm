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

#include <brpc/channel.h>

#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/disaggregation/cancelled_pd_reservations.h"
#include "core/disaggregation/pd_connector.h"
#include "core/kv_cache/connector/kv_connector.h"
#include "core/util/threadpool.h"
#include "disagg_pd.pb.h"

namespace xllm {

class Batch;
class KVCacheManager;
class KVTransferCoordinator;
class PDCacheTransfer;
class Request;

class DisaggPDConnector final : public PDConnector, private KVConnector {
 public:
  DisaggPDConnector(SchedulerTaskQueue& scheduler_tasks,
                    KVCacheManager* cache,
                    std::shared_ptr<KVTransferCoordinator> transport,
                    std::string transfer_mode);

  folly::Expected<int32_t, Status> reserve_decode(
      Request& request,
      const InstanceInfo& prefill,
      const InstanceInfo& decode) override;
  PDConnector::Allocation reserve_destination(
      const std::shared_ptr<Request>& request) override;
  void bind_batch(BatchGroup& batches, uint32_t kv_split_size) override;
  Status send_first_generation(Request& request,
                               const InstanceInfo& prefill,
                               bool include_linear,
                               bool requires_eagle_draft_input) override;
  bool complete_receive(Request& request,
                        std::optional<PDPullSource>&& pull_source) override;
  void release_remote(Request& request) override;
  std::shared_ptr<Request> claim(const std::string& id,
                                 const std::string& reservation) override;
  std::shared_ptr<Request> cancel(const std::string& id,
                                  const std::string& reservation) override;
  std::vector<std::shared_ptr<Request>> detach(
      const std::string& peer) override;
  std::future<void> retire(std::shared_ptr<Request> request,
                           bool cache_prefix) override;
  void finish_transfers() override { wait_for_transfers(); }

 private:
  struct PushOption final : TransferOption {
    PushOption(uint32_t rank, Batch& batch, uint32_t split)
        : dp_rank(rank), batch(batch), kv_split_size(split) {}
    uint32_t dp_rank;
    Batch& batch;
    uint32_t kv_split_size;
  };
  BuildResult build_transfer_plan(TransferOption&& option) override;
  class DecodeReservation;
  class PushPlan;
  class Waiting final {
   public:
    Waiting(std::shared_ptr<Request>&& request, const std::string& peer)
        : request_(std::move(request)), peer_(peer) {}

    std::shared_ptr<Request> request_;
    std::string peer_;
  };
  proto::DisaggPDService_Stub* channel_for(const std::string& address);
  std::shared_ptr<Request> take_locked(const std::string& id,
                                       const std::string& reservation);

  const std::string transfer_mode_;
  KVCacheManager* cache_;
  std::shared_ptr<KVTransferCoordinator> transport_;
  std::mutex channels_mutex_;
  std::unordered_map<std::string, std::unique_ptr<proto::DisaggPDService_Stub>>
      channels_;
  std::mutex reservations_mutex_;
  std::unordered_map<std::string, Waiting> waiting_;
  CancelledPDReservations cancelled_;
  // Release retries must not delay FirstGeneration or local KV reclamation.
  ThreadPool release_thread_{/*num_threads=*/1,
                             /*cpu_binding=*/false,
                             /*pool_name=*/"PDConnector.release"};
};

}  // namespace xllm
