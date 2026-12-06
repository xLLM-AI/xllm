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

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/disaggregation/pd_connector.h"
#include "core/disaggregation/pd_service.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "disagg_pd.pb.h"
#include "distributed_runtime/xservice_client.h"
#include "framework/request/request.h"
#include "framework/tokenizer/tokenizer.h"
#include "scheduler/continuous_scheduler.h"
#include "util/blockingconcurrentqueue.h"
#include "util/threadpool.h"

namespace xllm {

class KVTransferCoordinator;

inline constexpr int32_t kDecodeAddNewInvalidRequestStatusCode = 400;
inline constexpr int32_t kDecodeAddNewPromptTooLongStatusCode = 413;

bool is_permanent_rejection(int32_t status_code);

class PDScheduler : public ContinuousScheduler<> {
 public:
  // Skips dispatch and RPC startup. Unit tests construct through this so they
  // do not block in initialize_rpc_server.
  struct SkipRuntimeStart {};

  template <typename TargetEngine>
    requires requires(TargetEngine* engine, BatchGroup& batch) {
      static_cast<Engine*>(engine);
      { engine->step(batch) } -> std::same_as<ForwardOutput>;
      {
        engine->collect_step_outputs(batch)
      } -> std::same_as<std::vector<RawForwardOutput>>;
    }
  PDScheduler(
      TargetEngine* engine,
      const Options& options,
      std::shared_ptr<DistributedWorkerManager> distributed_worker_manager,
      std::shared_ptr<ModelResidencyCoordinator> model_residency_coordinator =
          nullptr,
      std::shared_ptr<KVTransferCoordinator> kv_transfer_coordinator = nullptr,
      PDServiceOptions response_options = {})
      : PDScheduler(engine,
                    options,
                    SkipRuntimeStart{},
                    std::move(distributed_worker_manager),
                    std::move(model_residency_coordinator),
                    kv_transfer_coordinator) {
    CHECK(kv_transfer_coordinator != nullptr)
        << "Disaggregated PD requires a KV cache transfer coordinator.";
    CHECK(distributed_worker_manager_ != nullptr)
        << "Disaggregated PD requires a distributed worker manager.";

    dispatch_thread_ =
        std::make_unique<std::thread>(&PDScheduler::dispatch_requests, this);
    server_name_.append(std::to_string(options_.server_idx()));
    rpc_server_thread_ = std::make_unique<std::thread>(
        [this, response_options = std::move(response_options)]() mutable {
          start_rpc_server(std::move(response_options));
        });
    initialize_rpc_server(server_name_);
    register_instance_info(server_name_);
    if (!options_.disable_ttft_profiling() &&
        options_.instance_role().value() == InstanceRole::MIX) {
      profile_ttft();
      profile_tpot();
    }
  }

  ~PDScheduler() override;

  uint32_t get_waiting_requests_num() const override {
    return prefill_queue_->size() + num_prefetching_requests();
  };

  void step(const absl::Duration& timeout) override;

  // prefill-1: for prefill send new request to decode
  void dispatch_requests();
  // prefill-2: for prefill send first token to decode
  void prefill_send_first_generation();

  // decode-2: for decode receive first token from prefill
  bool decode_recv_first_generation(
      const std::string& req_id,
      const std::string& reservation_id,
      int64_t token_id,
      bool has_logprob,
      float logprob,
      double time_to_first_token_latency_seconds,
      double upstream_elapsed_seconds,
      std::vector<int64_t> top_tokens,
      std::vector<float> top_logprobs,
      const std::string& kv_cache_transfer_mode,
      std::vector<uint64_t> src_cluster_ids,
      std::vector<std::string> src_addrs,
      std::vector<KVTransferMapping> source_mappings,
      int32_t src_dp_size,
      int32_t src_dp_rank,
      torch::Tensor mtp_bootstrap_embedding = torch::Tensor(),
      int32_t num_cached_tokens = 0,
      int32_t mrope_position_delta = 0);

  // Only consumes a matching waiting reservation, never a running request.
  bool release_reservation(const std::string& req_id,
                           const std::string& reservation_id);

  // RPC and handoff threads retain the request until the scheduler has
  // retired its blocks. Acknowledgement follows the actual release.
  void release_request_blocks(std::shared_ptr<Request> request,
                              bool cache_prefix);

  // decode allocate blocks with prefix cache.
  PDConnector::Allocation reserve_decode_destination(
      const std::shared_ptr<Request>& request);
  bool register_decode_destination(
      std::unique_ptr<PDConnector::Reservation> destination,
      const std::string& peer) {
    return pd_connector_->register_destination(std::move(destination), peer);
  }

  // Classifies a failed allocation as permanently oversized.
  // DSV4 multi-manager and VirtualMemory layouts conservatively return false
  // because their effective token capacity cannot be derived from the flat KV
  // count.
  bool exceeds_decode_capacity(Sequence* sequence) const;

  bool enable_schedule_overlap() const {
    return options_.enable_schedule_overlap();
  }

  void get_latency_metrics(std::vector<int64_t>& ttft,
                           std::vector<int64_t>& tbt) override;

  bool link_instance(const std::string& instance_name,
                     const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& addrs,
                     const std::vector<uint16_t>& ports,
                     const int32_t dp_size,
                     const int32_t src_kv_split_size);

  bool unlink_instance(const std::string& instance_name,
                       const std::vector<uint64_t>& cluster_ids,
                       const std::vector<std::string>& addrs,
                       const std::vector<uint16_t>& ports,
                       const int32_t dp_size,
                       const int32_t src_kv_split_size);

 protected:
  template <typename TargetEngine>
    requires requires(TargetEngine* engine, BatchGroup& batch) {
      static_cast<Engine*>(engine);
      { engine->step(batch) } -> std::same_as<ForwardOutput>;
      {
        engine->collect_step_outputs(batch)
      } -> std::same_as<std::vector<RawForwardOutput>>;
    }
  PDScheduler(
      TargetEngine* engine,
      const Options& options,
      SkipRuntimeStart,
      std::shared_ptr<DistributedWorkerManager> distributed_worker_manager =
          nullptr,
      std::shared_ptr<ModelResidencyCoordinator> model_residency_coordinator =
          nullptr,
      std::shared_ptr<KVTransferCoordinator> kv_transfer_coordinator = nullptr)
      : ContinuousScheduler<>(engine,
                              options,
                              std::move(model_residency_coordinator),
                              std::move(distributed_worker_manager)),
        pd_connector_(PDConnector::create(*scheduler_tasks_,
                                          kv_cache_manager_,
                                          std::move(kv_transfer_coordinator))),
        server_name_("PDServer") {
    if (!options_.instance_role().has_value()) {
      LOG(FATAL) << "Instance type is not set in disagg pd mode.";
    }
  }

  BatchGroup prepare_batch() override;
  void release_failed_request(const std::shared_ptr<Request>& request) override;

  void do_permanent_rejection(const std::shared_ptr<Request>& request,
                              int32_t status_code);

  size_t num_queued_requests() const override;
  bool enqueue_ready_request(std::shared_ptr<Request> request) override;
  bool enqueue_dispatched_request(std::shared_ptr<Request> request);
  void release_dispatch_admission();

  // Pre-execute prefill requests of different lengths at startup and obtain the
  // corresponding TTFT for calculating the estimated TTFT of requests.
  void profile_ttft();

  void profile_tpot();

  void restore_disaggregated_latency(Request* request,
                                     double time_to_first_token_latency_seconds,
                                     double upstream_elapsed_seconds);

  void start_rpc_server(PDServiceOptions response_options);

  // Initialize RPC server and xservice client
  // This method waits for the RPC server to be initialized and sets up the
  // xservice client connection.
  void initialize_rpc_server(const std::string& server_name);

  // Register instance information including name, RPC address, type, and cache
  // info
  void register_instance_info(const std::string& server_name);

  std::unique_ptr<PDConnector> pd_connector_;

  // rpc server for prefill/decode instance
  std::unique_ptr<std::thread> rpc_server_thread_;

  // for prefill, dispatch request to Decode instance
  std::unique_ptr<std::thread> dispatch_thread_;

  moodycamel::BlockingConcurrentQueue<std::shared_ptr<Request>>
      prefill_request_queue_;
  moodycamel::BlockingConcurrentQueue<std::shared_ptr<Request>>
      prefill_request_queue_offline_;

  // Includes both dispatch queues, retries and the in-flight allocation RPC.
  // Guarded by request_admission_mutex_ through the transfer to
  // request_queue_.
  size_t pending_dispatch_requests_ = 0;

  // use threadpool to handle prefill-completed request
  ThreadPool prefill_threadpool_{/*num_threads=*/1,
                                 /*cpu_binding=*/false,
                                 /*pool_name=*/"PDScheduler.prefill"};

  // Lock for multi-threaded read-write linked instances
  std::mutex linked_instances_mutex_;
  std::unordered_set<std::string> linked_instance_;

  std::string server_name_;
};

}  // namespace xllm
