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

#include "core/disaggregation/pd_scheduler.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/server.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <queue>
#include <vector>

#include "common/macros.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/pd_topology_guard.h"
#include "core/util/scope_guard.h"
#include "core/util/tensor_codec.h"
#include "disagg_pd.pb.h"
#include "distributed_runtime/engine.h"
#include "distributed_runtime/xservice_client.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/request/sequence.h"
#include "scheduler/continuous_scheduler.h"
#include "server/xllm_server_registry.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

using RequestPtr = std::shared_ptr<Request>;

constexpr int32_t kDecodeAllocationRetryBackoffMs = 10;

// Returns true when |a| has lower scheduling priority than |b| (i.e. |a|
// should be dispatched after |b|).  std::priority_queue is a max-heap, so the
// comparator that returns true for "lower priority" places the highest-priority
// request on top.  Ordering mirrors the original
// wait_dequeue_timed(online) / try_dequeue(offline) loop:
//   1. online requests always come before offline ones, and
//   2. within each group the earliest created_time wins.
class RequestPriorityComparator final {
 public:
  bool operator()(const RequestPtr& a, const RequestPtr& b) const {
    const bool a_online = !a->offline();
    const bool b_online = !b->offline();
    if (a_online != b_online) {
      return !a_online;
    }
    return a->created_time() > b->created_time();
  }
};

using PendingQueue = std::priority_queue<RequestPtr,
                                         std::vector<RequestPtr>,
                                         RequestPriorityComparator>;

// ConcurrentQueue is not FIFO across the HTTP handling threads. Drain what is
// currently queued so dispatch can restore created_time order.
void drain_dispatch_queue(
    moodycamel::BlockingConcurrentQueue<RequestPtr>& queue,
    PendingQueue* pending,
    bool* exit_requested) {
  RequestPtr incoming;
  while (queue.try_dequeue(incoming)) {
    if (incoming == nullptr) {
      *exit_requested = true;
      return;
    }
    pending->push(std::move(incoming));
  }
}

}  // namespace

bool is_permanent_rejection(int32_t status_code) {
  return status_code == kDecodeAddNewInvalidRequestStatusCode ||
         status_code == kDecodeAddNewPromptTooLongStatusCode;
}

PDScheduler::~PDScheduler() {
  if (xservice_client_ != nullptr) {
    xservice_client_->clear_heartbeat_callback(
        heartbeat_callback_registration_);
  }

  // A pending overlap step can hold the last PUSH receipt awaited by the
  // handoff thread. Retire its worker output while the connector still lives.
  drain_pending_forward();
  // The master loop has joined. RPC handlers and the handoff worker may still
  // be waiting for block retirement, so keep consuming their commands while
  // another thread stops the producers. Server::stop itself waits for RPCs.
  auto rpc_server = ServerRegistry::get_instance().try_get_server(server_name_);
  bool producers_stopped = false;
  std::thread stop_producers([this, rpc_server, &producers_stopped] {
    if (rpc_server != nullptr) {
      rpc_server->stop();
    }

    if (rpc_server_thread_ && rpc_server_thread_->joinable()) {
      rpc_server_thread_->join();
    }

    if (dispatch_thread_ && dispatch_thread_->joinable()) {
      CHECK(prefill_request_queue_.enqueue(nullptr));
      dispatch_thread_->join();
    }

    // The FIFO barrier follows every handoff task. All release producers have
    // stopped when it enqueues the terminal command.
    prefill_threadpool_.schedule([this, &producers_stopped] {
      scheduler_tasks_->post(
          [&producers_stopped] { producers_stopped = true; });
    });
  });
  while (!producers_stopped) {
    scheduler_tasks_->wait_for_work();
    scheduler_tasks_->run_ready();
  }
  stop_producers.join();
  pd_connector_.finish_transfers();
  scheduler_tasks_->run_ready();

  if (rpc_server != nullptr) {
    ServerRegistry::get_instance().unregister_server(server_name_);
  }
}

void PDScheduler::initialize_rpc_server(const std::string& server_name) {
  // wait rpc server initialized
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  while (!rpc_server || !rpc_server->has_initialized()) {
    absl::SleepFor(absl::Milliseconds(100));
    rpc_server = ServerRegistry::get_instance().get_server(server_name);
  }
  // connect to master service
  xservice_client_ = XServiceClient::get_instance();
  if (!xservice_client_->initialize_done()) {
    LOG(FATAL) << "XServiceClient not init.";
    return;
  }
  const XServiceClient::HeartbeatCallbackRegistration previous_registration =
      heartbeat_callback_registration_;
  heartbeat_callback_registration_ = xservice_client_->set_heartbeat_callback(
      [this](xllm_service::proto::HeartbeatRequest& request) {
        populate_heartbeat_request(request, true);
      });
  xservice_client_->clear_heartbeat_callback(previous_registration);
}

void PDScheduler::register_instance_info(const std::string& server_name) {
  // register instance info
  instance_info_.name = xservice_client_->get_instance_name();
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  instance_info_.rpc_address = rpc_server->listen_address();
  instance_info_.type = options_.instance_role().value().to_string();
  LOG(INFO) << "Instance info: instance name = " << instance_info_.name
            << ", instance rpc_address = " << instance_info_.rpc_address
            << ", instance type = " << instance_info_.type;

  distributed_worker_manager_->get_cache_info(
      instance_info_.cluster_ids, instance_info_.addrs, instance_info_.ports);
  instance_info_.dp_size = options_.dp_size();

  // Get total physical pages per worker (for etcd registration)
#if defined(USE_NPU)
  if (kv_cache_manager_->uses_virtual_memory()) {
    auto& memory_coordinator = DistributedVmmCoordinator::get_instance();
    if (memory_coordinator.is_initialized()) {
      instance_info_.total_phy_pages =
          memory_coordinator.get_num_total_phy_pages();
    }
  }
#endif
}

void PDScheduler::profile_ttft() {
  LOG(INFO) << "Start profiling TTFT.";
  // get the maximum prefill token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  // warm up
  profile_manager_->run_request(max_context_len, 0);

  // get TTFT starting from max_context_len
  for (int32_t token_length = max_context_len; token_length > 1;
       token_length *= 0.9) {
    double latency = profile_manager_->run_request(token_length, 0);
    instance_info_.ttft_profiling_data.emplace_back(
        std::make_pair(token_length, latency));
  }
}

void PDScheduler::profile_tpot() {
  LOG(INFO) << "Start profiling TPOT.";
  // get the maximum token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  const size_t resource_capacity = kv_cache_manager_->admission_capacity(0);
  int32_t block_size = kv_cache_manager_->block_size();
  int32_t max_seqs_per_batch = options_.max_seqs_per_batch();
  const size_t request_units = kv_cache_manager_->sequence_resource_units(
      (max_context_len / block_size + 1) * block_size);
  int32_t max_batch_size = resource_capacity / request_units;

  // warm up
  profile_manager_->run_request(
      max_context_len, max_context_len - 1, max_batch_size);

  // get TPOT starting from max_context_len, dividing the token length by 2 in
  // each loop iteration. Skip small token lengths to speed up profiling.
  for (int32_t token_length = max_context_len; token_length > 64;
       token_length >>= 1) {
    max_batch_size =
        resource_capacity / kv_cache_manager_->sequence_resource_units(
                                (token_length / block_size + 1) * block_size);
    int32_t current_max_batch_size = max_batch_size > max_seqs_per_batch
                                         ? max_seqs_per_batch
                                         : max_batch_size;
    for (int32_t batch_size = current_max_batch_size; batch_size > 0;
         batch_size *= 0.9) {
      double latency = profile_manager_->profile_decode_step_time(
          token_length, batch_size, /*min_context_len=*/64, max_context_len);
      instance_info_.tpot_profiling_data.emplace_back(
          token_length, batch_size, latency);
    }
  }
}

void PDScheduler::start_rpc_server(PDServiceOptions response_options) {
  auto service =
      std::make_unique<PDService>(this, engine_, std::move(response_options));
  const int32_t port = ::xllm::DisaggPDConfig::get_instance().disagg_pd_port();
  auto rpc_server =
      ServerRegistry::get_instance().register_server(server_name_);
  if (!rpc_server->start(std::move(service))) {
    LOG(ERROR) << "Failed to start brpc disagg pd server on port " << port;
    return;
  }
}

BatchGroup PDScheduler::prepare_batch() {
  auto batches = ContinuousSchedulerBase::prepare_batch();
  if (options_.instance_role() == InstanceRole::DECODE ||
      options_.kv_cache_transfer_mode() != "PUSH") {
    return batches;
  }
  for (size_t rank = 0; rank < batches.size(); ++rank) {
    auto& batch = batches[rank];
    auto built = pd_connector_.build_transfer_plan(
        DisaggPDConnector::PushOption(rank, batch, options_.kv_split_size()));
    CHECK(built.hasValue());
    if (!*built) {
      continue;
    }
    const auto status = pd_connector_.submit(std::move(*built));
    CHECK(status.ok()) << status.message();
  }
  return batches;
}

void PDScheduler::step(const absl::Duration& timeout) {
  ContinuousSchedulerBase::step(timeout);
  scheduler_tasks_->run_ready();
  // Send first generation token to decode instance.
  // Always check (not gated on last_step_prefill_) because chunked prefill
  // mode does not set that flag and a chunked prefill may complete at any step.
  // prefill_send_first_generation() internally checks
  // num_generated_tokens() == 1 so spurious calls are harmless.
  if (options_.instance_role() != InstanceRole::DECODE) {
    prefill_send_first_generation();
  }
}

size_t PDScheduler::num_queued_requests() const {
  return ContinuousSchedulerBase::num_queued_requests() +
         pending_dispatch_requests_;
}

bool PDScheduler::enqueue_ready_request(std::shared_ptr<Request> request) {
  const bool offline = request->offline();
  const bool queued =
      offline ? prefill_request_queue_offline_.enqueue(std::move(request))
              : prefill_request_queue_.enqueue(std::move(request));
  if (queued) {
    ++pending_dispatch_requests_;
  }
  return queued;
}

void PDScheduler::release_dispatch_admission() {
  std::lock_guard<std::mutex> lock(request_admission_mutex_);
  CHECK_GT(pending_dispatch_requests_, 0u);
  --pending_dispatch_requests_;
}

bool PDScheduler::enqueue_dispatched_request(std::shared_ptr<Request> request) {
  bool queued = false;
  {
    std::lock_guard<std::mutex> lock(request_admission_mutex_);
    CHECK_GT(pending_dispatch_requests_, 0u);
    queued = ContinuousSchedulerBase::enqueue_ready_request(request);
    --pending_dispatch_requests_;
  }
  if (!queued) {
    release_failed_request(request);
    output_dispatcher_->process_failed_request(
        std::move(request),
        {StatusCode::RESOURCE_EXHAUSTED,
         "Prefill request queue is full after Decode allocation"});
  }
  return queued;
}

// prefill send new request to remote instance
void PDScheduler::dispatch_requests() {
  PendingQueue pending;
  while (true) {
    bool exit_requested = false;
    drain_dispatch_queue(prefill_request_queue_, &pending, &exit_requested);
    if (exit_requested) {
      break;
    }

    if (pending.empty()) {
      const auto timeout = std::chrono::milliseconds(100);
      // Wait for online request until timeout.
      // If timeout, try to get offline request once. If no offline request,
      // continue to wait for online request. This can avoid offline request
      // blocking online request for too long time.
      std::shared_ptr<Request> incoming;
      if (!prefill_request_queue_.wait_dequeue_timed(incoming, timeout)) {
        if (!prefill_request_queue_offline_.try_dequeue(incoming)) {
          continue;
        }
      }
      if (incoming == nullptr) {
        break;
      }
      pending.push(std::move(incoming));
      drain_dispatch_queue(prefill_request_queue_, &pending, &exit_requested);
      if (exit_requested) {
        break;
      }
    }

    std::shared_ptr<Request> request = pending.top();
    pending.pop();
    ScopeGuard release_admission([this] { release_dispatch_admission(); });

    std::string selected_instance = request->state().decode_address;
    if (selected_instance.empty()) {
      output_dispatcher_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "No decode address provided to the prefill instance"});
      continue;
    }
    if (request->source_xservice_addr().empty() ||
        request->service_request_id().empty()) {
      output_dispatcher_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "PD request requires a service address and request ID"});
      continue;
    }

    const InstanceInfo remote_info =
        xservice_client_->get_instance_info(selected_instance);
    if (remote_info.name.empty()) {
      output_dispatcher_->process_failed_request(
          request,
          {StatusCode::UNKNOWN, "failed to fetch remote decode instance info"});
      continue;
    }

    const PdTopoResult topo_result = check_pd_topo(
        instance_info_, remote_info, options_.kv_cache_transfer_mode());
    const bool allow_pd_topo = topo_result.status == PdTopoStatus::ALLOW_HOMO ||
                               topo_result.status == PdTopoStatus::ALLOW_HETERO;
    if (!allow_pd_topo) {
      output_dispatcher_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "decode instance " + selected_instance +
               " is incompatible: " + topo_result.reason});
      continue;
    }
    if (topo_result.status == PdTopoStatus::ALLOW_HETERO && VLOG_IS_ON(1)) {
      const PdTopo local_topo = get_pd_topo(instance_info_);
      const PdTopo remote_topo = get_pd_topo(remote_info);
      VLOG(1) << "Allow hetero pd topo guard: local dp/tp="
              << local_topo.dp_size << "/" << local_topo.tp_size
              << ", remote dp/tp=" << remote_topo.dp_size << "/"
              << remote_topo.tp_size;
    }
    int32_t remote_status = 0;
    Status status = pd_connector_.reserve_decode(
        *request,
        instance_info_,
        remote_info,
        options_.kv_cache_transfer_mode() == "PUSH",
        remote_status);
    if (!status.ok()) {
      release_failed_request(request);
      output_dispatcher_->process_failed_request(request, status);
      continue;
    }
    {
      std::lock_guard lock(linked_instances_mutex_);
      linked_instance_.emplace(selected_instance);
    }
    if (remote_status != 200) {
      if (is_permanent_rejection(remote_status)) {
        LOG(ERROR) << "Decode permanently rejected request, status_code="
                   << remote_status << ", request_id=" << request->request_id()
                   << ", prompt_tokens="
                   << request->state().prompt_tokens.size()
                   << ", selected_instance=" << selected_instance;
        do_permanent_rejection(request, remote_status);
      } else {
        // Keep created_time order: retry from the local pending queue instead
        // of the MPMC queue, which is not FIFO across HTTP threads.
        pending.push(request);
        release_admission.dismiss();
        // Decode cache pressure can last for an entire generation. Avoid
        // repeatedly issuing allocation RPCs while capacity is unchanged.
        absl::SleepFor(absl::Milliseconds(kDecodeAllocationRetryBackoffMs));
      }
    } else {
      // Push to request_queue_; it will be executed by the engine.
      release_admission.dismiss();
      enqueue_dispatched_request(request);
    }
  }
}

void PDScheduler::prefill_send_first_generation() {
  if (running_sequences_.empty()) {
    return;
  }

  std::vector<std::shared_ptr<Request>> requests;
  for (auto& request : running_requests_) {
    // Check if the request is a recently completed prefill request
    if (request->sequences()[0]->num_generated_tokens() == 1) {
      if (!options_.disable_log_stats()) {
        request->log_statistic(request->elapsed_seconds());
      }
      // Retain the accepting peer until FirstGeneration succeeds so a failed
      // handoff can release the matching decode reservation.
      if (requests.empty()) {
        requests.reserve(running_requests_.size());
      }
      requests.emplace_back(std::move(request));
    }
  }
  // No prefill request needs to be transferred to decode.
  if (requests.empty()) {
    return;
  }

  prefill_threadpool_.schedule([this,
                                requests = std::move(requests)]() mutable {
    // send request first token to remote instance
    // TODO: here we only support one sequence for now.
    auto fail_request = [this](const std::shared_ptr<Request>& request,
                               Status status) {
      release_failed_request(request);
      output_dispatcher_->process_failed_request(request, status);
      output_dispatcher_->wait_completion();
      release_request_blocks(request, /*cache_prefix=*/true);
    };
    for (auto& request : requests) {
      const auto source_operation =
          request->sequences().front()->kv_state().pd_transfer();
      const auto source_lease =
          options_.kv_cache_transfer_mode() == "PULL"
              ? request->sequences().front()->kv_state().retain_blocks()
              : nullptr;
      if (source_operation) {
        source_operation->wait_for_push();
      }
      if (request->cancelled()) {
        fail_request(
            request,
            {StatusCode::CANCELLED, "Request cancelled before decode handoff"});
        continue;
      }
      Timer first_generation_timer;
      // TODO: support batch request later
      proto::DisaggGenerationsRequests gens;
      brpc::Controller cntl;
      auto gen = gens.mutable_multi_gens()->Add();
      gen->set_req_id(request->request_id());
      gen->set_reservation_id(request->state().pd_reservation_id);
      gen->set_mrope_position_delta(
          request->sequences().front()->get_mrope_position_delta());
      gen->set_x_request_id(request->x_request_id());
      gen->set_x_request_time(request->x_request_time());
      const size_t num_cached_tokens = request->num_prefix_cache_tokens();
      if (num_cached_tokens >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        LOG(WARNING) << "Invalid num_cached_tokens on prefill, request_id: "
                     << request->request_id()
                     << ", num_cached_tokens: " << num_cached_tokens
                     << ". Falling back to 0.";
        gen->set_num_cached_tokens(0);
      } else {
        gen->set_num_cached_tokens(static_cast<int32_t>(num_cached_tokens));
      }
      if (request->sequences()[0]->first_token().has_value()) {
        auto token = gen->mutable_tokens()->Add();
        token->set_token_id(
            request->sequences()[0]->first_token().value().token_id);
        token->set_time_to_first_token_latency_seconds(
            request->sequences()[0]->time_to_first_token_latency_seconds());
        if (request->sequences()[0]
                ->first_token()
                .value()
                .token_logprob.has_value()) {
          token->set_logprob(request->sequences()[0]
                                 ->first_token()
                                 .value()
                                 .token_logprob.value());
          token->set_has_logprob(true);
        } else {
          token->set_has_logprob(false);
        }
        ADD_VECTOR_TO_PROTO(
            token->mutable_top_tokens(),
            request->sequences()[0]->first_token().value().token_top_tokens);
        ADD_VECTOR_TO_PROTO(
            token->mutable_top_logprobs(),
            request->sequences()[0]->first_token().value().token_top_logprobs);
      }
      gen->set_kv_cache_transfer_mode(options_.kv_cache_transfer_mode());
      // PUSH is completed before FirstGeneration. Only native PULL needs
      // source cache metadata in this request.
      if (options_.kv_cache_transfer_mode() == "PULL") {
        pd_connector_.advertise_pull_source(
            *request->sequences().front(),
            instance_info_,
            has_linear_attention_layers(engine_->model_args()),
            *gen);
      }
      if (options_.num_speculative_tokens() > 0 &&
          SpeculativeConfig::requires_bootstrap_hidden(
              options_.speculative_algorithm())) {
        torch::Tensor embedding =
            request->sequences()[0]->get_mtp_bootstrap_embedding();
        if (!embedding.defined()) {
          LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: "
                     << request->request_id();
          fail_request(
              request,
              {StatusCode::UNKNOWN, "Missing MTP bootstrap embedding"});
          continue;
        }
        torch::Tensor embedding_cpu = safe_to(embedding, torch::kCPU);
        // Match the large-output attachment threshold; keep small bootstrap
        // vectors inline to avoid extra IOBuf segments.
        constexpr size_t kAttachmentThreshold = 64 * 1024;
        auto* encoded_embedding = gen->mutable_mtp_bootstrap_embedding();
        const bool use_attachment =
            embedding_cpu.nbytes() >= kAttachmentThreshold;
        const bool encoded =
            use_attachment
                ? util::torch_to_proto(embedding_cpu,
                                       encoded_embedding,
                                       cntl.request_attachment())
                : util::torch_to_proto(embedding_cpu, encoded_embedding);
        if (!encoded) {
          LOG(ERROR) << "Failed to serialize MTP bootstrap embedding, "
                     << "request_id: " << request->request_id();
          fail_request(request,
                       {StatusCode::UNKNOWN,
                        "Failed to serialize MTP bootstrap embedding"});
          continue;
        }
        request->sequences()[0]->clear_mtp_bootstrap_embedding();
      }
      const double prepare_seconds = first_generation_timer.elapsed_seconds();

      Timer rpc_timer;
      gen->set_upstream_elapsed_seconds(request->end_to_end_latency_seconds());
      const Status status =
          pd_connector_.send_first_generation(*request, cntl, gens);
      const double rpc_seconds = rpc_timer.elapsed_seconds();
      VLOG(1) << "Prefill first-generation request_id=" << request->request_id()
              << ", prepare_ms=" << prepare_seconds * 1000.0
              << ", rpc_ms=" << rpc_seconds * 1000.0 << ", total_ms="
              << first_generation_timer.elapsed_seconds() * 1000.0;

      if (!status.ok()) {
        fail_request(request, status);
        continue;
      }
      // Measure the handoff on the original ingress clock. Decode acknowledges
      // only after restoring KV and accepting the first output; this includes
      // the acknowledgement's return trip without comparing clocks on hosts.
      if (source_operation) {
        source_operation->complete();
      }
      request->record_server_first_token();
      output_dispatcher_->wait_completion();
      pd_connector_.retire(std::move(request), /*cache_prefix=*/true);
    }
  });
}

void PDScheduler::release_failed_request(
    const std::shared_ptr<Request>& request) {
  pd_connector_.release_remote(*request);
}

void PDScheduler::release_request_blocks(std::shared_ptr<Request> request,
                                         bool cache_prefix) {
  pd_connector_.retire(std::move(request), cache_prefix).get();
}

bool PDScheduler::release_reservation(const std::string& req_id,
                                      const std::string& reservation_id) {
  auto request = pd_connector_.cancel(req_id, reservation_id);
  if (!request) {
    return false;
  }
  release_request_blocks(std::move(request), /*cache_prefix=*/false);
  return true;
}

bool PDScheduler::decode_recv_first_generation(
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
    torch::Tensor mtp_bootstrap_embedding,
    int32_t num_cached_tokens,
    int32_t mrope_position_delta) {
  Timer receive_timer;
  auto request = pd_connector_.claim(req_id, reservation_id);
  if (!request) {
    LOG(WARNING) << "No matching Decode reservation, request_id=" << req_id;
    return false;
  }
  auto& sequences = request->sequences();
  bool kv_restored = false;
  ScopeGuard release_unqueued_blocks([this, &request, &kv_restored] {
    release_request_blocks(std::move(request), kv_restored);
  });
  if (sequences.empty() || sequences[0] == nullptr) {
    LOG(ERROR) << "Request has no valid sequences, request_id: " << req_id;
    return false;
  }
  Sequence* sequence = request->sequences()[0].get();
  // Keep the write lease until every selected worker has returned from PULL,
  // including failures. Cancellation only withdraws publication permission.
  const auto receive_operation = sequence->kv_state().pd_transfer();
  if (num_cached_tokens < 0 ||
      static_cast<size_t>(num_cached_tokens) > sequence->num_prompt_tokens()) {
    LOG(WARNING) << "Invalid num_cached_tokens from prefill, request_id: "
                 << req_id << ", num_cached_tokens: " << num_cached_tokens
                 << ", num_prompt_tokens: " << sequence->num_prompt_tokens()
                 << ". Falling back to 0.";
    num_cached_tokens = 0;
  }
  request->record_num_prefix_cache_tokens(
      static_cast<size_t>(num_cached_tokens));
  const bool requires_bootstrap_hidden =
      options_.num_speculative_tokens() > 0 &&
      SpeculativeConfig::requires_bootstrap_hidden(
          options_.speculative_algorithm());
  if (requires_bootstrap_hidden) {
    const int32_t slot_id = sequence->get_embedding_block_id();
    if (slot_id < 0) {
      LOG(ERROR) << "Invalid MTP bootstrap slot, request_id: " << req_id;
      return false;
    }
    if (token_id < 0 ||
        token_id > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      LOG(ERROR) << "Invalid MTP bootstrap token, request_id: " << req_id
                 << ", token_id: " << token_id;
      return false;
    }
    if (!mtp_bootstrap_embedding.defined()) {
      LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: " << req_id;
      return false;
    }

    sequence->update_mtp_bootstrap_embedding(mtp_bootstrap_embedding);
  }

  sequence->set_mrope_position_delta(mrope_position_delta);
  Token first_token(token_id);
  if (has_logprob) {
    first_token.logprob = logprob;
    if (!top_tokens.empty() && !top_logprobs.empty()) {
      // NOTE: slice vector here, to avoid copy
      // so we need keep the vector `top_tokens` and `top_logprobs` lifetime
      first_token.top_tokens = top_tokens;
      first_token.top_logprobs = top_logprobs;
    }
  }
  // Decode owns the complete stream for both HTTP and brpc, including the
  // received first token and its logprobs.

  // update latency metrics
  restore_disaggregated_latency(request.get(),
                                time_to_first_token_latency_seconds,
                                upstream_elapsed_seconds);
  // Rebase the ITL clock to the moment Decode receives the first token. The
  // cumulative handoff latency is tracked by Request, while ITL only measures
  // the local interval after the first token is received.
  sequence->tbt(absl::Now());

  const double prepare_seconds = receive_timer.elapsed_seconds();

  // Pull KV cache only in native PULL mode. Heterogeneous PUSH writes directly
  // into the final destination tensors before FirstGeneration is sent.
  if (kv_cache_transfer_mode == "PULL") {
    Timer pull_timer;
    if (!pd_connector_.pull(*receive_operation,
                            src_dp_size,
                            src_dp_rank,
                            src_cluster_ids,
                            src_addrs,
                            sequence->dp_rank(),
                            std::move(source_mappings))) {
      LOG(ERROR) << "Failed to pull KV blocks, request_id: " << req_id;
      return false;
    }
    VLOG(1) << "Decode KV restore request_id=" << req_id
            << ", pull_ms=" << pull_timer.elapsed_seconds() * 1000.0;
  }

  if (request->cancelled() ||
      !kv_cache_manager_->complete_pd_receive(sequence, receive_operation)) {
    return false;
  }
  kv_restored = true;
  // TODO: we only support one sequence for currently.
  // Heterogeneous TP now restores the Prefill KV/linear state before Decode,
  // so its first token follows the same overlap protocol as every other PD
  // transfer path.  Appending the real token here bypasses last_step_token and
  // makes the first Decode step consume misaligned sequence state.
  if (enable_schedule_overlap()) {
    Token fake_token(-1);
    sequence->append_token(fake_token);
    sequence->update_last_step_token(first_token);
  } else {
    sequence->append_token(first_token);
  }
  // Publish first-token output before making the request visible to Decode.
  // The dispatcher prepares output on the response thread and queues service
  // delivery in order. The client chooses the response format on that sender.
  if (request->finished()) {
    output_dispatcher_->process_completed_request(request);
    return true;
  }
  if (request->state().stream) {
    output_dispatcher_->process_stream_request(request);
  }
  Timer enqueue_timer;
  if (!request_queue_.write(request)) {
    LOG(ERROR) << "Failed to enqueue decode request, request_id: " << req_id;
    output_dispatcher_->process_failed_request(
        request,
        {StatusCode::RESOURCE_EXHAUSTED, "Decode request queue is full"});
    return false;
  }
  notifier_->notify();
  release_unqueued_blocks.dismiss();
  VLOG(1) << "Decode first-generation request_id=" << req_id
          << ", prepare_ms=" << prepare_seconds * 1000.0
          << ", enqueue_ms=" << enqueue_timer.elapsed_seconds() * 1000.0
          << ", total_ms=" << receive_timer.elapsed_seconds() * 1000.0;
  return true;
}

void PDScheduler::restore_disaggregated_latency(
    Request* request,
    double time_to_first_token_latency_seconds,
    double upstream_elapsed_seconds) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  Sequence* sequence = request->sequences()[0].get();
  if (time_to_first_token_latency_seconds > 0 &&
      sequence->time_to_first_token_latency_seconds() <= 0) {
    sequence->set_time_to_first_token_latency_seconds(
        time_to_first_token_latency_seconds);
  }

  const double cumulative_upstream_latency_seconds =
      std::max(upstream_elapsed_seconds,
               sequence->time_to_first_token_latency_seconds());
  if (cumulative_upstream_latency_seconds > 0) {
    request->set_upstream_latency_seconds(cumulative_upstream_latency_seconds);
  }
}

KVConnector::Allocation PDScheduler::reserve_decode_destination(
    const std::shared_ptr<Request>& request) {
  if (kv_cache_manager_->kv_cache_utilization() >=
      options_.prefill_scheduling_memory_usage_threshold()) {
    return folly::makeUnexpected(KVConnector::NoAllocation::NO_CAPACITY);
  }
  DisaggPDConnector::DecodeOption option(request);
  return pd_connector_.allocate_cache(option);
}

bool PDScheduler::exceeds_decode_capacity(Sequence* sequence) const {
  return kv_cache_manager_->exceeds_decode_capacity(sequence);
}

void PDScheduler::do_permanent_rejection(
    const std::shared_ptr<Request>& request,
    int32_t status_code) {
  CHECK(request != nullptr);
  const bool invalid_request =
      status_code == kDecodeAddNewInvalidRequestStatusCode;
  output_dispatcher_->process_failed_request(
      request,
      {invalid_request ? StatusCode::INVALID_ARGUMENT
                       : StatusCode::RESOURCE_EXHAUSTED,
       invalid_request ? "Decode rejected invalid PD service metadata"
                       : "Request prompt exceeds decode KV cache capacity"});
  release_request_blocks(request, /*cache_prefix=*/true);
}

void PDScheduler::get_latency_metrics(std::vector<int64_t>& ttft,
                                      std::vector<int64_t>& tbt) {
  scheduler_metrics_->get_latency_metrics(ttft, tbt);
}

bool PDScheduler::link_instance(const std::string& instance_name,
                                const std::vector<uint64_t>& cluster_ids,
                                const std::vector<std::string>& addrs,
                                const std::vector<uint16_t>& ports,
                                const int32_t dp_size,
                                const int32_t src_kv_split_size) {
  std::lock_guard<std::mutex> lock(linked_instances_mutex_);
  if (distributed_worker_manager_ == nullptr) {
    LOG(ERROR)
        << "Cannot link an instance without a distributed worker manager.";
    return false;
  }
  if (!distributed_worker_manager_->link_cluster(
          cluster_ids, addrs, ports, dp_size, src_kv_split_size)) {
    LOG(ERROR) << "Link instance failed, instance_name: " << instance_name;
    return false;
  }
  LOG(INFO) << "Successfully linked instance, instance_name: " << instance_name
            << ", prefill_kv_split_size: " << src_kv_split_size;
  linked_instance_.emplace(instance_name);
  return true;
}

bool PDScheduler::unlink_instance(const std::string& instance_name,
                                  const std::vector<uint64_t>& cluster_ids,
                                  const std::vector<std::string>& addrs,
                                  const std::vector<uint16_t>& ports,
                                  const int32_t dp_size,
                                  const int32_t src_kv_split_size) {
  for (auto& request : pd_connector_.detach(instance_name)) {
    release_request_blocks(std::move(request), /*cache_prefix=*/false);
  }

  std::lock_guard<std::mutex> lock(linked_instances_mutex_);
  if (distributed_worker_manager_ == nullptr) {
    LOG(ERROR)
        << "Cannot unlink an instance without a distributed worker manager.";
    return false;
  }
  if (!distributed_worker_manager_->unlink_cluster(
          cluster_ids, addrs, ports, dp_size, src_kv_split_size)) {
    LOG(ERROR) << "Unlink instance failed, instance_name: " << instance_name;
    return false;
  }
  LOG(INFO) << "Successfully unlinked instance, instance_name: "
            << instance_name;
  linked_instance_.erase(instance_name);
  return true;
}

}  // namespace xllm
