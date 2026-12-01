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

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "api_service/openai_json.h"
#include "common/metrics.h"
#include "common/options.h"
#include "core/disaggregation/disagg_pd_connector.h"
#include "core/disaggregation/pd_service_impl.h"
#include "core/framework/batch/sampling_input_builder.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "core/platform/device.h"
#include "core/util/scope_guard.h"
#include "distributed_runtime/distributed_worker_manager.h"
#include "distributed_runtime/engine.h"
#include "distributed_runtime/kv_transfer_coordinator.h"
#include "framework/model/model_args.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/tokenizer/tokenizer.h"
#include "scheduler/request_output_dispatcher.h"
#include "server/xllm_server_registry.h"

namespace xllm {

class XServiceClientTestPeer final {
 public:
  static std::unique_ptr<XServiceClient> with_gateway(std::string address) {
    auto client = std::unique_ptr<XServiceClient>(new XServiceClient());
    client->master_xservice_addr_ = std::move(address);
    return client;
  }

  static std::string set_master_address(std::string address) {
    auto* client = XServiceClient::get_instance();
    std::unique_lock lock(client->mutex_);
    return std::exchange(client->master_xservice_addr_, std::move(address));
  }

  static bool set_initialized(bool initialized) {
    XServiceClient* client = XServiceClient::get_instance();
    const bool previous = client->initialize_done_;
    client->initialize_done_ = initialized;
    return previous;
  }
};

class PDSchedulerTestPeer final {
 public:
  static void after_remote_releases(DisaggPDConnector& connector,
                                    std::promise<void>& done) {
    connector.release_thread_.schedule([&done] { done.set_value(); });
  }

  static bool register_prepared(DisaggPDConnector& connector,
                                const std::shared_ptr<Request>& request) {
    if (!request->sequences().empty()) {
      auto& sequence = request->sequences().front();
      if (sequence && sequence->has_any_blocks() &&
          !sequence->kv_state().pd_transfer()) {
        sequence->kv_state().start_pd_receive(sequence->num_prompt_tokens());
      }
    }
    return connector.reserve(request, "prefill");
  }
  static bool reservations_empty(DisaggPDConnector& connector) {
    std::lock_guard lock(connector.reservations_mutex_);
    return connector.waiting_.empty();
  }

  static std::shared_ptr<KVTransferCoordinator> make_transfer_coordinator(
      std::vector<std::shared_ptr<WorkerClient>> worker_clients) {
    auto manager = std::shared_ptr<DistributedWorkerManager>(
        new DistributedWorkerManager(std::move(worker_clients)));
    return std::make_shared<KVTransferCoordinator>(
        KVTransferCoordinator::Options{}, std::move(manager));
  }
};

namespace {

class RecordingPullWorkerClient final : public WorkerClient {
 public:
  explicit RecordingPullWorkerClient(bool pull_result = true)
      : pull_result_(pull_result) {}

  bool pull_kv_blocks(uint64_t src_cluster_id,
                      const std::string& src_addr,
                      const std::vector<KVTransferMapping>& mappings) override {
    ++pull_calls_;
    src_cluster_id_ = src_cluster_id;
    src_addr_ = src_addr;
    pulled_mappings_ = mappings;
    if (on_pull) {
      on_pull();
    }
    return pull_result_;
  }

  int32_t pull_calls_ = 0;
  uint64_t src_cluster_id_ = 0;
  std::string src_addr_;
  std::vector<KVTransferMapping> pulled_mappings_;
  std::function<void()> on_pull;

 private:
  const bool pull_result_;
};

class FakeTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* /*ids*/,
              bool /*add_special_tokens*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    std::string text;
    for (const int32_t id : ids) {
      text += static_cast<char>(id);
    }
    return text;
  }

  std::optional<int32_t> token_to_id(
      const std::string_view& /*token*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string id_to_token(int32_t /*id*/) const override { NOT_IMPLEMENTED(); }

  size_t vocab_size() const override { NOT_IMPLEMENTED(); }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>();
  }
};

class PrefetchKVCacheManager final : public KVCacheManager {
 public:
  PrefetchKVCacheManager(const Options& options, int32_t dp_size)
      : KVCacheManager(options, dp_size) {}

  bool has_storage_prefetch() const override {
    return enable_storage_prefetch_;
  }

  void set_storage_prefetch_enabled(bool enabled) {
    enable_storage_prefetch_ = enabled;
  }

  void prefetch_from_storage(std::shared_ptr<Request> request,
                             PrefetchDoneCallback done,
                             const KVCacheLookupExecutor&) override {
    prefetch_pipeline_calls_.fetch_add(1, std::memory_order_relaxed);
    done(std::move(request));
  }

  size_t prefetch_pipeline_calls() const {
    return prefetch_pipeline_calls_.load(std::memory_order_relaxed);
  }

  void deallocate(Request* request) override {
    if (on_release) {
      on_release();
    }
    KVCacheManager::deallocate(request);
  }

  std::function<void()> on_release;

 private:
  bool enable_storage_prefetch_ = false;
  std::atomic<size_t> prefetch_pipeline_calls_{0};
};

class FakeEngine final : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             int32_t num_speculative_tokens = 0,
             int32_t dp_size = 1,
             int32_t embedding_blocks = 0) {
    KVCacheManager::Options options;
    options.num_blocks(num_blocks)
        .block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true)
        .num_speculative_tokens(num_speculative_tokens)
        .num_embedding_blocks(embedding_blocks == 0 ? num_blocks
                                                    : embedding_blocks);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    block_manager_ = std::make_unique<PrefetchKVCacheManager>(options, dp_size);
  }

  std::function<ForwardOutput(BatchGroup&)> forward;
  std::function<void(const BatchGroup&)> complete_forward;

  ForwardOutput step(BatchGroup& batch) {
    if (forward) {
      return forward(batch);
    }
    NOT_IMPLEMENTED();
  }

  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch) {
    if (complete_forward) {
      complete_forward(batch);
    }
    return std::vector<RawForwardOutput>(batch.size());
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  KVCacheManager* kv_cache_manager() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override { NOT_IMPLEMENTED(); }

  bool init() override { return true; }

  void set_storage_prefetch_enabled(bool enabled) {
    block_manager_->set_storage_prefetch_enabled(enabled);
  }

  size_t prefetch_pipeline_calls() const {
    return block_manager_->prefetch_pipeline_calls();
  }

  void set_tokenizer(std::unique_ptr<Tokenizer> tokenizer) {
    tokenizer_ = std::move(tokenizer);
  }

  void set_release_callback(std::function<void()> callback) {
    block_manager_->on_release = std::move(callback);
  }

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<PrefetchKVCacheManager> block_manager_;
  ModelArgs model_args_;
};

class TestPDScheduler final : public PDScheduler {
 public:
  void run_scheduler_tasks() { scheduler_tasks_->run_ready(); }
  std::future<void> enqueue_request_block_release(
      std::shared_ptr<Request> request,
      bool cache_prefix) {
    return pd_connector_->retire(std::move(request), cache_prefix);
  }
  using PDScheduler::prepare_batch;

  template <typename TargetEngine>
  TestPDScheduler(
      TargetEngine* engine,
      const Options& options,
      std::shared_ptr<KVTransferCoordinator> transfer_coordinator = nullptr)
      : PDScheduler(engine,
                    options,
                    /*distributed_worker_manager=*/nullptr,
                    /*model_residency_coordinator=*/nullptr,
                    std::move(transfer_coordinator)) {}

  template <typename Result, typename Rep, typename Period>
  std::future_status wait_for_ready(std::future<Result>& future,
                                    std::chrono::duration<Rep, Period> timeout,
                                    TestPDScheduler* other_owner = nullptr) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
      run_scheduler_tasks();
      if (other_owner != nullptr) {
        other_owner->run_scheduler_tasks();
      }
      const std::future_status status =
          future.wait_for(std::chrono::milliseconds(1));
      if (status == std::future_status::ready) {
        return status;
      }
    } while (std::chrono::steady_clock::now() < deadline);
    return future.wait_for(std::chrono::seconds(0));
  }

  template <typename Callable>
  std::invoke_result_t<Callable> run_with_releases(
      Callable&& callable,
      TestPDScheduler* other_owner = nullptr) {
    auto result =
        std::async(std::launch::async, std::forward<Callable>(callable));
    while (wait_for_ready(result, std::chrono::seconds(5), other_owner) !=
           std::future_status::ready) {
      ADD_FAILURE() << "RPC operation did not complete after draining releases";
    }
    return result.get();
  }

  std::shared_ptr<Request> admit_decode_request(
      PDServiceImpl& service,
      const proto::DisaggRequest& request) {
    proto::DisaggRequests requests;
    *requests.add_reqs() = request;
    proto::DisaggResponses responses;
    run_with_releases(
        [&] { service.decode_recv_new_requests(&requests, &responses); });
    if (responses.resps_size() != 1 ||
        responses.resps(/*index=*/0).status_code() != 200) {
      ADD_FAILURE() << responses.ShortDebugString();
      return nullptr;
    }
    return pd_connector_->claim(request.req_id(), request.reservation_id());
  }

  bool register_reserved(
      std::unique_ptr<PDConnector::Reservation> destination) {
    return run_with_releases([&] {
      return register_decode_destination(std::move(destination), "prefill");
    });
  }

  // Handoff fixtures can seed shared prefixes, SWA tables or malformed state.
  bool register_prepared(const std::shared_ptr<Request>& request) {
    return PDSchedulerTestPeer::register_prepared(
        static_cast<DisaggPDConnector&>(*pd_connector_), request);
  }

  bool release_reservation(const std::string& req_id,
                           const std::string& reservation_id) {
    return run_with_releases([&] {
      return PDScheduler::release_reservation(req_id, reservation_id);
    });
  }

  bool enqueue_dispatched_request(std::shared_ptr<Request> request) {
    return run_with_releases([&] {
      return PDScheduler::enqueue_dispatched_request(std::move(request));
    });
  }

  bool decode_recv_first_generation(
      const std::string& req_id,
      const std::string& reservation_id,
      const Token& first_token,
      double time_to_first_token_latency_seconds,
      double upstream_elapsed_seconds,
      const std::string& kv_cache_transfer_mode,
      std::vector<uint64_t> src_cluster_ids,
      std::vector<std::string> src_addrs,
      std::vector<KVTransferMapping> source_mappings,
      int32_t src_dp_size,
      int32_t src_dp_rank,
      EagleDraftInput eagle_draft_input = {},
      int32_t num_cached_tokens = 0) {
    return run_with_releases([&] {
      return PDScheduler::decode_recv_first_generation(
          req_id,
          reservation_id,
          first_token,
          time_to_first_token_latency_seconds,
          upstream_elapsed_seconds,
          kv_cache_transfer_mode,
          std::move(src_cluster_ids),
          std::move(src_addrs),
          std::move(source_mappings),
          src_dp_size,
          src_dp_rank,
          std::move(eagle_draft_input),
          num_cached_tokens);
    });
  }

  void configure_dispatch_peer(XServiceClient* client) {
    xservice_client_ = client;
    instance_info_.cluster_ids = {1};
    instance_info_.dp_size = 1;
  }

  void start_idle_runtime() {
    server_name_ = "PDShutdownTest";
    auto server = ServerRegistry::get_instance().register_server(server_name_);
    struct IdlePDService final : proto::DisaggPDService {};
    auto service = std::make_shared<IdlePDService>();
    CHECK(server->start(service, "127.0.0.1:0", "PDShutdownTest"));
    rpc_server_thread_ = std::make_unique<std::thread>(
        [server, service = std::move(service)] { server->run(); });
    dispatch_thread_ = std::make_unique<std::thread>(
        &TestPDScheduler::dispatch_requests, this);
  }

  void admit_prefill(std::shared_ptr<Request> request) {
    request_queue_.write(std::move(request));
  }

  bool reserve_decode(Request& request, const std::string& address) {
    instance_info_.name = "prefill";
    instance_info_.cluster_ids = {1};
    instance_info_.addrs = {"prefill-worker"};
    InstanceInfo decode;
    decode.rpc_address = address;
    decode.cluster_ids = {2};
    decode.addrs = {"decode-worker"};
    int32_t remote_status = 0;
    const auto status = pd_connector_->reserve_decode(
        request,
        instance_info_,
        decode,
        options_.kv_cache_transfer_mode() == "PUSH",
        remote_status);
    return status.ok() && remote_status == 200;
  }

  bool reservations_empty() {
    return PDSchedulerTestPeer::reservations_empty(
        static_cast<DisaggPDConnector&>(*pd_connector_));
  }

  void wait_notifications(TestPDScheduler* other_owner = nullptr) {
    std::promise<void> done;
    auto future = done.get_future();
    PDSchedulerTestPeer::after_remote_releases(
        static_cast<DisaggPDConnector&>(*pd_connector_), done);
    while (wait_for_ready(future, std::chrono::seconds(5), other_owner) !=
           std::future_status::ready) {
      ADD_FAILURE() << "Reservation release notification did not complete";
    }
    future.get();
  }

  std::future<void> prefill_completion() {
    std::promise<void> done;
    auto future = done.get_future();
    prefill_threadpool_.schedule(
        [done = std::move(done)]() mutable { done.set_value(); });
    return future;
  }

  void wait_prefill_completion(TestPDScheduler* other_owner = nullptr) {
    auto future = prefill_completion();
    while (wait_for_ready(future, std::chrono::seconds(5), other_owner) !=
           std::future_status::ready) {
      ADD_FAILURE() << "Prefill worker did not finish releasing blocks";
    }
    future.get();
  }

  std::future<void> release_from_prefill_worker(
      std::shared_ptr<Request> request) {
    std::promise<void> released;
    auto future = released.get_future();
    prefill_threadpool_.schedule([this,
                                  request = std::move(request),
                                  released = std::move(released)]() mutable {
      release_request_blocks(std::move(request), /*cache_prefix=*/false);
      released.set_value();
    });
    return future;
  }

  void cache_prefill_blocks_for_test(Request* request) {
    for (auto& sequence : request->sequences()) {
      kv_cache_manager_->publish_prefix(sequence.get());
    }
  }

  bool pop_decode_request_for_test(std::shared_ptr<Request>* request) {
    return request_queue_.read(*request);
  }

  bool queue_decode_request_for_test(std::shared_ptr<Request> request) {
    return request_queue_.write(std::move(request));
  }

  bool pop_prefill_request_for_test(bool offline,
                                    std::shared_ptr<Request>* request) {
    if (offline) {
      return prefill_request_queue_offline_.try_dequeue(*request);
    }
    return prefill_request_queue_.try_dequeue(*request);
  }

  void drain_prefetch_for_test() {
    if (kv_cache_prefetcher_) {
      kv_cache_prefetcher_->drain();
    }
  }

  void stop_dispatch_for_test() {
    CHECK(prefill_request_queue_.enqueue(nullptr));
  }

  void wait_for_responses() { output_dispatcher_->wait_completion(); }

  void dispatch_stream_for_test(std::shared_ptr<Request> request) {
    std::vector<std::shared_ptr<Request>> requests{std::move(request)};
    output_dispatcher_->process_stream_requests(requests);
  }

  void update_metrics(std::vector<Sequence*>& sequences) {
    scheduler_metrics_->update_token_latency_metrics(sequences);
  }
};

class DelayedReservationService final : public proto::DisaggPDService {
 public:
  explicit DelayedReservationService(PDScheduler* scheduler)
      : scheduler_(scheduler) {
    pending_releases_.reserve(3);
  }

  std::future<void> release_started() { return release_started_.get_future(); }

  std::function<void()> before_first_generation_ack;

  void ReleaseReservation(google::protobuf::RpcController* /*controller*/,
                          const proto::ReleaseReservationRequest* request,
                          proto::ReleaseReservationResponse* response,
                          google::protobuf::Closure* done) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!delay_releases_) {
      lock.unlock();
      complete_release(request, response, done);
      return;
    }
    // Keep the server-side RPC alive without blocking a brpc worker.
    pending_releases_.emplace_back([this, request, response, done] {
      complete_release(request, response, done);
    });
    if (pending_releases_.size() == 1) {
      release_started_.set_value();
    }
  }

  void FirstGeneration(google::protobuf::RpcController* /*controller*/,
                       const proto::DisaggGenerationsRequests* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    CHECK_EQ(request->multi_gens_size(), 1);
    const auto& gen = request->multi_gens(0);
    CHECK_EQ(gen.tokens_size(), 1);
    CHECK_EQ(gen.kv_cache_transfer_mode(), "PUSH");
    const auto& wire_token = *gen.tokens().begin();
    Token token(wire_token.token_id());
    if (wire_token.has_logprob()) {
      token.logprob = wire_token.logprob();
    }
    response->set_ok(scheduler_->decode_recv_first_generation(
        gen.req_id(),
        gen.reservation_id(),
        token,
        wire_token.time_to_first_token_latency_seconds(),
        gen.upstream_elapsed_seconds(),
        gen.kv_cache_transfer_mode(),
        /*src_cluster_ids=*/{},
        /*src_addrs=*/{},
        /*source_mappings=*/{},
        gen.dp_size(),
        gen.dp_rank()));
    if (before_first_generation_ack) {
      before_first_generation_ack();
    }
  }

  void resume_releases() {
    std::vector<std::function<void()>> pending;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      delay_releases_ = false;
      pending.swap(pending_releases_);
    }
    for (auto& release : pending) {
      release();
    }
  }

 private:
  void complete_release(const proto::ReleaseReservationRequest* request,
                        proto::ReleaseReservationResponse* response,
                        google::protobuf::Closure* done) {
    brpc::ClosureGuard done_guard(done);
    const bool released = scheduler_->release_reservation(
        request->req_id(), request->reservation_id());
    response->set_result(released
                             ? proto::ReleaseReservationResponse::RELEASED
                             : proto::ReleaseReservationResponse::NOT_WAITING);
  }

  PDScheduler* scheduler_;
  std::mutex mutex_;
  bool delay_releases_ = true;
  std::promise<void> release_started_;
  std::vector<std::function<void()>> pending_releases_;
};

class ReservationService final : public proto::DisaggPDService {
 public:
  explicit ReservationService(PDScheduler* scheduler) : scheduler_(scheduler) {}

  enum class Failure { NONE, LOST_ACK, TRANSPORT, UNSUPPORTED };
  Failure failure = Failure::NONE;
  std::atomic<int32_t> calls{0};
  std::atomic<int32_t> released{0};

  void AddNewRequests(google::protobuf::RpcController*,
                      const proto::DisaggRequests* request,
                      proto::DisaggResponses* response,
                      google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    ASSERT_EQ(request->reqs_size(), 1);
    const auto& req = request->reqs(0);
    EXPECT_EQ(req.media_spans_size(), 1);
    auto* reply = response->add_resps();
    reply->set_req_id(req.req_id());
    reply->set_status_code(
        200);  // The older wire format has no capability bit.
  }

  void ReleaseReservation(google::protobuf::RpcController* controller,
                          const proto::ReleaseReservationRequest* request,
                          proto::ReleaseReservationResponse* response,
                          google::protobuf::Closure* done) override {
    const int32_t attempt = ++calls;
    if (failure == Failure::UNSUPPORTED) {
      proto::DisaggPDService::ReleaseReservation(
          controller, request, response, done);
      return;
    }
    if (failure == Failure::TRANSPORT) {
      controller->SetFailed("injected transport error");
    } else {
      const bool freed = scheduler_->release_reservation(
          request->req_id(), request->reservation_id());
      released += freed ? 1 : 0;
      response->set_result(
          freed ? proto::ReleaseReservationResponse::RELEASED
                : proto::ReleaseReservationResponse::NOT_WAITING);
      if (failure == Failure::LOST_ACK && attempt == 1) {
        controller->SetFailed("injected lost release confirmation");
      }
    }
    if (done != nullptr) {
      done->Run();
    }
  }

 private:
  PDScheduler* scheduler_;
};

PDScheduler::Options make_options() {
  PDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  return options;
}

PDScheduler::Options make_mtp_decode_options(int32_t dp_size = 1) {
  PDScheduler::Options options = make_options();
  options.instance_role(InstanceRole::DECODE)
      .num_speculative_tokens(1)
      .dp_size(dp_size);
  return options;
}

PDScheduler::Options make_decode_options() {
  PDScheduler::Options options = make_options();
  options.instance_role(InstanceRole::DECODE);
  return options;
}

std::shared_ptr<Request> make_request(
    const std::vector<int32_t>& prompt_token_ids,
    const std::string& req_id = "req",
    bool enable_schedule_overlap = false,
    bool stream = false,
    bool logprobs = false,
    size_t max_tokens = 4,
    const std::string& service_request_id = "service-req",
    const std::string& source_xservice_addr = "") {
  RequestSamplingParam sampling_param;
  sampling_param.logprobs = logprobs;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  stopping_checker.set_max_context_len(64);
  stopping_checker.set_ignore_eos(true);

  RequestState state("prompt",
                     prompt_token_ids,
                     sampling_param,
                     scheduler_param,
                     stopping_checker,
                     prompt_token_ids.size() + 8,
                     /*n=*/1,
                     /*best_of=*/1,
                     logprobs,
                     stream,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     enable_schedule_overlap,
                     /*mm_data=*/nullptr,
                     /*service_request_id=*/nullptr);

  return std::make_shared<Request>(req_id,
                                   "x-request-id",
                                   "x-request-time",
                                   std::move(state),
                                   service_request_id,
                                   source_xservice_addr);
}

void finish_prefill(Sequence* sequence) {
  CHECK(sequence != nullptr);
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  sequence->append_token(Token(999));
}

size_t first_cache_size(const KVCacheManager& block_manager) {
  const std::vector<size_t> cache_sizes =
      block_manager.num_blocks_in_prefix_cache();
  CHECK(!cache_sizes.empty());
  return cache_sizes[0];
}

void release_prefix_cache(KVCacheManager* block_manager) {
  CHECK(block_manager != nullptr);
  const size_t num_data_blocks = block_manager->num_blocks() - 1;
  std::vector<int32_t> token_ids;
  token_ids.reserve(num_data_blocks * block_manager->block_size());
  for (size_t i = 0; i < num_data_blocks * block_manager->block_size(); ++i) {
    token_ids.push_back(static_cast<int32_t>(1000 + i));
  }

  std::shared_ptr<Request> request = make_request(token_ids);
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(sequence));
  block_manager->deallocate(sequence);
  EXPECT_EQ(first_cache_size(*block_manager), 0u);
}

bool recv_first_generation(TestPDScheduler* scheduler,
                           EagleDraftInput eagle_draft_input = {},
                           int32_t num_cached_tokens = 0,
                           double time_to_first_token_latency_seconds = 0.1,
                           double upstream_elapsed_seconds = 0.0,
                           const std::string& reservation_id = "") {
  return scheduler->decode_recv_first_generation(
      "req",
      reservation_id,
      Token(/*id=*/42),
      time_to_first_token_latency_seconds,
      upstream_elapsed_seconds,
      /*kv_cache_transfer_mode=*/"PUSH",
      /*src_cluster_ids=*/{},
      /*src_addrs=*/{},
      /*source_mappings=*/{},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0,
      std::move(eagle_draft_input),
      num_cached_tokens);
}

}  // namespace

TEST(PDSchedulerShutdownTest, StopsListenerAndWakesIdleDispatchBeforeJoining) {
  // Execute in a fresh process and bound the wait so the old join-before-stop
  // ordering fails instead of hanging the whole scheduler test binary.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        alarm(5);
        FakeEngine engine(/*num_blocks=*/32, /*block_size=*/16);
        PDScheduler::Options options = make_options();
        {
          TestPDScheduler scheduler(&engine, options);
          scheduler.start_idle_runtime();
        }
        _exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(PDSchedulerTest,
     DisabledStoragePrefetchSkipsManagerCallsThroughoutLifecycle) {
  for (const bool offline : {false, true}) {
    SCOPED_TRACE(offline);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    auto request = make_request({1, 2}, "request");
    request->state().scheduler_param.offline = offline;

    {
      TestPDScheduler scheduler(&engine, make_options());
      EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
      for (int32_t iteration = 0; iteration < 3; ++iteration) {
        BatchGroup batches = scheduler.prepare_batch();
        ASSERT_EQ(batches.size(), 1u);
        EXPECT_TRUE(batches.front().empty());
      }

      ASSERT_TRUE(scheduler.add_request(request));
      EXPECT_FALSE(scheduler.has_pending_prefetch());
      scheduler.drain_prefetch_for_test();
      std::shared_ptr<Request> queued;
      ASSERT_TRUE(scheduler.pop_prefill_request_for_test(offline, &queued));
      EXPECT_EQ(queued, request);
      EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
    }

    EXPECT_EQ(engine.prefetch_pipeline_calls(), 0u);
  }
}

TEST(PDSchedulerTest, QueuedReleaseRetainsRequestUntilOwnerAcknowledges) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_decode_options());
  auto request = make_request({1, 2, 3, 4});
  ASSERT_TRUE(
      engine.kv_cache_manager()->allocate(request->sequences()[0].get()));
  finish_prefill(request->sequences()[0].get());
  const std::weak_ptr<Request> lifetime = request;
  const std::thread::id owner_thread = std::this_thread::get_id();
  int32_t releases = 0;
  engine.set_release_callback([&] {
    EXPECT_EQ(std::this_thread::get_id(), owner_thread);
    ++releases;
  });

  auto completion = scheduler.enqueue_request_block_release(
      std::move(request), /*cache_prefix=*/true);
  EXPECT_FALSE(lifetime.expired());
  EXPECT_EQ(releases, 0);
  EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 2u);
  EXPECT_EQ(completion.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);

  scheduler.run_scheduler_tasks();

  ASSERT_EQ(completion.wait_for(std::chrono::seconds(0)),
            std::future_status::ready);
  completion.get();
  EXPECT_EQ(releases, 1);
  EXPECT_TRUE(lifetime.expired());
  EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  EXPECT_EQ(first_cache_size(*engine.kv_cache_manager()), 2u);
}

TEST(PDSchedulerTest, QueuedUncachedReleaseDoesNotPublishCompletedPrefix) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_decode_options());
  auto request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  finish_prefill(sequence);

  auto completion =
      scheduler.enqueue_request_block_release(request, /*cache_prefix=*/false);
  EXPECT_TRUE(sequence->has_any_blocks());
  EXPECT_EQ(completion.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  scheduler.run_scheduler_tasks();

  ASSERT_EQ(completion.wait_for(std::chrono::seconds(0)),
            std::future_status::ready);
  completion.get();
  EXPECT_FALSE(sequence->has_any_blocks());
  EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  EXPECT_EQ(first_cache_size(*engine.kv_cache_manager()), 0u);
}

TEST(PDSchedulerShutdownTest, DrainsQueuedReleaseBeforeDestroyingOwner) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto request = make_request({1, 2, 3, 4});
  ASSERT_TRUE(
      engine.kv_cache_manager()->allocate(request->sequences()[0].get()));
  const std::weak_ptr<Request> lifetime = request;
  std::future<void> completion;
  {
    TestPDScheduler scheduler(&engine, make_decode_options());
    completion = scheduler.enqueue_request_block_release(
        std::move(request), /*cache_prefix=*/false);
    EXPECT_EQ(completion.wait_for(std::chrono::seconds(0)),
              std::future_status::timeout);
  }

  ASSERT_EQ(completion.wait_for(std::chrono::seconds(0)),
            std::future_status::ready);
  completion.get();
  EXPECT_TRUE(lifetime.expired());
  EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
}

TEST(PDSchedulerShutdownTest,
     DrainsPrefillProducerWaitingForReleaseAcknowledgement) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      ([] {
        alarm(5);
        FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
        auto request = make_request({1, 2, 3, 4});
        CHECK(
            engine.kv_cache_manager()->allocate(request->sequences()[0].get()));
        const std::weak_ptr<Request> lifetime = request;
        std::future<void> released;
        {
          TestPDScheduler scheduler(&engine, make_options());
          released = scheduler.release_from_prefill_worker(std::move(request));
        }
        CHECK(released.wait_for(std::chrono::seconds(0)) ==
              std::future_status::ready);
        CHECK(lifetime.expired());
        CHECK_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
        _exit(0);
      }()),
      ::testing::ExitedWithCode(0),
      "");
}

TEST(PDSchedulerTest, AdmissionRetainsCapacityUntilDispatchCompletes) {
  for (const bool storage_prefetch : {false, true}) {
    SCOPED_TRACE(storage_prefetch);
    for (const bool offline : {false, true}) {
      SCOPED_TRACE(offline);
      FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
      engine.set_storage_prefetch_enabled(storage_prefetch);
      PDScheduler::Options options = make_options();
      options.request_queue_size(1);
      TestPDScheduler scheduler(&engine, options);
      std::shared_ptr<Request> first = make_request({1, 2}, "first");
      first->state().scheduler_param.offline = offline;
      std::shared_ptr<Request> second = make_request({3, 4}, "second");
      second->state().scheduler_param.offline = !offline;

      ASSERT_TRUE(scheduler.add_request(first));
      EXPECT_FALSE(scheduler.add_request(second));
      EXPECT_EQ(scheduler.has_pending_prefetch(), storage_prefetch);

      // Completing prefetch transfers, rather than releases, its reservation.
      scheduler.drain_prefetch_for_test();
      EXPECT_FALSE(scheduler.has_pending_prefetch());
      EXPECT_FALSE(scheduler.add_request(second));
      std::shared_ptr<Request> queued;
      EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
      EXPECT_FALSE(scheduler.pop_prefill_request_for_test(!offline, &queued));
      ASSERT_TRUE(scheduler.pop_prefill_request_for_test(offline, &queued));
      EXPECT_EQ(queued, first);
      // Popping from the dispatch queue still leaves the allocation in flight.
      EXPECT_FALSE(scheduler.add_request(second));

      ASSERT_TRUE(scheduler.enqueue_dispatched_request(std::move(queued)));
      EXPECT_FALSE(scheduler.add_request(second));
      ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
      EXPECT_EQ(queued, first);

      std::promise<Status> error;
      std::future<Status> status = error.get_future();
      second->state().output_func = [&error](const RequestOutput& output) {
        error.set_value(output.status.value());
        return true;
      };
      ASSERT_TRUE(scheduler.add_request(second));
      scheduler.drain_prefetch_for_test();
      std::shared_ptr<Request> next = make_request({5, 6}, "next");
      EXPECT_FALSE(scheduler.add_request(next));
      std::future_status response_status;
      {
        // A missing Decode address takes a real early-return dispatch path.
        std::thread dispatcher([&scheduler] { scheduler.dispatch_requests(); });
        ScopeGuard stop_dispatch([&scheduler, &dispatcher] {
          scheduler.stop_dispatch_for_test();
          dispatcher.join();
        });
        response_status =
            scheduler.wait_for_ready(status, std::chrono::seconds(5));
      }
      scheduler.wait_for_responses();
      ASSERT_EQ(response_status, std::future_status::ready);
      EXPECT_EQ(status.get().code(), StatusCode::INVALID_ARGUMENT);
      EXPECT_TRUE(scheduler.add_request(next));
    }
  }
}

TEST(PDSchedulerTest, CachesPrefillBlocksBeforeRelease) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  KVCacheManager* block_manager = engine.kv_cache_manager();

  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(sequence));
  finish_prefill(sequence);

  scheduler.cache_prefill_blocks_for_test(request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 2u);

  block_manager->deallocate(request.get());
  EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(first_cache_size(*block_manager), 2u);

  std::shared_ptr<Request> matched_request = make_request({1, 2, 3, 4, 5});
  Sequence* matched_sequence = matched_request->sequences()[0].get();
  block_manager->allocate_shared(matched_sequence);

  EXPECT_EQ(matched_sequence->kv_state().shared_blocks_num(BlockType::KV), 2u);
  block_manager->deallocate(matched_sequence);
  release_prefix_cache(block_manager);
}

TEST(PDSchedulerTest, CacheSkipsExistingSharedBlocks) {
  FakeEngine engine(/*num_blocks=*/10, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  KVCacheManager* block_manager = engine.kv_cache_manager();

  std::shared_ptr<Request> seed_request = make_request({1, 2, 3, 4});
  Sequence* seed_sequence = seed_request->sequences()[0].get();
  ASSERT_TRUE(block_manager->allocate(seed_sequence));
  finish_prefill(seed_sequence);
  scheduler.cache_prefill_blocks_for_test(seed_request.get());
  block_manager->deallocate(seed_request.get());
  ASSERT_EQ(first_cache_size(*block_manager), 2u);

  std::shared_ptr<Request> extended_request = make_request({1, 2, 3, 4, 5, 6});
  Sequence* extended_sequence = extended_request->sequences()[0].get();
  block_manager->allocate_shared(extended_sequence);
  ASSERT_EQ(extended_sequence->kv_state().shared_blocks_num(BlockType::KV), 2u);
  ASSERT_TRUE(block_manager->allocate(extended_sequence,
                                      extended_sequence->num_prompt_tokens()));
  finish_prefill(extended_sequence);

  scheduler.cache_prefill_blocks_for_test(extended_request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 3u);

  block_manager->deallocate(extended_request.get());
  EXPECT_EQ(first_cache_size(*block_manager), 3u);
  release_prefix_cache(block_manager);
}

TEST(PDSchedulerTest, FirstGenerationRequiresDraftContextBeforeQueue) {
  auto& config = SpeculativeConfig::get_instance();
  const std::string original_algorithm = config.speculative_algorithm();
  ScopeGuard restore_algorithm([&config, original_algorithm] {
    config.speculative_algorithm(original_algorithm);
  });
  config.speculative_algorithm("SUFFIX");
  for (const std::string algorithm : {"MTP", "EAGLE3"}) {
    SCOPED_TRACE(algorithm);
    FakeEngine engine(/*num_blocks=*/8,
                      /*block_size=*/2,
                      /*num_speculative_tokens=*/1);
    auto options = make_mtp_decode_options();
    options.speculative_algorithm(algorithm);
    TestPDScheduler scheduler(&engine, options);
    std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
    ASSERT_TRUE(
        engine.kv_cache_manager()->allocate(request->sequences()[0].get()));
    ASSERT_TRUE(scheduler.register_prepared(request));

    EXPECT_FALSE(recv_first_generation(&scheduler));
    std::shared_ptr<Request> queued;
    EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
    EXPECT_TRUE(scheduler.reservations_empty());
    EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  }
}

TEST(PDSchedulerTest, InvalidFirstGenerationSequenceReleasesReservation) {
  for (const bool empty : {false, true}) {
    SCOPED_TRACE(empty);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    TestPDScheduler scheduler(&engine, make_decode_options());
    auto request = make_request({1, 2, 3, 4});
    ASSERT_TRUE(scheduler.register_prepared(request));
    if (empty) {
      request->sequences().clear();
    } else {
      request->sequences()[0].reset();
    }

    EXPECT_FALSE(recv_first_generation(&scheduler));
    EXPECT_TRUE(scheduler.reservations_empty());
    EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
    std::shared_ptr<Request> queued;
    EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
  }
}

TEST(PDSchedulerTest, FirstGenerationHandoffUsesInstanceSpeculativeAlgorithm) {
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  auto& config = SpeculativeConfig::get_instance();
  const std::string original_algorithm = config.speculative_algorithm();
  const bool original_probabilistic_draft = config.enable_probabilistic_draft();
  ScopeGuard restore_config(
      [&config, original_algorithm, original_probabilistic_draft] {
        config.speculative_algorithm(original_algorithm);
        config.enable_probabilistic_draft(original_probabilistic_draft);
      });
  for (const std::string algorithm : {"MTP", "EAGLE3", "SUFFIX"}) {
    SCOPED_TRACE(algorithm);
    const bool needs_eagle_draft_input = algorithm != "SUFFIX";
    const bool probabilistic_draft = algorithm == "MTP";
    config.speculative_algorithm(needs_eagle_draft_input ? "SUFFIX" : "MTP");
    config.enable_probabilistic_draft(!probabilistic_draft);
    FakeEngine decode_engine(/*num_blocks=*/8,
                             /*block_size=*/2,
                             /*num_speculative_tokens=*/1);
    auto decode_options = make_mtp_decode_options();
    decode_options.speculative_algorithm(algorithm).enable_probabilistic_draft(
        probabilistic_draft);
    TestPDScheduler decode(&decode_engine, decode_options);
    auto remote = make_request({1, 2, 3, 4});
    remote->state().pd_reservation_id = "reservation";
    Sequence* remote_sequence = remote->sequences()[0].get();
    auto remote_destination = decode.reserve_decode_destination(remote);
    ASSERT_TRUE(remote_destination.hasValue());
    remote_sequence->kv_state().set_kv_cache_tokens_num(4);
    ASSERT_TRUE(decode.register_reserved(std::move(*remote_destination)));

    PDService service(decode);
    brpc::Server server;
    ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
    ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
    ScopeGuard stop_server([&server] {
      server.Stop(0);
      server.Join();
    });
    const std::string address =
        "127.0.0.1:" + std::to_string(server.listen_address().port);

    FakeEngine prefill_engine(/*num_blocks=*/8,
                              /*block_size=*/2,
                              /*num_speculative_tokens=*/1);
    auto prefill_options = make_options();
    prefill_options.num_speculative_tokens(1)
        .speculative_algorithm(algorithm)
        .kv_cache_transfer_mode("PUSH")
        .enable_graph(true)
        .disable_graph_warmup(true);
    TestPDScheduler prefill(&prefill_engine, prefill_options);
    auto local = make_request({1, 2, 3, 4});
    local->state().pd_reservation_id = "reservation";
    local->state().output_func = [](const RequestOutput&) { return true; };
    local->state().decode_rpc_address = address;
    prefill.admit_prefill(local);
    ASSERT_FALSE(prefill.prepare_batch().front().empty());
    Sequence* local_sequence = local->sequences()[0].get();
    finish_prefill(local_sequence);
    local_sequence->first_token() = RemoteToken{.token_id = 999};
    const EagleDraftInput draft_input{
        torch::tensor(/*values=*/{1000}, /*options=*/torch::kInt),
        torch::tensor(/*values=*/{{3.0f, 4.0f}}),
        probabilistic_draft ? torch::ones(/*size=*/{1, 2}) : torch::Tensor()};
    if (needs_eagle_draft_input) {
      local_sequence->set_eagle_draft_input(draft_input);
    }

    prefill.prefill_send_first_generation();
    prefill.wait_prefill_completion(&decode);
    prefill.run_scheduler_tasks();

    std::shared_ptr<Request> queued;
    ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
    EXPECT_EQ(queued, remote);
    EXPECT_EQ(remote_sequence->tokens().back(), 999);
    const auto& received_draft_input = remote_sequence->eagle_draft_input();
    ASSERT_EQ(received_draft_input.defined(), needs_eagle_draft_input);
    if (needs_eagle_draft_input) {
      EXPECT_TRUE(torch::equal(received_draft_input.draft_token_ids_,
                               draft_input.draft_token_ids_));
      EXPECT_TRUE(torch::equal(received_draft_input.draft_hidden_states_,
                               draft_input.draft_hidden_states_));
      ASSERT_EQ(received_draft_input.draft_logits_.defined(),
                probabilistic_draft);
      if (probabilistic_draft) {
        EXPECT_TRUE(torch::equal(received_draft_input.draft_logits_,
                                 draft_input.draft_logits_));
      }
    }
    EXPECT_EQ(prefill_engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  }
}

TEST(PDSchedulerTest,
     DecodeWaitsForEveryPullWorkerBeforePublishingReceivedTokens) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto first_worker = std::make_shared<RecordingPullWorkerClient>();
  auto last_worker = std::make_shared<RecordingPullWorkerClient>();
  TestPDScheduler scheduler(&engine,
                            make_decode_options(),
                            PDSchedulerTestPeer::make_transfer_coordinator(
                                {first_worker, last_worker}));
  auto request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->reserve_pd_receive(sequence));
  const auto operation = sequence->kv_state().pd_transfer();
  ASSERT_NE(operation, nullptr);
  EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(scheduler.register_prepared(request));
  const auto before_worker_returns = [&] {
    EXPECT_EQ(sequence->kv_state().pd_transfer(), operation);
    EXPECT_EQ(sequence->num_tokens(), 4u);
    EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
    EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks(),
              (std::vector<size_t>{2}));
    std::shared_ptr<Request> queued;
    EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
  };
  first_worker->on_pull = before_worker_returns;
  last_worker->on_pull = before_worker_returns;
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.remote_ids = {101, 102};
  ASSERT_TRUE(scheduler.decode_recv_first_generation(
      "req",
      /*reservation_id=*/"",
      Token(/*id=*/42),
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1, 2},
      /*src_addrs=*/{"remote-0", "remote-1"},
      /*source_mappings=*/{mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0));
  EXPECT_EQ(first_worker->pull_calls_, 1);
  EXPECT_EQ(last_worker->pull_calls_, 1);
  EXPECT_EQ(sequence->kv_state().pd_transfer(), nullptr);
  EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 4u);
  EXPECT_EQ(sequence->num_tokens(), 5u);
  EXPECT_EQ(sequence->tokens().back(), 42);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, request);
  engine.kv_cache_manager()->deallocate_without_cache(sequence);
}

TEST(PDSchedulerTest, CancelledPullRetainsDestinationsUntilEveryWorkerReturns) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto first_worker = std::make_shared<RecordingPullWorkerClient>();
  auto last_worker = std::make_shared<RecordingPullWorkerClient>();
  TestPDScheduler scheduler(&engine,
                            make_decode_options(),
                            PDSchedulerTestPeer::make_transfer_coordinator(
                                {first_worker, last_worker}));
  auto request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  KVCacheManager* pool = engine.kv_cache_manager();
  ASSERT_TRUE(engine.kv_cache_manager()->reserve_pd_receive(sequence));
  std::weak_ptr<PDCacheTransfer> operation = sequence->kv_state().pd_transfer();
  ASSERT_TRUE(scheduler.register_prepared(request));
  first_worker->on_pull = [&] {
    request->set_cancel();
    pool->deallocate_without_cache(sequence);
    EXPECT_FALSE(sequence->has_any_blocks());
    EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{2}));
    EXPECT_FALSE(operation.expired());
  };
  last_worker->on_pull = [&] {
    EXPECT_FALSE(operation.expired());
    EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{2}));
  };
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.remote_ids = {101, 102};
  EXPECT_FALSE(scheduler.decode_recv_first_generation(
      "req",
      /*reservation_id=*/"",
      Token(/*id=*/42),
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1, 2},
      /*src_addrs=*/{"remote-0", "remote-1"},
      /*source_mappings=*/{mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0));
  EXPECT_EQ(first_worker->pull_calls_, 1);
  EXPECT_EQ(last_worker->pull_calls_, 1);
  EXPECT_TRUE(operation.expired());
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0}));
  EXPECT_EQ(first_cache_size(*pool), 0u);
  EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence->num_tokens(), 4u);
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
}

TEST(PDSchedulerTest, GroupedPullAlignsActiveSwaSuffix) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto worker = std::make_shared<RecordingPullWorkerClient>();
  TestPDScheduler scheduler(
      &engine,
      make_decode_options(),
      PDSchedulerTestPeer::make_transfer_coordinator({worker}));
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  BlockManager::Options swa_options;
  swa_options.num_blocks(8).block_size(2);
  BlockManagerImpl swa_manager(swa_options);
  std::vector<Block> live_swa_blocks = swa_manager.allocate(2);
  std::vector<Block> logical_swa_blocks(2);
  logical_swa_blocks.insert(
      logical_swa_blocks.end(), live_swa_blocks.begin(), live_swa_blocks.end());
  sequence->add_blocks(BlockType::SWA, logical_swa_blocks);
  ASSERT_TRUE(engine.kv_cache_manager()->reserve_pd_receive(sequence));
  ASSERT_TRUE(scheduler.register_prepared(request));

  KVTransferMapping source_mapping;
  source_mapping.group_id = cache_group_id(BlockType::SWA);
  source_mapping.remote_ids = {101, 102};
  ASSERT_TRUE(scheduler.decode_recv_first_generation(
      "req",
      /*reservation_id=*/"",
      Token(/*id=*/42),
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1},
      /*src_addrs=*/{"remote"},
      /*source_mappings=*/{source_mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0));

  EXPECT_EQ(worker->pull_calls_, 1);
  EXPECT_EQ(worker->src_cluster_id_, 1u);
  EXPECT_EQ(worker->src_addr_, "remote");
  ASSERT_EQ(worker->pulled_mappings_.size(), 1U);
  EXPECT_EQ(worker->pulled_mappings_[0].group_id,
            cache_group_id(BlockType::SWA));
  EXPECT_EQ(
      worker->pulled_mappings_[0].local_ids,
      (std::vector<uint64_t>{static_cast<uint64_t>(live_swa_blocks[0].id()),
                             static_cast<uint64_t>(live_swa_blocks[1].id())}));
  EXPECT_EQ(worker->pulled_mappings_[0].remote_ids,
            (std::vector<uint64_t>{101, 102}));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  engine.kv_cache_manager()->deallocate(queued.get());
  queued->sequences()[0]->kv_state().erase_blocks(BlockType::SWA);
}

// Only the last device copy is controlled by the test. Reservation and
// FirstGeneration use the production RPC handlers on a loopback server.
class DelayedPageCopy final : public WorkerClient {
 public:
  void copy(uint64_t source, uint64_t destination) {
    entered.set_value();
    resume.get_future().wait();
    destination_pages.at(destination) = source_pages.at(source);
  }

  bool pull_kv_blocks(uint64_t,
                      const std::string&,
                      const std::vector<KVTransferMapping>& mappings) override {
    EXPECT_EQ(mappings.size(), 1u);
    if (mappings.size() != 1 || mappings.front().remote_ids.size() != 1 ||
        mappings.front().local_ids.size() != 1) {
      return false;
    }
    copy(mappings.front().remote_ids.front(),
         mappings.front().local_ids.front());
    return true;
  }

  std::vector<int32_t> source_pages = std::vector<int32_t>(8, -1);
  std::vector<int32_t> destination_pages = std::vector<int32_t>(8, -1);
  std::promise<void> entered;
  std::promise<void> resume;
};

TEST(PDSchedulerTest, PushMovesOnlyMissingPageBeforeDecodeAcceptsOnce) {
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore(
      [&] { XServiceClientTestPeer::set_initialized(initialized); });
  FakeEngine decode_engine(8, 2);
  auto worker = std::make_shared<DelayedPageCopy>();
  TestPDScheduler decode(
      &decode_engine,
      make_decode_options(),
      PDSchedulerTestPeer::make_transfer_coordinator({worker}));
  auto seed = make_request({1, 2});
  auto* pool = decode_engine.kv_cache_manager();
  auto* prefix = seed->sequences().front().get();
  ASSERT_TRUE(pool->allocate(prefix));
  finish_prefill(prefix);
  const auto shared_page = prefix->kv_state().blocks(BlockType::KV)[0].id();
  worker->destination_pages.at(shared_page) = 17;
  pool->deallocate(seed.get());

  PDService service(decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  ScopeGuard stop([&] {
    server.Stop(0);
    server.Join();
  });

  FakeEngine prefill_engine(8, 2);
  auto options = make_options();
  options.kv_cache_transfer_mode("PUSH");
  TestPDScheduler prefill(&prefill_engine, options);
  auto local = make_request({1, 2, 3, 4});
  local->state().decode_address = "decode";
  local->state().arrival_time = std::chrono::steady_clock::now();
  const int64_t server_ttft_count =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  local->state().output_func = [](const RequestOutput&) { return true; };
  ASSERT_TRUE(prefill.reserve_decode(
      *local, butil::endpoint2str(server.listen_address()).c_str()));
  auto* sequence = local->sequences().front().get();
  ASSERT_NE(sequence->kv_state().pd_transfer(), nullptr);
  prefill.admit_prefill(local);
  prefill_engine.forward = [&](BatchGroup& batch) {
    auto input = batch[0].prepare_forward_input(prefill_engine.model_args());
    const auto blocks = sequence->kv_state().blocks(BlockType::KV);
    CHECK_EQ(blocks.size(), 2u);
    worker->source_pages.at(blocks[0].id()) = 99;
    worker->source_pages.at(blocks[1].id()) = 23;
    // The model has produced its token. Its worker still owes the final write.
    sequence->append_token(Token(42));
    sequence->first_token() = RemoteToken{.token_id = 42};
    EXPECT_EQ(input.transfer_kv_infos.size(), 1u);
    const auto& mapping = input.transfer_kv_infos.at(0).mappings.at(0);
    EXPECT_EQ(mapping.local_ids.size(), 1u);
    EXPECT_EQ(mapping.remote_ids.size(), 1u);
    folly::Promise<std::vector<std::string>> written;
    KVTransferCompletion completion(written.getSemiFuture());
    std::thread writer([&] {
      worker->copy(mapping.local_ids.at(0), mapping.remote_ids.at(0));
      written.setValue(std::vector<std::string>{});
    });
    completion.wait({}, Device(torch::kCPU));
    writer.join();
    batch[0].process_sample_output(RawForwardOutput{},
                                   BatchOutputAction::IMMEDIATE);
    return ForwardOutput{};
  };

  auto entered = worker->entered.get_future();
  auto step = std::async(std::launch::async,
                         [&] { prefill.step(absl::ZeroDuration()); });
  const auto copy_started = entered.wait_for(std::chrono::seconds(5));
  std::shared_ptr<Request> queued;
  if (copy_started == std::future_status::ready) {
    EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 2u);
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count);
    EXPECT_FALSE(decode.pop_decode_request_for_test(&queued));
  }
  worker->resume.set_value();
  step.get();
  prefill.wait_prefill_completion(&decode);
  prefill.run_scheduler_tasks();
  ASSERT_EQ(copy_started, std::future_status::ready);
  ASSERT_TRUE(decode.pop_decode_request_for_test(&queued));
  const auto dst =
      queued->sequences().front()->kv_state().blocks(BlockType::KV);
  ASSERT_EQ(dst.size(), 2u);
  EXPECT_EQ(dst[0].id(), shared_page);
  EXPECT_EQ(worker->destination_pages.at(shared_page), 17);
  EXPECT_EQ(worker->destination_pages.at(dst[1].id()), 23);
  EXPECT_EQ(queued->sequences().front()->tokens().back(), 42);
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            server_ttft_count + 1);
  EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_FALSE(recv_first_generation(
      &decode, {}, 0, 0.1, 0.0, local->state().pd_reservation_id));
  pool->deallocate(queued.get());
  EXPECT_FALSE(decode.pop_decode_request_for_test(&queued));
}

TEST(PDSchedulerTest, FailedPullReleasesBlocksWithoutEnqueueingDecode) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto failed_worker =
      std::make_shared<RecordingPullWorkerClient>(/*pull_result=*/false);
  auto healthy_worker = std::make_shared<RecordingPullWorkerClient>();
  TestPDScheduler scheduler(&engine,
                            make_decode_options(),
                            PDSchedulerTestPeer::make_transfer_coordinator(
                                {failed_worker, healthy_worker}));
  KVCacheManager* pool = engine.kv_cache_manager();
  const auto free_before = pool->num_free_blocks();
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(pool->reserve_pd_receive(sequence));
  ASSERT_TRUE(scheduler.register_prepared(request));

  KVTransferMapping source_mapping;
  source_mapping.group_id = cache_group_id(BlockType::KV);
  source_mapping.remote_ids = {101, 102};
  EXPECT_FALSE(scheduler.decode_recv_first_generation(
      "req",
      /*reservation_id=*/"",
      Token(/*id=*/42),
      /*time_to_first_token_latency_seconds=*/0.1,
      /*upstream_elapsed_seconds=*/0.0,
      /*kv_cache_transfer_mode=*/"PULL",
      /*src_cluster_ids=*/{1, 2},
      /*src_addrs=*/{"remote-0", "remote-1"},
      /*source_mappings=*/{source_mapping},
      /*src_dp_size=*/1,
      /*src_dp_rank=*/0));

  EXPECT_EQ(failed_worker->pull_calls_, 1);
  EXPECT_EQ(healthy_worker->pull_calls_, 1);
  EXPECT_TRUE(scheduler.reservations_empty());
  EXPECT_FALSE(sequence->has_any_blocks());
  EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence->num_tokens(), 4u);
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0}));
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
}

TEST(PDSchedulerTest, FirstDecodeTokenLatencyIsNonNegative) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.register_prepared(request));

  EXPECT_TRUE(recv_first_generation(&scheduler));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  // Base rebuilt in decode_recv_first_generation must not sit in the future:
  // pre-fix it was created_time + ttft (~now+100ms), yielding a negative ITL.
  int64_t first_itl = queued->sequences()[0]->tbt(absl::Now());
  EXPECT_GE(first_itl, 0);
}

TEST(PDSchedulerTest, DecodeLatencyIncludesPrefillTtft) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.register_prepared(request));

  constexpr double kPrefillTtftSeconds = 10.0;
  EXPECT_TRUE(recv_first_generation(
      &scheduler, {}, /*num_cached_tokens=*/0, kPrefillTtftSeconds));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_GE(queued->end_to_end_latency_seconds(), kPrefillTtftSeconds);
  EXPECT_LT(queued->elapsed_seconds(), kPrefillTtftSeconds);
}

TEST(PDSchedulerTest, DecodeLatencyUsesCumulativeUpstreamElapsed) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.register_prepared(request));

  constexpr double kTtftSeconds = 2.0;
  constexpr double kUpstreamElapsedSeconds = 10.0;
  EXPECT_TRUE(recv_first_generation(&scheduler,
                                    {},
                                    /*num_cached_tokens=*/0,
                                    kTtftSeconds,
                                    kUpstreamElapsedSeconds));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_DOUBLE_EQ(
      queued->sequences()[0]->time_to_first_token_latency_seconds(),
      kTtftSeconds);
  EXPECT_GE(queued->end_to_end_latency_seconds(), kUpstreamElapsedSeconds);
  EXPECT_LT(queued->elapsed_seconds(), kTtftSeconds);

  queued->sequences()[0]->append_token(Token(43));
  queued->sequences()[0]->append_token(Token(44));
  queued->sequences()[0]->append_token(Token(45));
  const size_t generated_tokens =
      queued->sequences()[0]->num_generated_tokens();
  ASSERT_EQ(generated_tokens, 4U);
  const double generation_latency_seconds =
      queued->end_to_end_latency_seconds() - kTtftSeconds;
  const double average_tpot_milliseconds =
      generation_latency_seconds * 1000.0 / (generated_tokens - 1);
  EXPECT_GE(average_tpot_milliseconds,
            (kUpstreamElapsedSeconds - kTtftSeconds) * 1000.0 /
                (generated_tokens - 1));
}

TEST(PDSchedulerTest, PreservesPrefillCachedTokensOnDecodeRequest) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.register_prepared(request));

  ASSERT_TRUE(recv_first_generation(&scheduler, {}, /*num_cached_tokens=*/2));

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued->num_prefix_cache_tokens(), 2u);
}

TEST(PDSchedulerTest, MissingServiceMetadataFailsBeforeDecodeLookup) {
  for (const auto& [service_id, address] :
       std::vector<std::pair<std::string, std::string>>{
           {"service-id", ""}, {"", "127.0.0.1:1"}, {"", ""}}) {
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    auto options = make_options();
    options.request_queue_size(1);
    TestPDScheduler scheduler(&engine, options);
    auto request = make_request(
        {1, 2}, "invalid", false, false, false, 4, service_id, address);
    request->state().decode_address = "127.0.0.1:1";
    std::promise<Status> error;
    auto status = error.get_future();
    request->state().output_func = [&error](const RequestOutput& output) {
      error.set_value(output.status.value());
      return true;
    };
    ASSERT_TRUE(scheduler.add_request(request));
    {
      std::thread dispatcher([&scheduler] { scheduler.dispatch_requests(); });
      ScopeGuard stop_dispatch([&scheduler, &dispatcher] {
        scheduler.stop_dispatch_for_test();
        dispatcher.join();
      });
      ASSERT_EQ(status.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
      EXPECT_EQ(status.get().code(), StatusCode::INVALID_ARGUMENT);
    }
    scheduler.wait_for_responses();
    auto next = make_request({3, 4}, "next");
    EXPECT_TRUE(scheduler.add_request(next));
  }
}

TEST(PDSchedulerTest, DecodeRetainsFirstTokenWithGlobalPdDisabled) {
  DisaggPDConfig& config = DisaggPDConfig::get_instance();
  const bool previous_enabled = config.enable_disagg_pd();
  ScopeGuard restore_config([&] { config.enable_disagg_pd(previous_enabled); });
  config.enable_disagg_pd(false);
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_decode_options());
  PDServiceImpl service(scheduler);
  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-first-token");
  wire_request.add_prompt_tokens(1);
  wire_request.set_seq_capacity(16);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(8);
  wire_request.set_max_context_len(16);
  wire_request.set_vocab_size(8);
  wire_request.set_repetition_penalty(1.0F);
  wire_request.set_eos_token_id(7);
  wire_request.set_logprobs(true);
  wire_request.set_top_logprobs(2);
  auto request = scheduler.admit_decode_request(service, wire_request);
  ASSERT_NE(request, nullptr);

  Sequence& sequence = *request->sequences().front();
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  std::vector<int64_t> top_tokens = {3, 4};
  std::vector<float> top_logprobs = {-0.25F, -1.5F};
  Token first_token(3);
  first_token.logprob = -0.25F;
  first_token.top_tokens = top_tokens;
  first_token.top_logprobs = top_logprobs;
  sequence.append_token(first_token);
  sequence.append_token(Token(5));

  ASSERT_TRUE(sequence.first_token().has_value());
  const RemoteToken& retained = sequence.first_token().value();
  EXPECT_EQ(retained.token_id, 3);
  ASSERT_TRUE(retained.token_logprob.has_value());
  EXPECT_FLOAT_EQ(retained.token_logprob.value(), -0.25F);
  EXPECT_EQ(retained.token_top_tokens, top_tokens);
  EXPECT_EQ(retained.token_top_logprobs, top_logprobs);
}

TEST(PDSchedulerTest, DecodeBuildsMinimumLengthLogitsBias) {
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  PDScheduler::Options options = make_decode_options();
  TestPDScheduler scheduler(&engine, options);
  PDServiceImpl service(scheduler);
  for (const uint32_t minimum : {0u, 3u}) {
    SCOPED_TRACE(minimum);
    proto::DisaggRequest wire_request;
    wire_request.set_req_id("decode-min-tokens");
    wire_request.add_prompt_tokens(1);
    wire_request.set_seq_capacity(16);
    wire_request.set_n(1);
    wire_request.set_best_of(1);
    wire_request.set_max_tokens(8);
    wire_request.set_max_context_len(16);
    wire_request.set_vocab_size(8);
    wire_request.set_min_tokens(minimum);
    wire_request.set_repetition_penalty(1.0f);
    wire_request.set_eos_token_id(7);
    wire_request.add_all_stop_token_ids(7);
    auto request = scheduler.admit_decode_request(service, wire_request);
    ASSERT_NE(request, nullptr);
    EXPECT_EQ(request->state().sampling_param.min_tokens, minimum);

    SamplingInputBuilder builder;
    builder.append(*request->sequences().front(), /*token_index=*/0);
    const SamplingParameters input = std::move(builder).build();
    EXPECT_FALSE(input.min_token_ids().defined());
    EXPECT_FALSE(input.min_tokens_remaining().defined());
    EXPECT_EQ(input.logits_bias().defined(), minimum > 0);
    if (input.logits_bias().defined()) {
      EXPECT_EQ(input.logits_bias()[0][7].item<float>(),
                -std::numeric_limits<float>::infinity());
    }
  }
}

TEST(PDSchedulerTest, DecodeOutputCallbacksOutliveRpcService) {
  DistributedConfig& config = DistributedConfig::get_instance();
  const std::string previous_protocol = config.xservice_rpc_protocol();
  ScopeGuard restore_protocol([&config, previous_protocol] {
    config.xservice_rpc_protocol(previous_protocol);
  });
  config.xservice_rpc_protocol("baidu_std");

  class GenerationService final : public xllm_service::proto::XllmRpcService {
   public:
    GenerationService() { requests_.reserve(2); }

    void Generations(google::protobuf::RpcController* /*controller*/,
                     const proto::DisaggStreamGenerations* request,
                     proto::StatusSet* response,
                     google::protobuf::Closure* done) override {
      brpc::ClosureGuard done_guard(done);
      std::lock_guard<std::mutex> lock(mutex_);
      requests_.emplace_back(*request);
      for (const auto& generation : request->gens()) {
        response->add_all_status()->set_ok(generation.req_id() != "rejected");
      }
    }

    std::vector<proto::DisaggStreamGenerations> requests() {
      std::lock_guard<std::mutex> lock(mutex_);
      return requests_;
    }

   private:
    std::mutex mutex_;
    std::vector<proto::DisaggStreamGenerations> requests_;
  } service;

  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  ScopeGuard stop_server([&server] {
    server.Stop(/*timeout_ms=*/0);
    server.Join();
  });
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_decode_options());
  std::shared_ptr<Request> request;
  {
    auto rpc_service = std::make_unique<PDServiceImpl>(scheduler);
    proto::DisaggRequest wire_request;
    wire_request.set_req_id("retained");
    wire_request.set_service_req_id("service-retained");
    wire_request.set_source_xservice_addr(address);
    wire_request.add_prompt_tokens(1);
    wire_request.set_seq_capacity(16);
    wire_request.set_n(1);
    wire_request.set_best_of(1);
    wire_request.set_max_tokens(8);
    wire_request.set_max_context_len(16);
    wire_request.set_vocab_size(8);
    wire_request.set_repetition_penalty(1.0f);
    wire_request.set_eos_token_id(7);
    request = scheduler.admit_decode_request(*rpc_service, wire_request);
    ASSERT_NE(request, nullptr);
  }

  // Queued outputs retain the request after its RPC service is destroyed.
  RequestOutput output;
  output.request_id = request->request_id();
  output.service_request_id = request->service_request_id();
  output.target_xservice_addr = request->source_xservice_addr();
  EXPECT_TRUE(request->state().output_func(output));
  RequestOutput rejected = output;
  rejected.request_id = "rejected";
  EXPECT_EQ(request->state().outputs_func({output, rejected}),
            (std::vector<bool>{true, false}));

  const auto received = service.requests();
  ASSERT_EQ(received.size(), 2);
  ASSERT_EQ(received[0].gens_size(), 1);
  EXPECT_EQ(received[0].gens(0).req_id(), "retained");
  EXPECT_EQ(received[0].gens(0).service_req_id(), "service-retained");
  ASSERT_EQ(received[1].gens_size(), 2);
  EXPECT_EQ(received[1].gens(0).req_id(), "retained");
  EXPECT_EQ(received[1].gens(1).req_id(), "rejected");
}

TEST(PDSchedulerTest, DecodeRejectsMalformedMetadataBeforeKvAllocation) {
  // This rejection must not need an actual service connection or KV allocation.
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  PDServiceOptions options;
  options.enable_response_formatting = true;
  PDServiceImpl service(scheduler, options);
  for (int32_t invalid_field = 0; invalid_field < 4; ++invalid_field) {
    proto::DisaggRequests requests;
    auto* request = requests.add_reqs();
    request->set_req_id("invalid");
    request->set_source_xservice_addr("127.0.0.1:1");
    request->set_service_req_id("attempt");
    if (invalid_field == 0 || invalid_field == 2) {
      request->clear_source_xservice_addr();
    }
    if (invalid_field == 1 || invalid_field == 2) {
      request->clear_service_req_id();
    }
    if (invalid_field == 3) {
      request->set_response_type(
          static_cast<proto::CompletionResponseType>(99));
    }
    proto::DisaggResponses responses;
    service.decode_recv_new_requests(&requests, &responses);
    ASSERT_EQ(responses.resps_size(), 1);
    EXPECT_EQ(responses.resps(0).status_code(),
              kDecodeAddNewInvalidRequestStatusCode);
    EXPECT_TRUE(scheduler.reservations_empty());
  }
}

TEST(PDSchedulerTest, LocalInstanceLeavesPdResponseFormattingDisabled) {
  Options options;
  options.tool_call_parser("qwen25").reasoning_parser("qwen3");
  const PDServiceOptions response =
      make_pd_service_options(options, ModelArgs{});
  EXPECT_FALSE(response.enable_response_formatting);
  EXPECT_TRUE(response.tool_parser_format.empty());
  EXPECT_TRUE(response.reasoning_parser_format.empty());
  EXPECT_TRUE(response.system_fingerprint.empty());
}

class PDServiceResponseTest : public ::testing::TestWithParam<
                                  std::tuple<std::string, bool, std::string>> {
};

TEST_P(PDServiceResponseTest, DecodeFormatsResponseWithInstanceConfiguration) {
  const auto& [backend, stream, response_kind] = GetParam();
  const std::string service_address = "127.0.0.1:1";
  const auto previous_address =
      XServiceClientTestPeer::set_master_address(service_address);
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client([&] {
    XServiceClientTestPeer::set_initialized(initialized);
    XServiceClientTestPeer::set_master_address(previous_address);
  });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_decode_options());
  Options options;
  options.backend(backend)
      .enable_disagg_pd(true)
      .tool_call_parser("qwen25")
      .reasoning_parser("qwen3");
  PDServiceImpl service(scheduler,
                        make_pd_service_options(options, engine.model_args()));

  proto::DisaggRequest wire_request;
  wire_request.set_req_id("decode-response");
  wire_request.set_service_req_id("service-response");
  wire_request.set_source_xservice_addr(service_address);
  wire_request.set_model("model");
  wire_request.add_prompt_tokens(1);
  wire_request.set_seq_capacity(16);
  wire_request.set_n(1);
  wire_request.set_best_of(1);
  wire_request.set_max_tokens(8);
  wire_request.set_max_context_len(16);
  wire_request.set_vocab_size(8);
  wire_request.set_repetition_penalty(1.0f);
  wire_request.set_eos_token_id(7);
  wire_request.set_stream(stream);
  wire_request.mutable_stream_options()->set_include_usage(true);
  wire_request.set_response_type(response_kind == "completion"
                                     ? proto::TEXT_COMPLETION
                                     : proto::CHAT_COMPLETION);
  if (response_kind == "tools") {
    auto* tool = wire_request.add_tools();
    tool->set_type("function");
    tool->mutable_function()->set_name("weather");
    wire_request.set_tool_choice("auto");
    (*wire_request.mutable_chat_template_kwargs()
          ->mutable_fields())["enable_thinking"]
        .set_bool_value(false);
  }
  auto request = scheduler.admit_decode_request(service, wire_request);
  ASSERT_NE(request, nullptr);
  const auto& formatter = request->state().response_formatter;
  ASSERT_TRUE(formatter);

  RequestOutput output;
  output.finished = true;
  output.usage = Usage{1, 1, 2, 0};
  output.outputs.emplace_back();
  output.outputs.back().index = 0;
  output.outputs.back().finish_reason = "stop";
  if (response_kind == "tools") {
    output.outputs.back().text =
        "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}"
        "\n</tool_call>";
  } else {
    output.outputs.back().text =
        response_kind == "reasoning" ? "<think>why</think>answer" : "answer";
  }
  std::optional<ServiceGenerationOutput> formatted;
  ASSERT_TRUE((*formatter)(output, /*http=*/true, &formatted));
  ASSERT_TRUE(formatted.has_value());
  EXPECT_TRUE(formatted->finished);
  SCOPED_TRACE(formatted->payload);

  std::vector<nlohmann::json> frames;
  if (stream) {
    EXPECT_TRUE(formatted->payload.ends_with("data: [DONE]\n\n"));
    size_t offset = 0;
    for (size_t end = formatted->payload.find("\n\n", offset);
         end != std::string::npos;
         end = formatted->payload.find("\n\n", offset)) {
      const std::string frame = formatted->payload.substr(offset, end - offset);
      offset = end + 2;
      if (frame == "data: [DONE]") {
        break;
      }
      frames.emplace_back(nlohmann::json::parse(frame.substr(6)));
    }
  } else {
    frames.emplace_back(nlohmann::json::parse(formatted->payload));
  }
  ASSERT_FALSE(frames.empty());
  EXPECT_EQ(
      frames.back()["system_fingerprint"],
      api_service::openai_system_fingerprint(options, &engine.model_args()));
  EXPECT_EQ(frames.back()["usage"]["total_tokens"], 2);
  std::string content;
  std::string reasoning;
  std::string function_name;
  std::string arguments;
  for (const auto& frame : frames) {
    for (const auto& choice : frame["choices"]) {
      if (response_kind == "completion") {
        content += choice["text"].get<std::string>();
        continue;
      }
      const auto& message = choice[stream ? "delta" : "message"];
      const auto content_field = message.find("content");
      if (content_field != message.end() && content_field->is_string()) {
        content += content_field->get<std::string>();
      }
      if (message.contains("reasoning") && message["reasoning"].is_string()) {
        reasoning += message["reasoning"].get<std::string>();
      }
      if (message.contains("tool_calls")) {
        for (const auto& call : message["tool_calls"]) {
          function_name += call["function"].value("name", "");
          arguments += call["function"].value("arguments", "");
        }
      }
    }
  }
  if (response_kind == "tools") {
    EXPECT_EQ(function_name, "weather");
    EXPECT_EQ(nlohmann::json::parse(arguments)["city"], "Paris");
  } else {
    EXPECT_EQ(content, "answer");
    EXPECT_EQ(reasoning, response_kind == "reasoning" ? "why" : "");
  }
}

INSTANTIATE_TEST_SUITE_P(
    GenerationBackends,
    PDServiceResponseTest,
    ::testing::Combine(::testing::Values("llm", "vlm"),
                       ::testing::Bool(),
                       ::testing::Values("completion", "reasoning", "tools")));

TEST(PDSchedulerTest, TemporaryDecodeBlockPressureIsNotPermanent) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  KVCacheManager* block_manager = engine.kv_cache_manager();
  std::shared_ptr<Request> holder = make_request({1, 2, 3, 4, 5, 6});
  ASSERT_TRUE(block_manager->allocate(holder->sequences()[0].get()));
  std::shared_ptr<Request> request = make_request({7, 8});
  Sequence* sequence = request->sequences()[0].get();

  EXPECT_FALSE(scheduler.reserve_decode_destination(request).hasValue());
  EXPECT_FALSE(scheduler.exceeds_decode_capacity(sequence));

  block_manager->deallocate(holder.get());
}

TEST(PDSchedulerTest, DecodeAllocationUsesInstanceMemoryThreshold) {
  auto& config = SchedulerConfig::get_instance();
  const double original_threshold =
      config.prefill_scheduling_memory_usage_threshold();
  ScopeGuard restore_threshold([&config, original_threshold] {
    config.prefill_scheduling_memory_usage_threshold(original_threshold);
  });
  for (const bool admit : {false, true}) {
    SCOPED_TRACE(admit);
    config.prefill_scheduling_memory_usage_threshold(admit ? 0.0 : 1.0);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    KVCacheManager* block_manager = engine.kv_cache_manager();
    auto holder = make_request({1, 2, 3, 4});
    ASSERT_TRUE(block_manager->allocate(holder->sequences()[0].get()));
    const double utilization = block_manager->kv_cache_utilization();
    ASSERT_GT(utilization, 0.0);
    ASSERT_LT(utilization, 1.0);
    auto options = make_decode_options();
    options.prefill_scheduling_memory_usage_threshold(admit ? 1.0
                                                            : utilization);
    TestPDScheduler scheduler(&engine, options);
    auto request = make_request({5, 6});
    Sequence* sequence = request->sequences()[0].get();
    const auto used_before = block_manager->num_used_blocks();

    auto destination = scheduler.reserve_decode_destination(request);
    ASSERT_EQ(destination.hasValue(), admit);

    if (admit) {
      EXPECT_EQ(block_manager->num_used_blocks()[0], used_before[0] + 1);
    } else {
      EXPECT_EQ(block_manager->num_used_blocks(), used_before);
      EXPECT_FALSE(sequence->kv_state().has_any_blocks());
    }
    if (destination.hasValue()) {
      scheduler.run_with_releases([&] { destination->reset(); });
    }
    block_manager->deallocate(holder.get());
  }
}

TEST(PDSchedulerTest, OversizedDecodePromptIsPermanent) {
  FakeEngine engine(/*num_blocks=*/4, /*block_size=*/2);
  TestPDScheduler scheduler(&engine, make_options());
  KVCacheManager* block_manager = engine.kv_cache_manager();
  std::shared_ptr<Request> request = make_request({1, 2, 3, 4, 5, 6, 7});
  Sequence* sequence = request->sequences()[0].get();

  EXPECT_FALSE(scheduler.reserve_decode_destination(request).hasValue());
  EXPECT_TRUE(scheduler.exceeds_decode_capacity(sequence));

  block_manager->deallocate(request.get());
}

TEST(PDSchedulerTest, InvalidPrefillCachedTokensFallBackToZero) {
  for (int32_t num_cached_tokens : {-1, 5}) {
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    TestPDScheduler scheduler(&engine, make_options());
    std::shared_ptr<Request> request = make_request({1, 2, 3, 4});
    Sequence* sequence = request->sequences()[0].get();
    ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    ASSERT_TRUE(scheduler.register_prepared(request));

    ASSERT_TRUE(recv_first_generation(&scheduler, {}, num_cached_tokens));

    std::shared_ptr<Request> queued;
    ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
    EXPECT_EQ(queued->num_prefix_cache_tokens(), 0u);
  }
}

TEST(PDSchedulerTest, EmptyOverlapOutputPreservesLatencyClock) {
  for (int32_t num_speculative_tokens : {0, 3}) {
    SCOPED_TRACE(num_speculative_tokens);
    FakeEngine engine(
        /*num_blocks=*/8, /*block_size=*/2, num_speculative_tokens);
    PDScheduler::Options options = make_options();
    options.enable_schedule_overlap(true)
        .enable_chunked_prefill(true)
        .num_speculative_tokens(num_speculative_tokens);
    TestPDScheduler scheduler(&engine, options);
    std::shared_ptr<Request> request =
        make_request({1, 2, 3, 4}, "req", /*enable_schedule_overlap=*/true);
    Sequence* sequence = request->sequences().front().get();
    sequence->kv_state().set_kv_cache_tokens_num(2);
    ASSERT_TRUE(sequence->is_chunked_prefill_stage());
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    sequence->append_token(Token(-1));
    ASSERT_EQ(sequence->stage(), SequenceStage::DECODE);
    ASSERT_EQ(sequence->generated_tokens_since_latency(), 0u);
    const absl::Time start = absl::Now() - absl::Seconds(10);
    sequence->tbt_microseconds(start);
    std::vector<Sequence*> sequences = {sequence};
    std::vector<int64_t> ttft;
    std::vector<int64_t> tbt;

    scheduler.update_metrics(sequences);
    scheduler.update_metrics(sequences);
    scheduler.get_latency_metrics(ttft, tbt);
    EXPECT_TRUE(ttft.empty());
    EXPECT_TRUE(tbt.empty());
    EXPECT_DOUBLE_EQ(sequence->time_to_first_token_latency_seconds(), 0.0);
    EXPECT_EQ(sequence->tbt_microseconds(start + absl::Seconds(7)), 7000000);

    sequence->update_last_step_token(Token(10), /*token_offset=*/0);
    ASSERT_TRUE(sequence->is_first_token());
    scheduler.update_metrics(sequences);
    scheduler.get_latency_metrics(ttft, tbt);
    ASSERT_EQ(ttft.size(), 1u);
    EXPECT_GE(ttft.front(), 3000);
    EXPECT_TRUE(tbt.empty());
    EXPECT_GE(sequence->time_to_first_token_latency_seconds(), 3.0);
    EXPECT_EQ(sequence->generated_tokens_since_latency(), 0u);
    scheduler.update_metrics(sequences);
    scheduler.get_latency_metrics(ttft, tbt);
    EXPECT_TRUE(ttft.empty());
    EXPECT_TRUE(tbt.empty());

    sequence->append_token(Token(-1));
    sequence->update_last_step_token(Token(11), /*token_offset=*/0);
    ASSERT_FALSE(sequence->is_first_token());
    scheduler.update_metrics(sequences);
    scheduler.get_latency_metrics(ttft, tbt);
    EXPECT_TRUE(ttft.empty());
    EXPECT_EQ(tbt.size(), 1u);
    scheduler.update_metrics(sequences);
    scheduler.get_latency_metrics(ttft, tbt);
    EXPECT_TRUE(ttft.empty());
    EXPECT_TRUE(tbt.empty());
  }
}

TEST(PDSchedulerTest, StructuredOutputFieldsPreserveWireTags) {
  proto::DisaggRequest request;
  request.set_include_stop_str_in_output(true);
  request.set_json_object(true);
  request.set_json_reasoning_enabled(true);

  std::string serialized;
  ASSERT_TRUE(request.SerializeToString(&serialized));

  proto::DisaggRequest decoded;
  ASSERT_TRUE(decoded.ParseFromString(serialized));
  EXPECT_TRUE(decoded.include_stop_str_in_output());
  EXPECT_TRUE(decoded.json_object());
  EXPECT_TRUE(decoded.json_reasoning_enabled());
  EXPECT_EQ(proto::DisaggRequest::kIncludeStopStrInOutputFieldNumber, 39);
  EXPECT_EQ(proto::DisaggRequest::kJsonObjectFieldNumber, 40);
  EXPECT_EQ(proto::DisaggRequest::kJsonReasoningEnabledFieldNumber, 41);
}

TEST(PDSchedulerTest, GenerationLatencyFieldsPreserveWireTags) {
  proto::DisaggGenerationsRequest request;
  request.set_upstream_elapsed_seconds(12.5);
  proto::RemoteToken* token = request.add_tokens();
  token->set_time_to_first_token_latency_seconds(2.5);

  std::string serialized;
  ASSERT_TRUE(request.SerializeToString(&serialized));

  proto::DisaggGenerationsRequest decoded;
  ASSERT_TRUE(decoded.ParseFromString(serialized));
  ASSERT_TRUE(decoded.has_upstream_elapsed_seconds());
  EXPECT_DOUBLE_EQ(decoded.upstream_elapsed_seconds(), 12.5);
  ASSERT_EQ(decoded.tokens_size(), 1);
  EXPECT_DOUBLE_EQ(decoded.tokens(0).time_to_first_token_latency_seconds(),
                   2.5);
  EXPECT_EQ(proto::DisaggGenerationsRequest::kUpstreamElapsedSecondsFieldNumber,
            21);
  EXPECT_EQ(proto::RemoteToken::kTimeToFirstTokenLatencySecondsFieldNumber, 6);
}

TEST(PDSchedulerTest, LocalFailureReturnsDecodeReservation) {
  FakeEngine decode_engine(/*num_blocks=*/16,
                           /*block_size=*/2,
                           /*num_speculative_tokens=*/1);
  TestPDScheduler decode(&decode_engine, make_mtp_decode_options());
  auto remote = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  auto* pool = decode_engine.kv_cache_manager();
  const auto free_before = pool->num_free_blocks();
  auto remote_destination = decode.reserve_decode_destination(remote);
  ASSERT_TRUE(remote_destination.hasValue());
  remote->state().pd_reservation_id = "reservation";
  ASSERT_TRUE(decode.register_reserved(std::move(*remote_destination)));
  ASSERT_GE(remote->sequences()[0]->get_embedding_block_id(), 0);

  ReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);

  FakeEngine prefill_engine(/*num_blocks=*/2, /*block_size=*/2);
  TestPDScheduler prefill(&prefill_engine, make_options());
  auto local = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  TransferKVInfo info;
  info.request_id = local->request_id();
  info.remote_instance_info.rpc_address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  local->state().pd_reservation_id = "reservation";
  local->state().decode_rpc_address = info.remote_instance_info.rpc_address;
  local->sequences()[0]->kv_state().start_pd_send(std::move(info));
  local->state().output_func = [](const RequestOutput&) { return true; };
  prefill.admit_prefill(local);
  auto batch = prefill.prepare_batch();
  EXPECT_TRUE(batch[0].empty());
  prefill.wait_notifications(&decode);

  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(service.calls, 1);
  EXPECT_EQ(pool->num_used_blocks()[0], 0u);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(remote->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_EQ(first_cache_size(*pool), 0u);
  server.Stop(0);
  server.Join();
}
TEST(PDSchedulerTest, PendingReleaseDoesNotDelayFirstGeneration) {
  FakeEngine decode_engine(/*num_blocks=*/16, /*block_size=*/2);
  TestPDScheduler decode(&decode_engine, make_decode_options());
  auto remote_failed = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "failed");
  remote_failed->state().pd_reservation_id = "failed-reservation";
  auto remote_failed_destination =
      decode.reserve_decode_destination(remote_failed);
  ASSERT_TRUE(remote_failed_destination.hasValue());
  ASSERT_TRUE(decode.register_reserved(std::move(*remote_failed_destination)));
  auto remote_healthy = make_request({11, 12}, "healthy");
  remote_healthy->state().stream = true;
  remote_healthy->state().output_func = [](const RequestOutput&) {
    return true;
  };
  remote_healthy->state().pd_reservation_id = "healthy-reservation";
  auto remote_healthy_destination =
      decode.reserve_decode_destination(remote_healthy);
  ASSERT_TRUE(remote_healthy_destination.hasValue());
  ASSERT_TRUE(decode.register_reserved(std::move(*remote_healthy_destination)));

  DelayedReservationService service(&decode);
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);

  FakeEngine prefill_engine(/*num_blocks=*/4, /*block_size=*/2);
  auto options = make_options();
  options.enable_chunked_prefill(false).kv_cache_transfer_mode("PUSH");
  TestPDScheduler prefill(&prefill_engine, options);
  auto local_failed = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "failed");
  local_failed->state().pd_reservation_id = "failed-reservation";
  local_failed->state().decode_rpc_address = address;
  local_failed->state().output_func = [](const RequestOutput&) { return true; };
  auto release_started = service.release_started();
  prefill.admit_prefill(local_failed);
  EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  // Always resume the deferred server RPCs below, including on test failure.
  EXPECT_EQ(release_started.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);

  auto local_healthy = make_request({11, 12}, "healthy");
  local_healthy->state().stream = true;
  local_healthy->state().arrival_time =
      std::chrono::steady_clock::now() - std::chrono::seconds(3);
  const int64_t server_ttft_count =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  service.before_first_generation_ack = [&] {
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count);
  };
  local_healthy->state().decode_rpc_address = address;
  local_healthy->state().pd_reservation_id = "healthy-reservation";
  prefill.admit_prefill(local_healthy);
  auto batch = prefill.prepare_batch();
  EXPECT_FALSE(batch[0].empty());
  if (!batch[0].empty()) {
    finish_prefill(local_healthy->sequences()[0].get());
    // Supply the engine's PD output without enabling global PD configuration.
    local_healthy->sequences()[0]->first_token() = RemoteToken{.token_id = 999};
    prefill.prefill_send_first_generation();
  }
  auto prefill_done = prefill.prefill_completion();
  const std::future_status status =
      prefill_done.wait_for(std::chrono::seconds(1));
  EXPECT_EQ(status, std::future_status::ready);
  std::shared_ptr<Request> queued;
  if (status == std::future_status::ready) {
    prefill.run_scheduler_tasks();
    EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
              server_ttft_count + 1);
    EXPECT_FALSE(remote_healthy->record_server_first_token());
    decode.pop_decode_request_for_test(&queued);
    EXPECT_EQ(queued, remote_healthy);
    EXPECT_EQ(remote_healthy->sequences()[0]->num_generated_tokens(), 1u);
    EXPECT_EQ(prefill_engine.kv_cache_manager()->num_used_blocks()[0], 0u);
    EXPECT_FALSE(decode.reservations_empty());
  }

  decode.run_with_releases([&] { service.resume_releases(); });
  prefill.wait_notifications(&decode);
  EXPECT_EQ(
      prefill.wait_for_ready(prefill_done, std::chrono::seconds(5), &decode),
      std::future_status::ready);
  prefill_done.get();
  EXPECT_TRUE(decode.reservations_empty());
  if (queued == nullptr) {
    decode.pop_decode_request_for_test(&queued);
  }
  decode_engine.kv_cache_manager()->deallocate_without_cache(
      remote_healthy->sequences()[0].get());
  server.Stop(0);
  server.Join();
}

TEST(PDSchedulerTest, FailedFirstGenerationDoesNotRecordServerTtft) {
  FakeEngine decode_engine(/*num_blocks=*/4, /*block_size=*/2);
  TestPDScheduler decode(&decode_engine, make_decode_options());
  // The Decode side has no reservation, so it rejects FirstGeneration.
  DelayedReservationService service(&decode);
  service.resume_releases();
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);

  FakeEngine prefill_engine(/*num_blocks=*/4, /*block_size=*/2);
  auto options = make_options();
  options.enable_chunked_prefill(false).kv_cache_transfer_mode("PUSH");
  TestPDScheduler prefill(&prefill_engine, options);
  auto request = make_request({11, 12});
  request->state().arrival_time =
      std::chrono::steady_clock::now() - std::chrono::seconds(3);
  request->state().pd_reservation_id = "missing-reservation";
  request->state().decode_rpc_address = address;
  request->state().output_func = [](const RequestOutput&) { return true; };
  const int64_t server_ttft_count =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  prefill.admit_prefill(request);
  ASSERT_FALSE(prefill.prepare_batch()[0].empty());
  finish_prefill(request->sequences()[0].get());
  request->sequences()[0]->first_token() = RemoteToken{.token_id = 999};
  prefill.prefill_send_first_generation();
  prefill.wait_prefill_completion();
  prefill.wait_notifications();
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            server_ttft_count);
  EXPECT_EQ(prefill_engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  server.Stop(0);
  server.Join();
}

namespace {
class ReservationTest : public ::testing::Test {
 protected:
  FakeEngine engine_{/*num_blocks=*/16,
                     /*block_size=*/2,
                     /*num_speculative_tokens=*/1,
                     /*dp_size=*/2};
  TestPDScheduler decode_{&engine_, make_mtp_decode_options(/*dp_size=*/2)};
  ReservationService service_{&decode_};
  brpc::Server server_;
  const EagleDraftInput eagle_draft_input_{
      torch::tensor(/*values=*/{43}, /*options=*/torch::kInt),
      torch::tensor(/*values=*/{{1.0f}}),
      {}};

  void SetUp() override {
    ASSERT_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);
  }

  void TearDown() override {
    server_.Stop(0);
    server_.Join();
  }

  std::shared_ptr<Request> reserve(
      const std::string& id = "req",
      const std::string& identity = "reservation") {
    auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, id);
    request->state().pd_reservation_id = identity;
    auto request_destination = decode_.reserve_decode_destination(request);
    CHECK(request_destination.hasValue());
    CHECK(decode_.register_reserved(std::move(*request_destination)));
    return request;
  }

  std::shared_ptr<Request> accepted(const std::string& id = "req") {
    auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8}, id);
    request->state().pd_reservation_id = "reservation";
    request->state().decode_rpc_address =
        "127.0.0.1:" + std::to_string(server_.listen_address().port);
    request->state().output_func = [](const RequestOutput&) { return true; };
    return request;
  }

  void fail_prefill() {
    FakeEngine engine(/*num_blocks=*/2, /*block_size=*/2);
    auto options = make_options();
    options.enable_chunked_prefill(false);
    TestPDScheduler prefill(&engine, options);
    auto request = accepted();
    std::promise<Status> error;
    auto status = error.get_future();
    request->state().output_func = [&error](const RequestOutput& output) {
      error.set_value(output.status.value());
      return true;
    };
    prefill.admit_prefill(request);
    EXPECT_TRUE(prefill.prepare_batch()[0].empty());
    prefill.wait_notifications(&decode_);
    EXPECT_EQ(status.get().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_TRUE(request->state().decode_rpc_address.empty());
    EXPECT_EQ(engine.kv_cache_manager()->num_used_blocks()[0], 0u);
  }
};
}  // namespace

TEST_F(ReservationTest, ImageHandoffReleasesReservationOnLegacyDecodeReply) {
  class Gateway final : public xllm_service::proto::XllmRpcService {
   public:
    std::string decode_address;
    void GetInstanceInfo(google::protobuf::RpcController*,
                         const xllm_service::proto::InstanceID* request,
                         xllm_service::proto::InstanceMetaInfo* response,
                         google::protobuf::Closure* done) override {
      brpc::ClosureGuard guard(done);
      response->set_name(request->name());
      response->set_type(xllm_service::proto::InstanceType::DECODE);
      response->set_rpc_address(decode_address);
      response->set_dp_size(1);
      response->add_cluster_ids(2);
    }
  } gateway;
  gateway.decode_address =
      butil::endpoint2str(server_.listen_address()).c_str();
  brpc::Server registry;
  ASSERT_EQ(registry.AddService(&gateway, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(registry.Start("127.0.0.1:0", nullptr), 0);
  auto client = XServiceClientTestPeer::with_gateway(
      butil::endpoint2str(registry.listen_address()).c_str());

  FakeEngine engine(8, 2);
  TestPDScheduler prefill(&engine, make_options());
  prefill.configure_dispatch_peer(client.get());
  const auto reserved = reserve();
  auto request = make_request(reserved->state().prompt_tokens,
                              reserved->request_id(),
                              false,
                              false,
                              false,
                              4,
                              "service-req",
                              "gateway");
  request->state().pd_reservation_id = reserved->state().pd_reservation_id;
  request->state().decode_address = "legacy-decode";
  request->state()
      .mm_data.add(MMType::IMAGE)
      .mutable_state()
      .mutable_token_pos() = {1, 2};
  std::promise<Status> error;
  auto status = error.get_future();
  request->state().output_func = [&](const RequestOutput& output) {
    error.set_value(output.status.value());
    return true;
  };
  ASSERT_TRUE(prefill.add_request(request));
  std::thread dispatcher([&] { prefill.dispatch_requests(); });
  ScopeGuard stop([&] {
    prefill.stop_dispatch_for_test();
    dispatcher.join();
  });
  ASSERT_EQ(prefill.wait_for_ready(status, std::chrono::seconds(5), &decode_),
            std::future_status::ready);
  EXPECT_EQ(status.get().code(), StatusCode::UNAVAILABLE);
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
}

TEST_F(ReservationTest, LostConfirmationRetriesWithoutDoubleFree) {
  auto request = reserve();
  BlockManager* embedding = request->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  ASSERT_EQ(embedding->num_used_blocks(), 1u);
  service_.failure = ReservationService::Failure::LOST_ACK;
  fail_prefill();
  EXPECT_EQ(service_.calls, 2);
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.kv_cache_manager()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
  EXPECT_EQ(embedding->num_used_blocks(), 0u);
  EXPECT_EQ(embedding->num_free_blocks(), 15u);
}

TEST_F(ReservationTest, DispatchQueueOverflowReturnsReservationAndError) {
  std::shared_ptr<Request> remote = reserve();
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  PDScheduler::Options options = make_options();
  options.request_queue_size(1);
  TestPDScheduler prefill(&engine, options);
  std::shared_ptr<Request> request = accepted();
  std::promise<Status> error;
  std::future<Status> status = error.get_future();
  request->state().output_func = [&error](const RequestOutput& output) {
    error.set_value(output.status.value());
    return true;
  };
  ASSERT_TRUE(prefill.add_request(request));
  std::shared_ptr<Request> dispatched;
  ASSERT_TRUE(
      prefill.pop_prefill_request_for_test(/*offline=*/false, &dispatched));

  // Simulate another producer filling the execution queue during the RPC.
  std::shared_ptr<Request> occupying = make_request({9, 10}, "occupying");
  prefill.admit_prefill(occupying);
  EXPECT_FALSE(prefill.enqueue_dispatched_request(std::move(dispatched)));
  prefill.wait_notifications(&decode_);
  prefill.wait_for_responses();
  ASSERT_EQ(status.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(status.get().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(service_.released, 1);
  EXPECT_EQ(remote->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);

  std::shared_ptr<Request> next = make_request({11, 12}, "next");
  EXPECT_FALSE(prefill.add_request(next));
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(prefill.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, occupying);
  EXPECT_TRUE(prefill.add_request(next));
}

TEST_F(ReservationTest, TransportFailureHasBoundedRetries) {
  auto request = reserve();
  service_.failure = ReservationService::Failure::TRANSPORT;
  fail_prefill();
  EXPECT_EQ(service_.calls, 3);
  EXPECT_EQ(service_.released, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, UnsupportedRpcHasBoundedRetries) {
  auto request = reserve();
  service_.failure = ReservationService::Failure::UNSUPPORTED;
  fail_prefill();
  EXPECT_EQ(service_.calls, 3);
  EXPECT_EQ(service_.released, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, ReleaseNeverConsumesAnotherReservation) {
  auto first = reserve();
  auto other = reserve("other");
  EXPECT_FALSE(decode_.release_reservation("unknown", "reservation"));
  EXPECT_FALSE(decode_.release_reservation("req", "wrong"));
  EXPECT_FALSE(decode_.release_reservation("req", ""));
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  auto replacement = reserve("req", "replacement");
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  EXPECT_GE(replacement->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_GE(other->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_TRUE(decode_.release_reservation("other", "reservation"));
  EXPECT_TRUE(decode_.release_reservation("req", "replacement"));
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.kv_cache_manager()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, ReleasePreventsLateHandoff) {
  EXPECT_FALSE(decode_.release_reservation("early", "reservation"));
  auto late = make_request({11, 12, 13, 14}, "early");
  late->state().pd_reservation_id = "reservation";
  auto late_destination = decode_.reserve_decode_destination(late);
  ASSERT_TRUE(late_destination.hasValue());
  EXPECT_FALSE(decode_.register_reserved(std::move(*late_destination)));
  EXPECT_EQ(late->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.kv_cache_manager()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
  auto request = reserve();
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  auto replacement = reserve("req", "replacement");
  EXPECT_FALSE(
      recv_first_generation(&decode_,
                            eagle_draft_input_,
                            /*num_cached_tokens=*/0,
                            /*time_to_first_token_latency_seconds=*/0.1,
                            /*upstream_elapsed_seconds=*/0.0,
                            /*reservation_id=*/"reservation"));
  std::shared_ptr<Request> queued;
  EXPECT_FALSE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_GE(replacement->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_TRUE(recv_first_generation(&decode_,
                                    eagle_draft_input_,
                                    /*num_cached_tokens=*/0,
                                    /*time_to_first_token_latency_seconds=*/0.1,
                                    /*upstream_elapsed_seconds=*/0.0,
                                    /*reservation_id=*/"replacement"));
  ASSERT_TRUE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, replacement);
  EXPECT_TRUE(decode_.reservations_empty());
  engine_.kv_cache_manager()->deallocate_without_cache(
      queued->sequences()[0].get());
}

TEST_F(ReservationTest, HandoffPreventsReleaseOfRunningResources) {
  auto request = reserve();
  EXPECT_TRUE(recv_first_generation(&decode_,
                                    eagle_draft_input_,
                                    /*num_cached_tokens=*/0,
                                    /*time_to_first_token_latency_seconds=*/0.1,
                                    /*upstream_elapsed_seconds=*/0.0,
                                    /*reservation_id=*/"reservation"));
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
  EXPECT_GE(request->sequences()[0]->get_embedding_block_id(), 0);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(decode_.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, request);
  EXPECT_TRUE(decode_.reservations_empty());
  engine_.kv_cache_manager()->deallocate_without_cache(
      queued->sequences()[0].get());
}

TEST_F(ReservationTest, ConcurrentHandoffAndReleaseHaveOneOwner) {
  auto request = reserve();
  std::barrier start(2);
  auto release = std::async(std::launch::async, [&] {
    start.arrive_and_wait();
    return decode_.PDScheduler::release_reservation("req", "reservation");
  });
  start.arrive_and_wait();
  const bool handed_off =
      recv_first_generation(&decode_,
                            eagle_draft_input_,
                            /*num_cached_tokens=*/0,
                            /*time_to_first_token_latency_seconds=*/0.1,
                            /*upstream_elapsed_seconds=*/0.0,
                            /*reservation_id=*/"reservation");
  EXPECT_EQ(decode_.wait_for_ready(release, std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_NE(release.get(), handed_off);
  EXPECT_TRUE(decode_.reservations_empty());
  std::shared_ptr<Request> queued;
  EXPECT_EQ(decode_.pop_decode_request_for_test(&queued), handed_off);
  if (handed_off) {
    engine_.kv_cache_manager()->deallocate_without_cache(
        queued->sequences()[0].get());
  }
  EXPECT_EQ(engine_.kv_cache_manager()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
}

TEST_F(ReservationTest, ReleasePreservesValidPrefixOnly) {
  auto* pool = engine_.kv_cache_manager();
  auto seed = make_request({1, 2, 3, 4}, "seed");
  auto* seq = seed->sequences()[0].get();
  ASSERT_TRUE(pool->allocate(seq));
  const int32_t dp_rank = seq->dp_rank();
  finish_prefill(seq);
  decode_.cache_prefill_blocks_for_test(seed.get());
  pool->deallocate(seed.get());
  const auto cache_before = pool->num_blocks_in_prefix_cache();
  auto request = make_request({1, 2, 3, 4, 5, 6, 7, 8});
  request->state().pd_reservation_id = "reservation";
  request->sequences()[0]->set_dp_rank(dp_rank);
  auto request_destination = decode_.reserve_decode_destination(request);
  ASSERT_TRUE(request_destination.hasValue());
  ASSERT_EQ(
      request->sequences()[0]->kv_state().shared_blocks_num(BlockType::KV), 2u);
  ASSERT_TRUE(decode_.register_reserved(std::move(*request_destination)));
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
  EXPECT_EQ(pool->num_blocks_in_prefix_cache(), cache_before);
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0, 0}));
  auto probe = make_request({1, 2, 3, 4, 5, 6, 7, 8}, "probe");
  probe->sequences()[0]->set_dp_rank(dp_rank);
  pool->allocate_shared(probe->sequences()[0].get());
  EXPECT_EQ(probe->sequences()[0]->kv_state().shared_blocks_num(BlockType::KV),
            2u);
  pool->deallocate_without_cache(probe->sequences()[0].get());
}

TEST_F(ReservationTest, RejectedAllocationRollsBackWithoutReservation) {
  auto* pool = engine_.kv_cache_manager();
  const auto free_before = pool->num_free_blocks();
  auto rejected = make_request(std::vector<int32_t>(40, 1));
  EXPECT_FALSE(decode_.reserve_decode_destination(rejected).hasValue());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_used_blocks(), (std::vector<size_t>{0, 0}));
  EXPECT_EQ(rejected->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_FALSE(decode_.release_reservation("req", "reservation"));
}

TEST_F(ReservationTest, UnacceptedLocalFailureSendsNoRelease) {
  FakeEngine engine(/*num_blocks=*/2, /*block_size=*/2);
  TestPDScheduler prefill(&engine, make_options());
  auto local = accepted();
  local->state().decode_rpc_address.clear();
  prefill.admit_prefill(local);
  EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.calls, 0);
}

class ChunkReservationTest : public ReservationTest,
                             public ::testing::WithParamInterface<bool> {};

TEST_P(ChunkReservationTest,
       ChunkFailureReleasesAfterPushWithoutWaitingForOutput) {
  auto remote = reserve();
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  auto options = make_options();
  options.enable_schedule_overlap(GetParam())
      .enable_chunked_prefill(true)
      .max_tokens_per_chunk_for_prefill(2)
      .max_tokens_per_batch(2);
  TestPDScheduler prefill(&engine, options);
  auto local = accepted();
  prefill.admit_prefill(local);
  folly::Promise<std::vector<std::string>> push;
  std::promise<void> started;
  auto entered = started.get_future();
  engine.forward = [&](BatchGroup& batch) {
    KVTransferCompletion completion(push.getSemiFuture());
    started.set_value();
    completion.wait({}, Device(torch::kCPU));
    batch[0][0]->kv_state().set_kv_cache_tokens_num(2);
    return ForwardOutput{};
  };
  auto step = std::async(std::launch::async,
                         [&] { prefill.step(absl::ZeroDuration()); });
  entered.get();
  EXPECT_EQ(service_.calls, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_GE(remote->sequences()[0]->get_embedding_block_id(), 0);
  push.setValue(std::vector<std::string>{});
  step.get();
  auto blocker = make_request(std::vector<int32_t>(12, 99), "blocker");
  ASSERT_TRUE(
      engine.kv_cache_manager()->allocate(blocker->sequences()[0].get()));
  // Physical pressure is retried before a persistent failure releases the
  // reservation. Exhaust that window without collecting forward outputs.
  constexpr size_t kRetryLimit = 4096;
  for (size_t attempt = 1; attempt < kRetryLimit; ++attempt) {
    EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  }
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.released, 0);
  EXPECT_FALSE(decode_.reservations_empty());
  EXPECT_GE(remote->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(local->sequences()[0]->kv_state().num_blocks(BlockType::KV), 0u);
  if (GetParam()) {
    engine.complete_forward = [&](const BatchGroup&) {
      EXPECT_EQ(service_.released, 1);
    };
    prefill.step(absl::ZeroDuration());
    EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  }
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.released, 1);
  EXPECT_TRUE(decode_.reservations_empty());
  EXPECT_EQ(engine_.kv_cache_manager()->num_used_blocks(),
            (std::vector<size_t>{0, 0}));
  engine.kv_cache_manager()->deallocate_without_cache(
      blocker->sequences()[0].get());
}
INSTANTIATE_TEST_SUITE_P(OverlapModes, ChunkReservationTest, ::testing::Bool());

TEST_F(ReservationTest, BudgetFailureReleasesOnlyTarget) {
  auto remote = reserve();
  auto other = reserve("other");
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/2);
  auto options = make_options();
  options.enable_chunked_prefill(false).max_tokens_per_batch(2);
  TestPDScheduler prefill(&engine, options);
  auto local = accepted();
  prefill.admit_prefill(local);
  EXPECT_TRUE(prefill.prepare_batch()[0].empty());
  prefill.wait_notifications(&decode_);
  EXPECT_EQ(service_.released, 1);
  EXPECT_EQ(remote->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_GE(other->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_TRUE(decode_.release_reservation("other", "reservation"));
  EXPECT_TRUE(decode_.reservations_empty());
}

TEST_F(ReservationTest, DuplicateAdmissionRollsBackUncomputedResources) {
  auto original = reserve();
  auto duplicate = make_request({11, 12, 13, 14});
  duplicate->state().pd_reservation_id = "duplicate";
  auto duplicate_destination = decode_.reserve_decode_destination(duplicate);
  ASSERT_TRUE(duplicate_destination.hasValue());
  BlockManager* embedding = duplicate->sequences()[0]
                                ->kv_state()
                                .blocks(BlockType::EMBEDDING)[0]
                                .manager();
  const size_t embedding_used = embedding->num_used_blocks();
  EXPECT_FALSE(decode_.register_reserved(std::move(*duplicate_destination)));
  EXPECT_EQ(duplicate->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_EQ(embedding->num_used_blocks(), embedding_used - 1);
  EXPECT_EQ(engine_.kv_cache_manager()->num_blocks_in_prefix_cache(),
            (std::vector<size_t>{0, 0}));
  EXPECT_GE(original->sequences()[0]->get_embedding_block_id(), 0);
  EXPECT_TRUE(decode_.release_reservation("req", "reservation"));
}
TEST(PDSchedulerTest, MtpExhaustionRollsBackKvReservation) {
  FakeEngine engine(/*num_blocks=*/8,
                    /*block_size=*/2,
                    /*num_speculative_tokens=*/1,
                    /*dp_size=*/1,
                    /*embedding_blocks=*/2);
  TestPDScheduler decode(&engine, make_mtp_decode_options());
  auto original = make_request({1, 2, 3, 4});
  original->state().pd_reservation_id = "reservation";
  auto original_destination = decode.reserve_decode_destination(original);
  ASSERT_TRUE(original_destination.hasValue());
  ASSERT_TRUE(decode.register_reserved(std::move(*original_destination)));
  auto* pool = engine.kv_cache_manager();
  const auto free_before = pool->num_free_blocks();
  auto rejected = make_request({11, 12, 13, 14}, "rejected");
  EXPECT_FALSE(decode.reserve_decode_destination(rejected).hasValue());
  EXPECT_EQ(rejected->sequences()[0]->get_embedding_block_id(), -1);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_used_blocks()[0], 2u);
  EXPECT_EQ(first_cache_size(*pool), 0u);
  EXPECT_FALSE(decode.release_reservation("rejected", "reservation"));
  EXPECT_TRUE(decode.release_reservation("req", "reservation"));
  EXPECT_TRUE(decode.reservations_empty());
  EXPECT_EQ(pool->num_used_blocks()[0], 0u);
}
}  // namespace xllm

namespace xllm {
namespace {

class OutputTokenizer final : public Tokenizer {
 public:
  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<OutputTokenizer>();
  }
  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    std::string text;
    for (int32_t id : ids) {
      text += static_cast<char>(id);
    }
    return text;
  }
};

TEST(PDSchedulerTest, PrefillEmitsNoSuccessfulOutputInEitherProtocol) {
  for (const bool http : {false, true}) {
    for (const bool stream : {false, true}) {
      std::atomic<int32_t> callbacks{0};
      auto request = make_request(
          {65, 66}, "req", /*enable_schedule_overlap=*/false, stream);
      request->state().decode_address = "decode";
      if (http) {
        request->state().response_formatter =
            std::make_shared<ServiceOutputFormatter>();
      }
      request->state().output_func = [&callbacks](const RequestOutput&) {
        ++callbacks;
        return true;
      };
      request->state().outputs_func =
          [&callbacks](const std::vector<RequestOutput>& outputs) {
            ++callbacks;
            return std::vector<bool>(outputs.size(), true);
          };
      finish_prefill(request->sequences()[0].get());
      OutputTokenizer tokenizer;
      RequestOutputDispatcher dispatcher(&tokenizer,
                                         /*num_response_handling_threads=*/4,
                                         /*enable_service_routing=*/true,
                                         /*disable_log_stats=*/true,
                                         [](std::shared_ptr<Request>) {});
      std::vector<std::shared_ptr<Request>> requests{request};
      if (stream) {
        dispatcher.process_stream_requests(requests);
      } else {
        dispatcher.process_completed_requests(requests);
      }
      dispatcher.wait_completion();
      EXPECT_EQ(callbacks.load(), 0);
    }
  }
}

TEST(PDSchedulerTest,
     ServiceOutputBatchesRequestsAndMapsPartialAcknowledgements) {
  for (const bool stream : {false, true}) {
    OutputTokenizer tokenizer;
    std::vector<std::string> cancelled;
    RequestOutputDispatcher dispatcher(
        &tokenizer,
        /*num_response_handling_threads=*/4,
        /*enable_service_routing=*/true,
        /*disable_log_stats=*/true,
        [&cancelled](std::shared_ptr<Request> request) {
          cancelled.emplace_back(request->request_id());
        });
    std::vector<std::shared_ptr<Request>> requests;
    requests.reserve(3);
    std::vector<std::vector<RequestOutput>> batches;
    for (int32_t index = 0; index < 3; ++index) {
      auto request = make_request({1, 2},
                                  std::to_string(index),
                                  false,
                                  stream,
                                  /*logprobs=*/false,
                                  /*max_tokens=*/1);
      auto& state = request->state();
      state.response_formatter =
          std::make_shared<ServiceOutputFormatter>(
              [](const RequestOutput&,
                 bool,
                 std::optional<ServiceGenerationOutput>*) {
                ADD_FAILURE()
                    << "Dispatcher must not select or run a protocol formatter";
                return false;
              });
      state.outputs_func =
          [&batches](const std::vector<RequestOutput>& outputs) {
            batches.emplace_back(outputs);
            return std::vector<bool>{true, true, false};
          };
      auto& sequence = request->sequences().front();
      sequence->kv_state().set_kv_cache_tokens_num(
          sequence->num_prompt_tokens());
      sequence->append_token(Token(65 + index));
      requests.emplace_back(std::move(request));
    }
    if (stream) {
      dispatcher.process_stream_requests(requests);
    } else {
      dispatcher.process_completed_requests(requests);
    }
    dispatcher.wait_completion();
    ASSERT_EQ(batches.size(), 1U);
    ASSERT_EQ(batches.front().size(), 3U);
    EXPECT_EQ(batches.front()[0].outputs.front().text, "A");
    EXPECT_TRUE(batches.front()[0].response_formatter);
    EXPECT_EQ(batches.front()[1].outputs.front().text, "B");
    EXPECT_EQ(batches.front()[2].outputs.front().text, "C");
    EXPECT_EQ(cancelled, std::vector<std::string>{"2"});
  }
}

TEST(PDSchedulerTest, DecodeEmitsFirstTokenAsynchronouslyBeforeAnyDecodeStep) {
  const bool initialized = XServiceClientTestPeer::set_initialized(true);
  ScopeGuard restore_client(
      [initialized] { XServiceClientTestPeer::set_initialized(initialized); });
  for (const auto& [overlap, batched] : std::vector<std::pair<bool, bool>>{
           {false, false}, {true, false}, {false, true}, {true, true}}) {
    SCOPED_TRACE("overlap=" + std::to_string(overlap) +
                 ", batched=" + std::to_string(batched));
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    engine.set_tokenizer(std::make_unique<OutputTokenizer>());
    auto options = make_decode_options();
    options.enable_schedule_overlap(overlap).enable_service_routing(batched);
    TestPDScheduler scheduler(&engine, options);
    auto request = make_request({65, 66},
                                "req",
                                overlap,
                                /*stream=*/true,
                                /*logprobs=*/true);
    std::promise<void> first_started;
    auto started = first_started.get_future();
    std::promise<void> release_first;
    auto release = release_first.get_future().share();
    std::future<bool> received;
    std::mutex output_mutex;
    std::vector<RequestOutput> outputs;
    auto record = [&outputs, &output_mutex, &first_started, release](
                      const RequestOutput& output) {
      bool first = false;
      {
        std::lock_guard<std::mutex> lock(output_mutex);
        outputs.emplace_back(output);
        first = outputs.size() == 1;
      }
      if (first) {
        first_started.set_value();
        release.wait();
      }
      return true;
    };
    request->state().output_func = record;
    std::atomic<int32_t> batch_callbacks{0};
    request->state().outputs_func =
        [record, &batch_callbacks](const std::vector<RequestOutput>& batch) {
          ++batch_callbacks;
          std::vector<bool> accepted;
          accepted.reserve(batch.size());
          for (const auto& output : batch) {
            accepted.emplace_back(record(output));
          }
          return accepted;
        };
    // Unblock and drain even when an assertion fails or reception mistakenly
    // performs the callback inline. The test must fail instead of hanging.
    ScopeGuard cleanup([&] {
      release_first.set_value();
      if (received.valid()) {
        EXPECT_EQ(scheduler.wait_for_ready(received, std::chrono::seconds(5)),
                  std::future_status::ready);
      }
      scheduler.wait_for_responses();
    });
    Sequence* sequence = request->sequences()[0].get();
    ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    ASSERT_TRUE(scheduler.register_prepared(request));
    received = std::async(std::launch::async, [&scheduler] {
      const std::array<int64_t, 1> top_tokens{42};
      const std::array<float, 1> top_logprobs{-0.25F};
      Token token(top_tokens.front());
      token.logprob = top_logprobs.front();
      token.top_tokens = {top_tokens.data(), top_tokens.size()};
      token.top_logprobs = {top_logprobs.data(), top_logprobs.size()};
      return scheduler.PDScheduler::decode_recv_first_generation(
          "req",
          "",
          token,
          /*time_to_first_token_latency_seconds=*/0.1,
          /*upstream_elapsed_seconds=*/0,
          "PUSH",
          {},
          {},
          {},
          1,
          0);
    });
    // Reception must return while the output callback remains blocked.
    ASSERT_EQ(scheduler.wait_for_ready(received, std::chrono::seconds(5)),
              std::future_status::ready);
    ASSERT_TRUE(received.get());
    ASSERT_EQ(started.wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    std::shared_ptr<Request> queued;
    ASSERT_TRUE(scheduler.pop_decode_request_for_test(&queued));
    {
      std::lock_guard<std::mutex> lock(output_mutex);
      ASSERT_EQ(outputs.size(), 1U);
      EXPECT_EQ(outputs.front().service_request_id, "service-req");
      ASSERT_EQ(outputs.front().outputs.size(), 1U);
      const auto& first = outputs.front().outputs.front();
      EXPECT_EQ(first.text, "*");
      EXPECT_EQ(first.token_ids, std::vector<int32_t>({42}));
      ASSERT_TRUE(first.logprobs.has_value());
      ASSERT_EQ(first.logprobs->size(), 1U);
      EXPECT_FLOAT_EQ(first.logprobs->front().logprob, -0.25F);
    }
    // Later output must remain behind the first callback, including brpc
    // batches whose RPC runs on a different thread after detokenization.
    if (overlap) {
      sequence->append_token(Token(-1));
      sequence->update_last_step_token(Token(43));
    } else {
      sequence->append_token(Token(43));
    }
    scheduler.dispatch_stream_for_test(queued);
    release_first.set_value();
    cleanup.dismiss();
    scheduler.wait_for_responses();
    ASSERT_EQ(outputs.size(), 2U);
    EXPECT_EQ(batch_callbacks.load(), batched ? 2 : 0);
    ASSERT_EQ(outputs.back().outputs.size(), 1U);
    EXPECT_EQ(outputs.back().outputs.front().text, "+");
    EXPECT_EQ(outputs.back().outputs.front().token_ids,
              std::vector<int32_t>({43}));
  }
}

TEST(PDSchedulerTest, DecodeTerminatesFirstTokenWithoutQueueingDecodeWork) {
  for (const bool stream : {false, true}) {
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    engine.set_tokenizer(std::make_unique<OutputTokenizer>());
    TestPDScheduler scheduler(&engine, make_decode_options());
    auto request = make_request({65, 66},
                                "req",
                                /*enable_schedule_overlap=*/false,
                                stream,
                                /*logprobs=*/false,
                                /*max_tokens=*/1);
    std::vector<RequestOutput> outputs;
    request->state().output_func = [&outputs](const RequestOutput& output) {
      outputs.emplace_back(output);
      return true;
    };
    Sequence* sequence = request->sequences()[0].get();
    ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    ASSERT_TRUE(scheduler.register_prepared(request));
    ASSERT_TRUE(recv_first_generation(&scheduler));
    scheduler.wait_for_responses();
    std::shared_ptr<Request> queued;
    EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
    EXPECT_TRUE(scheduler.reservations_empty());
    EXPECT_FALSE(sequence->has_any_blocks());
    ASSERT_EQ(outputs.size(), 1U);
    const auto& result = outputs.front();
    EXPECT_TRUE(result.finished);
    ASSERT_EQ(result.outputs.size(), 1U);
    EXPECT_EQ(result.outputs.front().text, "*");
    EXPECT_EQ(result.outputs.front().finish_reason, "length");
    ASSERT_TRUE(result.usage.has_value());
    EXPECT_EQ(result.usage->num_generated_tokens, 1);
    EXPECT_FALSE(result.finished_on_prefill_instance);
  }
}

TEST(PDSchedulerTest, FullDecodeQueueFailsAfterFirstTokenAndReleasesKv) {
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  engine.set_tokenizer(std::make_unique<OutputTokenizer>());
  auto options = make_decode_options();
  options.request_queue_size(1);
  TestPDScheduler scheduler(&engine, options);
  auto occupying = make_request({65, 66}, "occupying");
  ASSERT_TRUE(scheduler.queue_decode_request_for_test(occupying));
  auto request = make_request({65, 66},
                              "req",
                              /*enable_schedule_overlap=*/false,
                              /*stream=*/true);
  std::vector<RequestOutput> outputs;
  request->state().output_func = [&outputs](const RequestOutput& output) {
    outputs.emplace_back(output);
    return true;
  };
  Sequence* sequence = request->sequences()[0].get();
  ASSERT_TRUE(engine.kv_cache_manager()->allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
  ASSERT_TRUE(scheduler.register_prepared(request));
  EXPECT_FALSE(recv_first_generation(&scheduler));
  scheduler.wait_for_responses();
  EXPECT_TRUE(scheduler.reservations_empty());
  EXPECT_FALSE(sequence->has_any_blocks());
  std::shared_ptr<Request> queued;
  EXPECT_TRUE(scheduler.pop_decode_request_for_test(&queued));
  EXPECT_EQ(queued, occupying);
  EXPECT_FALSE(scheduler.pop_decode_request_for_test(&queued));
  ASSERT_EQ(outputs.size(), 2U);
  ASSERT_EQ(outputs.front().outputs.size(), 1U);
  EXPECT_EQ(outputs.front().outputs.front().token_ids,
            std::vector<int32_t>({42}));
  ASSERT_TRUE(outputs.back().status.has_value());
  EXPECT_EQ(outputs.back().status->code(), StatusCode::RESOURCE_EXHAUSTED);
}

TEST(RequestOutputDispatcherTest, StreamingUsageCountsPreparedPromptTokens) {
  for (const bool batch_response : {false, true}) {
    for (const bool has_generated_token : {false, true}) {
      SCOPED_TRACE(batch_response);
      SCOPED_TRACE(has_generated_token);
      auto request = make_request({65, 66, 67, 68, 69, 70, 71, 72},
                                  "prepared-prompt",
                                  /*enable_schedule_overlap=*/false,
                                  /*stream=*/true);
      if (has_generated_token) {
        auto& sequence = request->sequences().front();
        sequence->kv_state().set_kv_cache_tokens_num(
            sequence->num_prompt_tokens());
        sequence->append_token(Token(73));
      }
      std::vector<RequestOutput> outputs;
      request->state().output_func = [&outputs](const RequestOutput& output) {
        outputs.push_back(output);
        return true;
      };
      request->state().outputs_func =
          [&outputs](const std::vector<RequestOutput>& batch) {
            outputs.insert(outputs.end(), batch.begin(), batch.end());
            return std::vector<bool>(batch.size(), true);
          };
      OutputTokenizer tokenizer;
      RequestOutputDispatcher dispatcher(&tokenizer,
                                         /*num_response_handling_threads=*/4,
                                         batch_response,
                                         /*disable_log_stats=*/true,
                                         [](std::shared_ptr<Request>) {});
      std::vector<std::shared_ptr<Request>> requests{request};
      dispatcher.process_stream_requests(requests);
      dispatcher.wait_completion();

      ASSERT_EQ(outputs.size(), 1);
      ASSERT_TRUE(outputs.front().usage.has_value());
      EXPECT_EQ(outputs.front().usage->num_prompt_tokens, 8);
      EXPECT_EQ(outputs.front().usage->num_generated_tokens,
                has_generated_token ? 1 : 0);
      EXPECT_EQ(outputs.front().usage->num_total_tokens,
                has_generated_token ? 9 : 8);
    }
  }
}

}  // namespace
}  // namespace xllm
