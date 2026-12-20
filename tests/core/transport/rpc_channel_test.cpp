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

#include "core/transport/rpc_channel.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>

#include "core/distributed_runtime/remote_worker.h"
#include "core/framework/config/execution_config.h"
#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/transport/worker_transport.h"
#include "core/util/tensor_codec.h"
#include "runtime/forward_params.h"

namespace xllm {
namespace {

class ModelRoutingService final : public proto::DistributeWorker {
 public:
  void Hello(google::protobuf::RpcController* /*controller*/,
             const proto::Status* /*request*/,
             proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    const uint32_t version = advertised_version_.load();
    if (version != 0) {
      response->set_cache_allocation_version(version);
      response->set_supports_draft_cache_allocation(advertised_draft_.load());
    }
    response->set_ok(true);
  }

  void advertise_allocation_version(uint32_t version,
                                    bool supports_draft = false) {
    advertised_version_ = version;
    advertised_draft_ = supports_draft;
  }

  int32_t draft_allocations() const { return draft_allocations_.load(); }
  int32_t allocations_with_transfer() const {
    return allocations_with_transfer_.load();
  }
  int32_t legacy_allocations() const { return legacy_allocations_.load(); }
  int32_t versioned_allocations() const {
    return versioned_allocations_.load();
  }

  void AllocateKVCache(google::protobuf::RpcController* /*controller*/,
                       const proto::AllocateKVCacheRequest* request,
                       proto::Status* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    if (request->has_allocation()) {
      ++versioned_allocations_;
      EXPECT_EQ(request->allocation().version(), 1u);
    } else {
      ++legacy_allocations_;
    }
    if (request->has_draft()) {
      ++draft_allocations_;
      EXPECT_EQ(request->allocation().layers_size(), 2);
      EXPECT_EQ(request->draft().allocation().version(), 1u);
      EXPECT_EQ(request->draft().allocation().layers_size(), 1);
      EXPECT_FALSE(request->draft().kv_cache_shape().key_cache_shape().empty());
    }
    response->set_ok(!request->kv_cache_shape().key_cache_shape().empty());
  }

  void AllocateKVCacheWithTransfer(google::protobuf::RpcController* controller,
                                   const proto::AllocateKVCacheRequest* request,
                                   proto::Status* response,
                                   google::protobuf::Closure* done) override {
    ++allocations_with_transfer_;
    AllocateKVCache(controller, request, response, done);
  }

  void TransferBlocks(google::protobuf::RpcController* /*controller*/,
                      const proto::BlockTransferInfos* request,
                      proto::TransferStatus* response,
                      google::protobuf::Closure* done) override {
    std::lock_guard<std::mutex> lock(restore_mutex_);
    restore_batch_id_ = request->batch_id();
    registration_response_ = response;
    registration_done_ = done;
    registration_count_ = static_cast<uint32_t>(request->transfer_infos_size());
    registration_requested_.set_value();
  }

  void WaitForKVBlocksTransfer(
      google::protobuf::RpcController* controller,
      const proto::WaitForKVBlocksTransferRequest* request,
      proto::Status* response,
      google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    std::lock_guard<std::mutex> lock(restore_mutex_);
    if (request->batch_id() != restore_batch_id_ ||
        registration_done_ != nullptr) {
      controller->SetFailed("Restore has not been registered");
      return;
    }
    completion_requested_.set_value();
    if (completion_allowed_) {
      response->set_ok(true);
      return;
    }
    completion_response_ = response;
    completion_done_ = guard.release();
  }

  std::future<void> registration_requested() {
    return registration_requested_.get_future();
  }

  std::future<void> completion_requested() {
    return completion_requested_.get_future();
  }

  void allow_restore_registration() {
    std::lock_guard<std::mutex> lock(restore_mutex_);
    if (registration_done_ == nullptr) {
      return;
    }
    registration_response_->set_success_cnt(registration_count_);
    brpc::ClosureGuard guard(registration_done_);
    registration_done_ = nullptr;
  }

  void allow_restore_completion() {
    std::lock_guard<std::mutex> lock(restore_mutex_);
    completion_allowed_ = true;
    if (completion_done_ == nullptr) {
      return;
    }
    completion_response_->set_ok(true);
    brpc::ClosureGuard guard(completion_done_);
    completion_done_ = nullptr;
  }

  void Sleep(google::protobuf::RpcController* /*controller*/,
             const proto::SleepRequest* request,
             proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(request->master_status() == proto::DEEP_SLEEP &&
                     request->transition_id() == 41);
  }

  void Wakeup(google::protobuf::RpcController* /*controller*/,
              const proto::WakeupRequest* request,
              proto::Status* response,
              google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(
        request->master_status() == proto::DEEP_SLEEP &&
        request->transition_id() == 41 && request->remote_addrs_size() == 1 &&
        request->remote_addrs(0) == "source:1234" &&
        request->src_weight_segments_size() == 1 &&
        request->src_weight_segments(0).segments_size() == 1 &&
        request->src_weight_segments(0).segments(0).offset() == 128 &&
        request->src_weight_segments(0).segments(0).size() == 256);
  }

  void ExecuteLLMModel(google::protobuf::RpcController* controller,
                       const proto::LLMForwardRequest* request,
                       proto::LLMForwardResponse* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    const auto& attachment =
        static_cast<brpc::Controller*>(controller)->request_attachment();
    uint8_t domain = 0;
    if (!request->has_packed_input() ||
        !request->packed_input().payload().empty() ||
        attachment.copy_to(&domain, sizeof(domain), /*pos=*/10) !=
            sizeof(domain) ||
        domain != 1) {
      controller->SetFailed("Unexpected packed input domain");
      return;
    }
    response->add_outputs()->add_tokens()->set_id(1);
  }

  void ExecuteVLMModel(google::protobuf::RpcController* controller,
                       const proto::VLMForwardRequest* request,
                       proto::VLMForwardResponse* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    const auto& attachment =
        static_cast<brpc::Controller*>(controller)->request_attachment();
    uint8_t domain = 0;
    if (!request->has_packed_input() ||
        !request->packed_input().payload().empty() ||
        attachment.copy_to(&domain, sizeof(domain), /*pos=*/10) !=
            sizeof(domain) ||
        domain != 2) {
      controller->SetFailed("Unexpected packed input domain");
      return;
    }
    response->add_outputs()->add_tokens()->set_id(2);
  }

  void ExecuteDITModel(google::protobuf::RpcController* controller,
                       const proto::DITForwardRequest* request,
                       proto::DITForwardResponse* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    if (!request->has_packed_input() ||
        request->packed_input().payload().size() < 11 ||
        static_cast<uint8_t>(request->packed_input().payload()[10]) != 4) {
      controller->SetFailed("Unexpected packed input domain");
      return;
    }
    EXPECT_TRUE(util::torch_to_proto(torch::tensor({3.0f}),
                                     response->mutable_dit_forward_output()
                                         ->mutable_audio_tensors()
                                         ->add_tensors()));
  }

  void GetLastLLMStepResult(google::protobuf::RpcController* controller,
                            const proto::Empty* /*request*/,
                            proto::LLMForwardResponse* /*response*/,
                            google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    controller->SetFailed("result unavailable");
  }

  void GetLastVLMStepResult(google::protobuf::RpcController* controller,
                            const proto::Empty* /*request*/,
                            proto::VLMForwardResponse* /*response*/,
                            google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    controller->SetFailed("result unavailable");
  }

 private:
  std::atomic<uint32_t> advertised_version_{0};
  std::atomic<bool> advertised_draft_{false};
  std::atomic<int32_t> draft_allocations_{0};
  std::atomic<int32_t> allocations_with_transfer_{0};
  std::atomic<int32_t> legacy_allocations_{0};
  std::atomic<int32_t> versioned_allocations_{0};
  std::mutex restore_mutex_;
  uint64_t restore_batch_id_ = 0;
  uint32_t registration_count_ = 0;
  bool completion_allowed_ = false;
  std::promise<void> registration_requested_;
  std::promise<void> completion_requested_;
  proto::TransferStatus* registration_response_ = nullptr;
  google::protobuf::Closure* registration_done_ = nullptr;
  proto::Status* completion_response_ = nullptr;
  google::protobuf::Closure* completion_done_ = nullptr;
};

class RpcChannelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);
    ASSERT_TRUE(
        rpc_.init_brpc(butil::endpoint2str(server_.listen_address()).c_str()));
  }

  void TearDown() override {
    server_.Stop(/*timeout_ms=*/0);
    server_.Join();
  }

  ModelRoutingService service_;
  brpc::Server server_;
  RpcChannel rpc_;
  CommChannel& channel_ = rpc_;
};

KVCacheAllocation make_cache_allocation(CacheNamespace cache_namespace) {
  ModelArgs args;
  args.n_layers(cache_namespace == CacheNamespace::MAIN ? 2 : 1)
      .n_heads(4)
      .n_kv_heads(2)
      .head_dim(16);
  CacheLayoutOptions options;
  options.block_size = 16;
  options.cache_namespace = cache_namespace;
  auto layout = std::make_shared<const ModelCacheLayout>(args, options);
  KVCacheCapacity capacity;
  capacity.n_blocks(8);
  return {KVCacheShape(capacity, *layout), std::move(layout), nullptr};
}

TEST_F(RpcChannelTest, NegotiatesCacheAllocationBeforeSendingMetadata) {
  const auto allocation = make_cache_allocation(CacheNamespace::MAIN);
  const KVCacheAllocation legacy{allocation.shape, nullptr, nullptr};
  service_.advertise_allocation_version(/*version=*/1);
  ASSERT_TRUE(channel_.hello());
  EXPECT_TRUE(channel_.allocate_kv_cache(legacy));
  EXPECT_EQ(service_.allocations_with_transfer(), 0);
  EXPECT_TRUE(channel_.allocate_kv_cache_with_transfer(legacy));
  EXPECT_EQ(service_.allocations_with_transfer(), 1);
  EXPECT_EQ(service_.legacy_allocations(), 2);
  EXPECT_TRUE(channel_.allocate_kv_cache(allocation));
  EXPECT_EQ(service_.allocations_with_transfer(), 1);
  EXPECT_TRUE(channel_.allocate_kv_cache_with_transfer(allocation));
  EXPECT_EQ(service_.allocations_with_transfer(), 2);
  EXPECT_EQ(service_.versioned_allocations(), 2);

  // A new handshake must discard earlier support. An old worker would
  // silently accept a request containing fields it does not understand.
  for (const uint32_t version : {0u, 2u}) {
    SCOPED_TRACE(version);
    service_.advertise_allocation_version(version);
    ASSERT_TRUE(channel_.hello());
    EXPECT_FALSE(channel_.allocate_kv_cache(allocation));
    EXPECT_FALSE(channel_.allocate_kv_cache_with_transfer(allocation));
    EXPECT_TRUE(channel_.allocate_kv_cache(legacy));
  }
  EXPECT_EQ(service_.allocations_with_transfer(), 2);
  EXPECT_EQ(service_.legacy_allocations(), 4);
  EXPECT_EQ(service_.versioned_allocations(), 2);
}

TEST_F(RpcChannelTest, RemoteWorkerNegotiatesDraftBeforeEitherAllocationRpc) {
  // The allocation RPC needs no device stream for forward inputs.
  auto& execution = ExecutionConfig::get_instance();
  const bool contiguous = execution.use_contiguous_input_buffer();
  auto restore = folly::makeGuard([&execution, contiguous] {
    execution.use_contiguous_input_buffer(contiguous);
  });
  execution.use_contiguous_input_buffer(false);

  auto allocation = make_cache_allocation(CacheNamespace::MAIN);
  allocation.draft = std::make_shared<const KVCacheAllocation>(
      make_cache_allocation(CacheNamespace::SPEC_DRAFT));
  service_.advertise_allocation_version(/*version=*/1, /*supports_draft=*/true);
  const std::string address =
      butil::endpoint2str(server_.listen_address()).c_str();
  runtime::Options options;
  options.enable_shm(true)
      .master_node_addr(address)
      .input_shm_size(4096)
      .output_shm_size(4096);
  auto transport = std::make_unique<WorkerTransport>(
      address, /*rank=*/0, /*dp_local_tp_size=*/1, options);
  RemoteWorker worker(/*global_rank=*/0,
                      address,
                      torch::Device(torch::kCPU),
                      std::move(transport));

  EXPECT_TRUE(worker.allocate_kv_cache_async(allocation).get());
  EXPECT_TRUE(worker.allocate_kv_cache_with_transfer_async(allocation).get());
  EXPECT_EQ(service_.draft_allocations(), 2);
  EXPECT_EQ(service_.allocations_with_transfer(), 1);

  // The first v1 workers understand only the target layout.
  service_.advertise_allocation_version(/*version=*/1);
  ASSERT_TRUE(worker.wait_for_server_ready(address));
  EXPECT_FALSE(worker.allocate_kv_cache_async(allocation).get());
  EXPECT_FALSE(worker.allocate_kv_cache_with_transfer_async(allocation).get());
  EXPECT_EQ(service_.versioned_allocations(), 2);
  EXPECT_EQ(service_.legacy_allocations(), 0);
}

TEST_F(RpcChannelTest, RoutesLLMInputToItsOwnRpc) {
  ForwardInput input;
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  channel_.execute_llm_model_async(input, promise);
  const auto output = std::move(future).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->outputs.size(), 1);
  ASSERT_EQ(output->outputs[0].tokens.size(), 1);
  EXPECT_EQ(output->outputs[0].tokens[0].id, 1);
}

TEST_F(RpcChannelTest, PreservesResidencyGenerationAcrossLifecycleRpcs) {
  ASSERT_TRUE(channel_.sleep(MasterStatus::DEEP_SLEEP, /*transition_id=*/41));
  WakeupOptions options;
  options.master_status = MasterStatus::DEEP_SLEEP;
  options.transition_id = 41;
  options.remote_addrs = {"source:1234"};
  options.src_weight_segments = {{{128, 256}}};
  EXPECT_TRUE(channel_.wakeup(options));
  options.transition_id = 40;
  EXPECT_FALSE(channel_.wakeup(options));
}

TEST_F(RpcChannelTest, RestoreAcknowledgesRegistrationBeforeCopyCompletion) {
  const std::string address =
      butil::endpoint2str(server_.listen_address()).c_str();
  runtime::Options options;
  options.enable_shm(false);
  auto channel = std::make_unique<WorkerTransport>(
      address, /*rank=*/0, /*dp_local_tp_size=*/1, options);
  RemoteWorker worker(/*global_rank=*/0,
                      address,
                      torch::Device(torch::kCPU),
                      std::move(channel));
  auto release_restore = folly::makeGuard([this]() {
    service_.allow_restore_registration();
    service_.allow_restore_completion();
  });
  auto registration_requested = service_.registration_requested();
  auto completion_requested = service_.completion_requested();
  const uint8_t hash_key[XXH3_128BITS_HASH_VALUE_LEN] = {};
  const BlockTransferInfo info(
      /*src_id=*/1, /*dst_id=*/2, hash_key, TransferType::H2D);
  auto restored = worker.transfer_kv_blocks(/*batch_id=*/73, {info});
  ASSERT_EQ(registration_requested.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  ForwardInput input;
  auto forward = worker.step_remote_async(input);
  EXPECT_EQ(completion_requested.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  EXPECT_FALSE(forward.isReady());

  EXPECT_FALSE(restored.accepted.isReady());
  service_.allow_restore_registration();
  std::move(restored.accepted).get(std::chrono::seconds(5));
  ASSERT_EQ(completion_requested.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  const auto output = std::move(forward).get(std::chrono::seconds(5));
  ASSERT_TRUE(output.has_value());
  EXPECT_FALSE(restored.completed.isReady());

  service_.allow_restore_completion();
  EXPECT_EQ(std::move(restored.completed).get(std::chrono::seconds(5)), 1u);
}

TEST_F(RpcChannelTest, RejectsCompletionForAnUnregisteredRestore) {
  EXPECT_FALSE(channel_.wait_for_kv_blocks_transfer(/*batch_id=*/73));
}

TEST_F(RpcChannelTest, RoutesVLMInputToItsOwnRpc) {
  ForwardInput input(/*is_multimodal=*/true);
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  channel_.execute_vlm_model_async(input, promise);
  const auto output = std::move(future).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->outputs.size(), 1);
  ASSERT_EQ(output->outputs[0].tokens.size(), 1);
  EXPECT_EQ(output->outputs[0].tokens[0].id, 2);
}

TEST_F(RpcChannelTest, RoutesDITInputToItsOwnRpc) {
  DiTForwardInput input;
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  channel_.execute_dit_model_async(input, promise);
  const auto output = std::move(future).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->dit_forward_output.audio_tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output->dit_forward_output.audio_tensors[0],
                           torch::tensor({3.0f})));
}

TEST_F(RpcChannelTest, CompletesPromiseWhenLastLLMResultRpcFails) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  EXPECT_FALSE(channel_.get_last_llm_step_result_async(promise));
  ASSERT_TRUE(future.isReady());
  EXPECT_FALSE(std::move(future).get().has_value());
}

TEST_F(RpcChannelTest, CompletesPromiseWhenLastVLMResultRpcFails) {
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  EXPECT_FALSE(channel_.get_last_vlm_step_result_async(promise));
  ASSERT_TRUE(future.isReady());
  EXPECT_FALSE(std::move(future).get().has_value());
}

}  // namespace
}  // namespace xllm
