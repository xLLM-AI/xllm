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

#include "core/transport/worker_transport.h"

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/runtime/options.h"
#include "core/transport/shared_memory_transport.h"
#include "core/util/shared_memory_manager.h"
#include "core/util/tensor_codec.h"
#include "runtime/forward_params.h"
#include "util/net.h"
#include "worker.pb.h"

namespace xllm {
namespace {

class ShmFallbackService final : public proto::DistributeWorker {
 public:
  void Hello(google::protobuf::RpcController* /*controller*/,
             const proto::Status* /*request*/,
             proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(true);
  }

  void ExecuteModel(google::protobuf::RpcController* /*controller*/,
                    const proto::ForwardRequest* /*request*/,
                    proto::ForwardResponse* response,
                    google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    executions_.fetch_add(1);
    response->add_outputs()->add_tokens()->set_id(99);
  }

  int32_t execution_count() const { return executions_.load(); }

 private:
  std::atomic<int32_t> executions_{0};
};

class WorkerTransportTest : public ::testing::Test {
 protected:
  using OutputPromise = folly::Promise<std::optional<RawForwardOutput>>;

  void SetUp() override {
    ASSERT_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);
    address_ = butil::endpoint2str(server_.listen_address()).c_str();
    options_.enable_shm(true)
        .master_node_addr(address_)
        .world_size(/*world_size=*/2)
        .input_shm_size(kInputBytes)
        .output_shm_size(kOutputBytes);
    channel_ =
        std::make_unique<WorkerTransport>(address_, /*rank=*/1, options_);
    const std::string name =
        SharedMemoryTransport::output_name(address_, /*rank=*/1);
    writer_ = std::make_unique<SharedMemoryTransport>(name, kOutputBytes);
  }

  void TearDown() override {
    channel_.reset();
    writer_.reset();
    server_.Stop(/*timeout_ms=*/0);
    server_.Join();
  }

  template <typename Input>
  void expect_group_input_fallback(const Input& oversized) {
    const Input small;
    ASSERT_FALSE(
        SharedMemoryTransport::can_write_input(oversized, kInputBytes));
    ASSERT_TRUE(SharedMemoryTransport::can_write_input(small, kInputBytes));
    WorkerTransport driver(address_, /*rank=*/0, options_);

    // A follower can be scheduled before the driver. It must choose BRPC
    // independently instead of waiting for an unpublished SHM input.
    for (const Input* input : {&oversized, &small}) {
      for (WorkerTransport* channel : {channel_.get(), &driver}) {
        OutputPromise promise;
        auto future = promise.getSemiFuture();
        channel->execute_model_async(*input, promise);
        ASSERT_TRUE(std::move(future).get().has_value());
      }
    }
    EXPECT_EQ(service_.execution_count(), 4);
    const std::string name =
        SharedMemoryTransport::input_name(address_, /*dp_group=*/0);
    SharedMemoryManager input_reader(name, kInputBytes);
    EXPECT_EQ(*static_cast<const uint64_t*>(input_reader.base_address()), 0);
  }

  static constexpr uint64_t kInputBytes = 4096;
  static constexpr uint64_t kOutputBytes = 4096;
  std::string address_;
  runtime::Options options_;
  ShmFallbackService service_;
  brpc::Server server_;
  std::unique_ptr<WorkerTransport> channel_;
  std::unique_ptr<SharedMemoryTransport> writer_;
};

TEST_F(WorkerTransportTest, ReadsLlmOutputWithoutRpcExecution) {
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor({7}, torch::kInt32);
  ASSERT_TRUE(writer_->output_write(source, {}));
  OutputPromise promise;
  auto future = promise.getSemiFuture();
  channel_->execute_model_async(ForwardInput(), promise);
  const auto output = std::move(future).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->outputs.size(), 1);
  EXPECT_EQ(output->outputs[0].tokens[0].id, 7);
  EXPECT_EQ(service_.execution_count(), 0);
}

TEST_F(WorkerTransportTest, SharedMemoryRequiresSameHostAndOptIn) {
  for (bool same_host : {true, false}) {
    options_.enable_shm(!same_host)
        .master_node_addr(same_host ? address_ : "192.0.2.1:12345");
    WorkerTransport transport(address_, /*rank=*/0, options_);
    OutputPromise promise;
    auto future = promise.getSemiFuture();
    transport.execute_model_async(ForwardInput(), promise);
    EXPECT_TRUE(std::move(future).get().has_value());
  }
  EXPECT_EQ(service_.execution_count(), 2);
}

TEST_F(WorkerTransportTest, LlmOverflowFallsBackForEveryRankAndStaysOnBrpc) {
  ForwardInput oversized;
  oversized.token_ids = torch::zeros({kInputBytes * 2}, torch::kInt32);
  expect_group_input_fallback(oversized);
}

TEST_F(WorkerTransportTest, DecodeFailureDoesNotReexecuteAndNextReadRecovers) {
  const std::array<std::function<void(OutputPromise&)>, 2> execute = {
      [this](OutputPromise& promise) {
        channel_->execute_model_async(ForwardInput(), promise);
      },
      [this](OutputPromise& promise) {
        channel_->execute_model_async(ForwardInput(/*is_multimodal=*/true),
                                      promise);
      }};
  const auto name = SharedMemoryTransport::output_name(address_, /*rank=*/1);
  SharedMemoryManager segment(name, kOutputBytes);
  for (const auto& execute_model : execute) {
    ASSERT_TRUE(writer_->output_write(ForwardOutput(), {}));
    const uint64_t invalid_count = std::numeric_limits<uint64_t>::max();
    char* payload =
        static_cast<char*>(segment.base_address()) + sizeof(uint64_t);
    std::memcpy(payload, &invalid_count, sizeof(invalid_count));
    OutputPromise promise;
    auto future = promise.getSemiFuture();
    execute_model(promise);
    ASSERT_TRUE(future.isReady());
    EXPECT_FALSE(std::move(future).get().has_value());
    EXPECT_EQ(service_.execution_count(), 0);
  }
  ForwardOutput source;
  source.sample_output.next_tokens = torch::tensor(/*values=*/{9});
  ASSERT_TRUE(writer_->output_write(source, {}));
  OutputPromise promise;
  auto future = promise.getSemiFuture();
  channel_->execute_model_async(ForwardInput(), promise);
  const auto output = std::move(future).get();
  ASSERT_TRUE(output.has_value());
  EXPECT_EQ(output->outputs.at(/*pos=*/0).tokens.at(/*pos=*/0).id, 9);
  EXPECT_EQ(service_.execution_count(), 0);
}

TEST(SharedMemoryInputCapacityTest, MatchesExactPackedSize) {
  auto expect_capacity = [](const auto& input) {
    proto::PackedForwardInput packed;
    ASSERT_TRUE(input.to_packed_proto(&packed));
    const size_t segment_size = 2 * sizeof(uint64_t) + packed.payload().size();
    EXPECT_TRUE(SharedMemoryTransport::can_write_input(input, segment_size));
    EXPECT_FALSE(
        SharedMemoryTransport::can_write_input(input, segment_size - 1));
  };

  ForwardInput llm_input;
  llm_input.token_ids =
      torch::arange(8, torch::kInt32).reshape({2, 4}).transpose(0, 1);
  expect_capacity(llm_input);
  ForwardInput vlm_input(/*is_multimodal=*/true);
  vlm_input.positions =
      torch::arange(8, torch::kInt64).reshape({2, 4}).transpose(0, 1);
  expect_capacity(vlm_input);
}

}  // namespace
}  // namespace xllm
