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

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_engine.h"
#include "xllm-omni/core/distributed_runtime/dit_worker_model_codec.h"
#include "xllm-omni/core/transport/dit_packed_codec.h"
#include "xllm-omni/core/transport/dit_shared_memory_transport.h"
#include "xllm-omni/core/transport/dit_worker_transport.h"
#include "xllm-omni/proto/dit.pb.h"
#include "xllm/core/framework/config/execution_config.h"
#include "xllm/core/runtime/options.h"
#include "xllm/core/transport/worker_transport.h"
#include "xllm/proto/worker.pb.h"

namespace xllm_omni {
namespace {
class ControlService final : public xllm::proto::DistributeWorker {
 public:
  void Hello(google::protobuf::RpcController*,
             const xllm::proto::Status*,
             xllm::proto::Status* response,
             google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    response->set_ok(/*value=*/true);
  }
};
class EchoDiTService final : public xllm::proto::DiTWorker {
 public:
  void ExecuteDITModel(google::protobuf::RpcController* controller,
                       const xllm::proto::DITForwardRequest* request,
                       xllm::proto::DITForwardResponse* response,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    DiTForwardInput input;
    if (!input.from_packed_proto(request->packed_input())) {
      controller->SetFailed("Invalid packed diffusion input");
      return;
    }
    requests.fetch_add(1);
    if (fail.load()) {
      controller->SetFailed("Injected RPC failure");
      return;
    }
    DiTForwardOutput output;
    if (auto latent = input.model_params.tensor_sources.get("latent")) {
      output.tensors.push_back(*latent);
    }
    if (!encode_dit_output(output, response)) {
      controller->SetFailed("Cannot encode diffusion output");
    }
  }
  std::atomic<int32_t> requests{0};
  std::atomic<bool> fail{false};
};

class DiTTransportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_contiguous_ =
        xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer();
    xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer(false);
    ASSERT_EQ(server_.AddService(&control_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);
    address_ = butil::endpoint2str(server_.listen_address()).c_str();
  }
  void TearDown() override {
    server_.Stop(0);
    server_.Join();
    xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer(
        previous_contiguous_);
  }
  ControlService control_;
  EchoDiTService service_;
  brpc::Server server_;
  std::string address_;
  bool previous_contiguous_ = false;
};

TEST_F(DiTTransportTest, ExecutesTypedRpcThroughTheSharedClientConnection) {
  xllm::runtime::Options options;
  options.enable_shm(false);
  xllm::WorkerTransport control(
      address_, /*rank=*/0, options.world_size(/*world_size=*/1));
  DiTWorkerTransport execution(control, options);
  DiTForwardInput input;
  const torch::Tensor latent = torch::tensor({3.0f, 5.0f});
  input.model_params.tensor_sources.add("latent", latent);
  auto output = execution.execute_async(input).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->tensors.size(), 1);
  EXPECT_TRUE(torch::equal(output->tensors[0], latent));
  EXPECT_EQ(service_.requests.load(), 1);
}

TEST_F(DiTTransportTest, SharedEncoderRpcKeepsSharedMemoryForGeneration) {
  xllm::runtime::Options options;
  options.enable_shm(true)
      .master_node_addr(address_)
      .input_shm_size(4096)
      .output_shm_size(4096);
  xllm::WorkerTransport control(
      address_, /*rank=*/0, options.world_size(/*world_size=*/1));
  DiTWorkerTransport execution(control, options);
  ASSERT_NE(control.input_shared_memory(), nullptr);
  ASSERT_NE(control.output_shared_memory(), nullptr);
  xllm::SharedMemoryTransport reader(control.input_shared_memory()->name(),
                                     options.input_shm_size());
  xllm::SharedMemoryTransport writer(control.output_shared_memory()->name(),
                                     options.output_shm_size());

  // Encoder requests target a subset of the ranks. They must leave the
  // broadcast buffer untouched and available to the next denoising request.
  for (auto stage :
       {DiTModelParams::Stage::ENCODE, DiTModelParams::Stage::RELEASE}) {
    DiTForwardInput command;
    command.model_params.stage = stage;
    command.model_params.conditioning_request_ids = {"video-42"};
    ASSERT_TRUE(execution.execute_async(command).get().has_value());
  }
  EXPECT_EQ(service_.requests.load(), 2);
  EXPECT_EQ(
      static_cast<const xllm::ControlMetadata*>(reader.base_address())->version,
      0U);

  DiTForwardInput input;
  const auto latent = torch::tensor({3.0f, 5.0f});
  input.model_params.tensor_sources.add("latent", latent);
  DiTForwardOutput response;
  response.audio_tensors = {torch::tensor({7.0f})};
  ASSERT_TRUE(DiTSharedMemoryTransport(writer).output_write(response));
  const auto output = execution.execute_async(input).get();
  ASSERT_TRUE(output.has_value());
  ASSERT_EQ(output->audio_tensors.size(), 1);
  EXPECT_TRUE(
      torch::equal(output->audio_tensors[0], response.audio_tensors[0]));
  ASSERT_EQ(service_.requests.load(), 2);

  DiTForwardInput received;
  ASSERT_TRUE(DiTSharedMemoryTransport(reader).input_read(received));
  std::memset(reader.payload_data(), 0, reader.payload_capacity());
  const auto decoded = received.model_params.tensor_sources.get("latent");
  ASSERT_TRUE(decoded.has_value());
  EXPECT_TRUE(torch::equal(*decoded, latent));
}

TEST_F(DiTTransportTest, GenerationReportsOnlyTheFailedTransport) {
  xllm::runtime::Options options;
  options.enable_shm(true)
      .master_node_addr(address_)
      .input_shm_size(4096)
      .output_shm_size(4096);
  xllm::WorkerTransport driver(
      address_, /*rank=*/0, options.world_size(/*world_size=*/2));
  ASSERT_NE(driver.output_shared_memory(), nullptr);
  xllm::SharedMemoryTransport writer(driver.output_shared_memory()->name(),
                                     options.output_shm_size());
  xllm::runtime::Options rpc_options;
  rpc_options.enable_shm(false).master_node_addr(address_);
  xllm::WorkerTransport follower(
      address_, /*rank=*/1, rpc_options.world_size(/*world_size=*/2));
  const std::array workers{
      std::make_unique<DiTWorkerTransport>(driver, options),
      std::make_unique<DiTWorkerTransport>(follower, rpc_options)};

  DiTForwardInput input;
  DiTForwardOutput media;
  media.tensors.emplace_back(torch::ones({4096}));
  DiTSharedMemoryTransport(writer).publish_result(media);
  auto missing_media = execute_dit_generation(input, workers);
  ASSERT_TRUE(missing_media.hasError());
  ASSERT_EQ(service_.requests.load(), 1);
  EXPECT_EQ(missing_media.error().code(), xllm::StatusCode::UNKNOWN);
  EXPECT_NE(missing_media.error().message().find("output_shm_size"),
            std::string::npos);
  EXPECT_EQ(missing_media.error().message().find("max_body_size"),
            std::string::npos);

  media.tensors.front() = torch::ones({1});
  ASSERT_TRUE(DiTSharedMemoryTransport(writer).output_write(media));
  service_.fail.store(true);
  auto missing_ack = execute_dit_generation(input, workers);
  ASSERT_TRUE(missing_ack.hasError());
  EXPECT_EQ(missing_ack.error().code(), xllm::StatusCode::UNKNOWN);
  EXPECT_EQ(missing_ack.error().message(),
            "Failed to receive DiT worker acknowledgment via RPC.");
  EXPECT_EQ(service_.requests.load(), 2);
}

TEST_F(DiTTransportTest,
       CapacityOverflowSelectsRpcForEveryRankBeforePublication) {
  xllm::runtime::Options options;
  options.enable_shm(true)
      .master_node_addr(address_)
      .input_shm_size(4096)
      .output_shm_size(4096);
  xllm::WorkerTransport driver(
      address_, /*rank=*/0, options.world_size(/*world_size=*/2));
  xllm::WorkerTransport follower(
      address_, /*rank=*/1, options.world_size(/*world_size=*/2));
  DiTWorkerTransport first(driver, options);
  DiTWorkerTransport second(follower, options);
  DiTForwardInput oversized;
  oversized.model_params.prompts = {std::string(8192, 'x')};
  EXPECT_TRUE(first.execute_async(oversized).get().has_value());
  EXPECT_TRUE(second.execute_async(oversized).get().has_value());
  DiTForwardInput small;
  small.model_params.prompts = {"subsequent request"};
  EXPECT_TRUE(first.execute_async(small).get().has_value());
  EXPECT_TRUE(second.execute_async(small).get().has_value());
  EXPECT_EQ(service_.requests.load(), 4);
  service_.fail.store(true);
  const std::array workers{
      std::make_unique<DiTWorkerTransport>(driver, options)};
  auto failed = execute_dit_generation(oversized, workers);
  ASSERT_TRUE(failed.hasError());
  EXPECT_NE(failed.error().message().find("max_body_size"), std::string::npos);
  EXPECT_EQ(failed.error().message().find("output_shm_size"),
            std::string::npos);
  EXPECT_EQ(service_.requests.load(), 5);
  ASSERT_NE(driver.input_shared_memory(), nullptr);
  EXPECT_EQ(static_cast<const xllm::ControlMetadata*>(
                driver.input_shared_memory()->base_address())
                ->version,
            0U);
}

TEST(DiTPackedCodecTest, ExactCapacityAndRejectedWritePreserveDestination) {
  DiTForwardInput input;
  input.model_params.prompts = {"capacity"};
  input.model_params.tensor_sources.add("latent", torch::ones({2, 3}));
  xllm::proto::PackedForwardInput encoded;
  ASSERT_TRUE(input.to_packed_proto(&encoded));
  const size_t capacity = sizeof(uint64_t) + encoded.payload().size();
  ASSERT_TRUE(DiTPackedForwardCodec::can_write_input(input, capacity));
  ASSERT_FALSE(DiTPackedForwardCodec::can_write_input(input, capacity - 1));
  std::vector<char> data(capacity, 42);
  const std::vector<char> previous = data;
  DiTPackedForwardCodec too_small(data.data(), capacity - 1);
  EXPECT_FALSE(too_small.input_write(input));
  EXPECT_EQ(data, previous);
  DiTPackedForwardCodec exact(data.data(), capacity);
  ASSERT_TRUE(exact.input_write(input));
  DiTForwardInput decoded;
  ASSERT_TRUE(exact.input_read(decoded));
  EXPECT_EQ(decoded.model_params.prompts, input.model_params.prompts);
  EXPECT_TRUE(torch::equal(*decoded.model_params.tensor_sources.get("latent"),
                           torch::ones({2, 3})));
}
}  // namespace
}  // namespace xllm_omni
