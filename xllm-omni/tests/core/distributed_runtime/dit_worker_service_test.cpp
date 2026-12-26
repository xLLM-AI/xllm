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

#include "xllm-omni/core/distributed_runtime/dit_worker_service.h"

#include <brpc/controller.h>
#include <gtest/gtest.h>

#include <future>

#include "xllm/core/framework/parallel_state/parallel_args.h"
#include "xllm/core/runtime/forward_params.h"
#include "xllm/core/transport/shared_memory_transport.h"
#include "xllm/core/util/net.h"

namespace xllm_omni {
namespace {

class Completion final : public google::protobuf::Closure {
 public:
  void Run() override { completed.set_value(); }
  std::promise<void> completed;
};

TEST(DiTWorkerServiceTest, RejectsInvalidRequestsBeforeModelExecution) {
  xllm::runtime::Options options;
  options.backend("dit").enable_shm(false).master_node_addr(
      "127.0.0.1:" + std::to_string(xllm::net::get_local_free_port()));
  DiTWorkerService service(options, torch::Device("npu:0"), {});
  xllm::proto::DITForwardRequest request;
  auto expect_rejected = [&](const std::string& error) {
    brpc::Controller controller;
    xllm::proto::DITForwardResponse response;
    Completion done;
    auto completed = done.completed.get_future();
    service.ExecuteDITModel(&controller, &request, &response, &done);
    completed.get();
    EXPECT_TRUE(controller.Failed());
    EXPECT_NE(controller.ErrorText().find(error), std::string::npos)
        << controller.ErrorText();
  };

  expect_rejected("Worker is not initialized");
  const xllm::ParallelArgs startup(/*rank=*/0, /*world_size=*/1, nullptr);
  service.initialize(startup, xllm::WorkerType::EXTERNAL, nullptr, nullptr);
  expect_rejected("requires a packed input");
  request.mutable_packed_input()->set_payload("truncated");
  expect_rejected("Invalid DIT input");
  for (bool multimodal : {false, true}) {
    xllm::ForwardInput token_input(multimodal);
    ASSERT_TRUE(token_input.to_packed_proto(request.mutable_packed_input()));
    expect_rejected("Invalid DIT input");
  }
}

}  // namespace
}  // namespace xllm_omni
