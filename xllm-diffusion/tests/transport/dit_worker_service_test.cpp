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

#include "xllm-diffusion/distributed_runtime/dit_worker_service.h"

#include <brpc/callback.h>
#include <brpc/controller.h>
#include <gtest/gtest.h>
#include <pybind11/embed.h>
#include <unistd.h>

#include <latch>
#include <memory>
#include <string>
#include <utility>

#include "core/framework/parallel_state/parallel_args.h"
#include "core/platform/npu/startup.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/worker.h"
#include "core/transport/shared_memory_transport.h"
#include "xllm-diffusion/runtime/dit_application.h"

namespace xllm {
namespace {

class DiTWorkerServiceTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    pybind11::initialize_interpreter(/*init_signal_handlers=*/false);
    ASSERT_TRUE(initialize_npu_startup(/*device_index=*/0));
    register_diffusion_backend();
  }

  static void TearDownTestSuite() { pybind11::finalize_interpreter(); }
};

TEST_F(DiTWorkerServiceTest, RejectsInvalidRequestsBeforeExecution) {
  pybind11::gil_scoped_release release;
  runtime::Options options;
  options.backend("dit");
  const torch::Device device("npu:0");
  DiTWorkerService service(options, device);
  proto::DITForwardRequest request;
  auto expect_rejected = [&](const char* message) {
    brpc::Controller controller;
    proto::DITForwardResponse response;
    std::latch completed(1);
    service.ExecuteDITModel(
        &controller,
        &request,
        &response,
        brpc::NewCallback(
            +[](std::latch* done) { done->count_down(); }, &completed));
    completed.wait();
    EXPECT_TRUE(controller.Failed());
    EXPECT_NE(controller.ErrorText().find(message), std::string::npos)
        << controller.ErrorText();
    EXPECT_FALSE(response.has_dit_forward_output());
  };
  expect_rejected("not initialized");
  service.set_worker(std::make_unique<Worker>(
      ParallelArgs(0, 1, nullptr), device, options, WorkerType::DIT));
  expect_rejected("requires a packed input");
  ASSERT_TRUE(ForwardInput().to_packed_proto(request.mutable_packed_input()));
  expect_rejected("Invalid DIT input");
}

TEST_F(DiTWorkerServiceTest, JoinsIdlePollingBeforeDestroyingDerivedState) {
  pybind11::gil_scoped_release release;
  runtime::Options options;
  options.backend("dit");
  auto service =
      std::make_unique<DiTWorkerService>(options, torch::Device("npu:0"));
  const std::string prefix = "dit_worker_shutdown_" + std::to_string(getpid());
  bool is_creator = false;
  auto input = std::make_unique<SharedMemoryTransport>(
      prefix + "_input", /*size=*/1 << 20, is_creator, ForwardType::RAW_INPUT);
  auto output =
      std::make_unique<SharedMemoryTransport>(prefix + "_output",
                                              /*size=*/1 << 20,
                                              is_creator,
                                              ForwardType::RAW_OUTPUT);
  service->create_polling_shm_thread(std::move(input), std::move(output));
  // No request is published: shutdown must cancel the derived reader and join.
  service.reset();
}
}  // namespace
}  // namespace xllm
