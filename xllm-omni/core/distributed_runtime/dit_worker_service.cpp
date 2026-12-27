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

#include <brpc/closure_guard.h>
#include <folly/futures/Future.h>

#include <utility>

#include "xllm-omni/core/distributed_runtime/dit_worker_model_codec.h"
#include "xllm-omni/core/transport/dit_shared_memory_transport.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/framework/parallel_state/parallel_args.h"
#include "xllm/core/runtime/forward_params.h"
#include "xllm/core/util/timer.h"

namespace xllm_omni {

DiTWorkerService::DiTWorkerService(const xllm::runtime::Options& options,
                                   const torch::Device& device,
                                   DiTParallelSizes sizes)
    : master_address_(options.master_node_addr().value()),
      model_id_(options.model_id()),
      model_impl_(options.model_impl()),
      device_(device),
      sizes_(sizes),
      executor_(
          1,
          [device] { xllm::Device(device).set_device(); },
          /*cpu_binding=*/false,
          "DiTWorkerService.execute") {}

DiTWorkerService::~DiTWorkerService() {
  begin_shutdown();
  if (polling_thread_.joinable()) {
    polling_thread_.join();
  }
}

void DiTWorkerService::initialize(
    const xllm::ParallelArgs& startup,
    xllm::WorkerType,
    std::unique_ptr<xllm::SharedMemoryTransport> input,
    std::unique_ptr<xllm::SharedMemoryTransport> output) {
  worker_ = std::make_unique<DiTWorker>(
      device_,
      DiTParallelArgs{.rank = startup.rank(),
                      .world_size = startup.world_size(),
                      .sizes = sizes_},
      master_address_);
  if (input && output) {
    input_ = std::move(input);
    polling_thread_ =
        std::thread(&DiTWorkerService::poll, this, std::move(output));
  }
  initialized_ = true;
}

void DiTWorkerService::begin_shutdown() {
  if (input_) {
    input_->stop_input_read();
  }
}

void DiTWorkerService::Hello(google::protobuf::RpcController* controller,
                             const xllm::proto::Status*,
                             xllm::proto::Status* response,
                             google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (!initialized_) {
    controller->SetFailed("Worker is not initialized");
    return;
  }
  response->set_ok(true);
}

void DiTWorkerService::InitModel(google::protobuf::RpcController* controller,
                                 const xllm::proto::InitModelRequest* request,
                                 xllm::proto::Status* response,
                                 google::protobuf::Closure* done) {
  executor_.schedule([this, controller, request, response, done] {
    brpc::ClosureGuard guard(done);
    if (!initialized_) {
      controller->SetFailed("Worker is not initialized");
      return;
    }
    worker_->init_model(request->model_weights_path(),
                        model_id_,
                        model_impl_,
                        request->random_seed());
    response->set_ok(true);
  });
}

void DiTWorkerService::ExecutionService::ExecuteDITModel(
    google::protobuf::RpcController* controller,
    const xllm::proto::DITForwardRequest* request,
    xllm::proto::DITForwardResponse* response,
    google::protobuf::Closure* done) {
  owner_.executor_.schedule(
      [&owner = owner_, controller, request, response, done] {
        brpc::ClosureGuard guard(done);
        if (!owner.initialized_) {
          controller->SetFailed("Worker is not initialized");
          return;
        }
        xllm::Timer timer;
        if (!request->has_packed_input()) {
          controller->SetFailed("DIT requires a packed input payload");
          return;
        }
        DiTForwardInput input;
        if (!input.from_packed_proto(request->packed_input())) {
          controller->SetFailed("Invalid DIT input domain, schema, or layout");
          return;
        }
        if (!encode_dit_output(owner.worker_->step(input), response)) {
          controller->SetFailed("Failed to serialize DIT model output");
          return;
        }
        COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
      });
}

void DiTWorkerService::poll(
    std::unique_ptr<xllm::SharedMemoryTransport> output) {
  DiTSharedMemoryTransport reader(*input_);
  DiTSharedMemoryTransport writer(*output);
  while (true) {
    DiTForwardInput input;
    if (!reader.input_read(input)) {
      break;
    }
    xllm::Timer timer;
    folly::Promise<DiTForwardOutput> promise;
    auto result = promise.getSemiFuture();
    executor_.schedule([this, &input, promise = std::move(promise)]() mutable {
      promise.setValue(worker_->step(input));
    });
    CHECK(writer.output_write(std::move(result).get()))
        << "DiT output exceeds shared memory";
    COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
  }
}

}  // namespace xllm_omni
