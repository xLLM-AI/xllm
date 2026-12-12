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

#include <brpc/closure_guard.h>
#include <brpc/controller.h>

#include <utility>

#include "core/common/metrics.h"
#include "core/platform/stream.h"
#include "core/runtime/worker.h"
#include "core/util/tensor_helper.h"
#include "core/util/timer.h"
#include "xllm-diffusion/distributed_runtime/dit_worker_model_codec.h"
#include "xllm-diffusion/transport/dit_shared_memory_transport.h"

namespace xllm {
void DiTWorkerService::set_worker(std::unique_ptr<Worker> worker) {
  implementation_ = dynamic_cast<DiTWorkerImpl*>(&worker->implementation());
  CHECK(implementation_ != nullptr)
      << "Diffusion service requires a diffusion worker";
  WorkerService::set_worker(std::move(worker));
}

DiTForwardOutput DiTWorkerService::step_model(const DiTForwardInput& input) {
  auto result = std::move(implementation_->step_async(input)).get();
  if (!result.has_value()) {
    return {};
  }
  c10::StreamGuard stream_guard = stream().set_stream_guard();
  DiTForwardOutput output;
  output.tensors.reserve(result->tensors.size());
  for (const torch::Tensor& tensor : result->tensors) {
    output.tensors.emplace_back(
        safe_to(tensor, torch::kCPU, /*non_blocking=*/true));
  }
  output.audio_tensors.reserve(result->audio_tensors.size());
  for (const torch::Tensor& tensor : result->audio_tensors) {
    output.audio_tensors.emplace_back(
        safe_to(tensor, torch::kCPU, /*non_blocking=*/true));
  }
  stream().synchronize();
  return output;
}

void DiTWorkerService::poll_model_shm(
    std::unique_ptr<SharedMemoryTransport> output) {
  device().set_device();
  DiTSharedMemoryTransport input_transport(input_shared_memory());
  DiTSharedMemoryTransport output_transport(*output);
  while (true) {
    DiTForwardInput input;
    if (!input_transport.input_read(input)) {
      break;
    }
    Timer timer;
    CHECK(output_transport.output_write(step_model(input)))
        << "Diffusion output publication failed";
    COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
  }
}

void DiTWorkerService::ExecuteDITModel(
    google::protobuf::RpcController* controller,
    const proto::DITForwardRequest* request,
    proto::DITForwardResponse* response,
    google::protobuf::Closure* done) {
  request_pool().schedule([this, controller, request, response, done]() {
    brpc::ClosureGuard done_guard(done);
    if (!initialized()) {
      controller->SetFailed("Worker is not initialized");
      return;
    }
    Timer timer;
    if (!request->has_packed_input()) {
      controller->SetFailed("DIT requires a packed input payload");
      return;
    }
    DiTForwardInput input;
    if (!input.from_packed_proto(request->packed_input())) {
      controller->SetFailed("Invalid DIT input domain, schema, or layout");
      return;
    }
    if (!encode_dit_output(step_model(input), response)) {
      controller->SetFailed("Failed to serialize DIT model output");
    }
    COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
  });
}
}  // namespace xllm
