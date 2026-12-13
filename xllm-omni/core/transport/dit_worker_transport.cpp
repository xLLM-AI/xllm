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

#include "xllm-omni/core/transport/dit_worker_transport.h"

#include <brpc/controller.h>
#include <glog/logging.h>

#include <utility>

#include "xllm-omni/core/distributed_runtime/dit_worker_model_codec.h"
#include "xllm-omni/core/transport/dit_shared_memory_transport.h"
#include "xllm/core/runtime/options.h"
#include "xllm/core/transport/rpc_channel.h"

namespace xllm_omni {
namespace {
class ExecuteDiTClosure final : public google::protobuf::Closure {
 public:
  explicit ExecuteDiTClosure(
      folly::Promise<std::optional<DiTForwardOutput>> result)
      : promise(std::move(result)) {}
  void Run() override {
    std::unique_ptr<ExecuteDiTClosure> self(this);
    if (controller.Failed()) {
      LOG(ERROR) << "ExecuteDITModel failed: " << controller.ErrorText();
      promise.setValue(std::nullopt);
      return;
    }
    DiTForwardOutput output;
    if (!decode_dit_output(response, output)) {
      promise.setValue(std::nullopt);
      return;
    }
    promise.setValue(std::move(output));
  }
  brpc::Controller controller;
  xllm::proto::DITForwardResponse response;
  folly::Promise<std::optional<DiTForwardOutput>> promise;
};
}  // namespace

DiTWorkerTransport::DiTWorkerTransport(xllm::WorkerTransport& transport,
                                       const xllm::runtime::Options& options)
    : stub_(&transport.rpc().channel()),
      input_(transport.input_shared_memory()),
      output_(transport.output_shared_memory()),
      use_shared_memory_(output_ != nullptr),
      input_capacity_(options.input_shm_size()) {}

folly::SemiFuture<std::optional<DiTForwardOutput>>
DiTWorkerTransport::execute_async(const DiTForwardInput& input) {
  folly::Promise<std::optional<DiTForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, input, promise = std::move(promise)]() mutable {
    execute(input, std::move(promise));
  });
  return future;
}

void DiTWorkerTransport::execute(
    const DiTForwardInput& input,
    folly::Promise<std::optional<DiTForwardOutput>> promise) {
  // SHM broadcasts to all ranks. Encoder and release commands target only
  // the worker group that owns the request's conditioning.
  if (use_shared_memory_ &&
      input.model_params.stage == DiTModelParams::Stage::GENERATE) {
    const bool fits =
        input_ != nullptr
            ? DiTSharedMemoryTransport(*input_).input_write(input)
            : DiTSharedMemoryTransport::can_write_input(input, input_capacity_);
    if (fits) {
      DiTForwardOutput output;
      if (!DiTSharedMemoryTransport(*output_).output_read(output)) {
        // Execution has already happened; do not submit the request again.
        promise.setValue(std::nullopt);
        return;
      }
      promise.setValue(std::move(output));
      return;
    }
    use_shared_memory_ = false;
  }
  xllm::proto::DITForwardRequest request;
  if (!input.to_packed_proto(request.mutable_packed_input())) {
    promise.setValue(std::nullopt);
    return;
  }
  auto* done = new ExecuteDiTClosure(std::move(promise));
  stub_.ExecuteDITModel(&done->controller, &request, &done->response, done);
}
}  // namespace xllm_omni
