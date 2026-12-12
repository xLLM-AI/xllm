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

#pragma once

#include "core/distributed_runtime/worker_service.h"
#include "xllm-diffusion/runtime/dit_worker_impl.h"

namespace xllm {
class DiTWorkerService final : public WorkerService {
 public:
  ~DiTWorkerService() override { stop_polling(); }
  DiTWorkerService(const runtime::Options& options, const torch::Device& device)
      : WorkerService(options, device) {}
  void set_worker(std::unique_ptr<Worker> worker) override;
  void ExecuteDITModel(google::protobuf::RpcController* controller,
                       const proto::DITForwardRequest* request,
                       proto::DITForwardResponse* response,
                       google::protobuf::Closure* done) override;

 protected:
  void poll_model_shm(std::unique_ptr<SharedMemoryTransport> output) override;

 private:
  DiTForwardOutput step_model(const DiTForwardInput& input);
  DiTWorkerImpl* implementation_ =
      nullptr;  // Owned by the base service's worker.
};
}  // namespace xllm
