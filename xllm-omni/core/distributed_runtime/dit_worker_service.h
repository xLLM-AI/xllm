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

#include <atomic>
#include <memory>
#include <string>
#include <thread>

#include "core/distributed_runtime/worker_endpoint.h"
#include "core/runtime/options.h"
#include "core/util/threadpool.h"
#include "xllm-omni/core/runtime/dit_worker.h"

namespace xllm {

class DiTWorkerService final : public WorkerEndpoint {
 public:
  DiTWorkerService(const runtime::Options& options,
                   const torch::Device& device,
                   DiTParallelSizes sizes);
  ~DiTWorkerService() override;

  void initialize(const ParallelArgs& startup,
                  WorkerType type,
                  std::unique_ptr<SharedMemoryTransport> input,
                  std::unique_ptr<SharedMemoryTransport> output) override;
  void begin_shutdown() override;

  void Hello(google::protobuf::RpcController* controller,
             const proto::Status* request,
             proto::Status* response,
             google::protobuf::Closure* done) override;
  void InitModel(google::protobuf::RpcController* controller,
                 const proto::InitModelRequest* request,
                 proto::Status* response,
                 google::protobuf::Closure* done) override;
  void ExecuteDITModel(google::protobuf::RpcController* controller,
                       const proto::DITForwardRequest* request,
                       proto::DITForwardResponse* response,
                       google::protobuf::Closure* done) override;

 private:
  void poll(std::unique_ptr<SharedMemoryTransport> output);

  const std::string master_address_;
  const std::string model_id_;
  const std::string model_impl_;
  const torch::Device device_;
  const DiTParallelSizes sizes_;
  std::unique_ptr<DiTWorker> worker_;
  std::unique_ptr<SharedMemoryTransport> input_;
  std::thread polling_thread_;
  std::atomic<bool> initialized_{false};
  // Keep model loading and both transport paths on one device-bound thread.
  ThreadPool executor_;
};

}  // namespace xllm
