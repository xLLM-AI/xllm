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

#include "xllm-omni/core/runtime/dit_worker.h"
#include "xllm-omni/proto/dit.pb.h"
#include "xllm/core/distributed_runtime/worker_endpoint.h"
#include "xllm/core/runtime/options.h"
#include "xllm/core/util/threadpool.h"

namespace xllm_omni {

class DiTWorkerService final : public xllm::WorkerEndpoint {
 public:
  DiTWorkerService(const xllm::runtime::Options& options,
                   const torch::Device& device,
                   DiTParallelSizes sizes);
  ~DiTWorkerService() override;

  void initialize(const xllm::ParallelArgs& startup,
                  xllm::WorkerType type,
                  std::unique_ptr<xllm::SharedMemoryTransport> input,
                  std::unique_ptr<xllm::SharedMemoryTransport> output) override;
  void begin_shutdown() override;
  xllm::proto::DiTWorker* execution_service() override { return &execution_; }

  void Hello(google::protobuf::RpcController* controller,
             const xllm::proto::Status* request,
             xllm::proto::Status* response,
             google::protobuf::Closure* done) override;
  void InitModel(google::protobuf::RpcController* controller,
                 const xllm::proto::InitModelRequest* request,
                 xllm::proto::Status* response,
                 google::protobuf::Closure* done) override;

 private:
  // Control and execution are separate brpc services on one worker. Both
  // submit work to the same device-bound executor.
  class ExecutionService final : public xllm::proto::DiTWorker {
   public:
    explicit ExecutionService(DiTWorkerService& owner) : owner_(owner) {}

    void ExecuteDITModel(google::protobuf::RpcController* controller,
                         const xllm::proto::DITForwardRequest* request,
                         xllm::proto::DITForwardResponse* response,
                         google::protobuf::Closure* done) override;

   private:
    DiTWorkerService& owner_;
  };

  void poll(std::unique_ptr<xllm::SharedMemoryTransport> output);

  const std::string master_address_;
  const std::string model_id_;
  const std::string model_impl_;
  const torch::Device device_;
  const DiTParallelSizes sizes_;
  std::unique_ptr<DiTWorker> worker_;
  std::unique_ptr<xllm::SharedMemoryTransport> input_;
  std::thread polling_thread_;
  std::atomic<bool> initialized_{false};
  ExecutionService execution_{*this};
  xllm::ThreadPool executor_;
};

}  // namespace xllm_omni
