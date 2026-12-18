/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <gflags/gflags.h>

#include <memory>
#include <string>
#include <vector>

#include "common/macros.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/framework/batch/dit_forward_input_factory.h"
#include "engine.h"
#include "framework/batch/dit_batch.h"

namespace xllm {

class DiTEngine : public Engine {
 public:
  DiTEngine(const runtime::Options& options,
            std::shared_ptr<DistributedWorkerManager>
                distributed_worker_manager = nullptr);

  ~DiTEngine() = default;

  DiTForwardOutput step(std::vector<DiTBatch>& batch);
  using EncodingGroup = std::vector<std::shared_ptr<DiTRequest>>;
  void prepare_conditioning(const std::vector<EncodingGroup>& groups);
  int32_t encoder_replicas() const { return encoder_replicas_; }
  void release_conditioning(int32_t encoder_root_rank,
                            std::vector<std::string> request_ids);

  const runtime::Options& options() const { return options_; }

  bool init();

  // return the active activation memory

  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return distributed_worker_manager_;
  }

 protected:
  folly::SemiFuture<DiTForwardOutput> execute(const DiTForwardInput& input,
                                              int32_t first_rank,
                                              int32_t worker_count);
  int32_t encoder_replicas_ = 1;
  int32_t workers_per_encoder_group_ = 0;

  // worker client which is used for call worker
  // The reason for adding a worker client is to unify the
  // access code for both local and remote workers, thereby
  // introducing an additional worker_client abstraction.
  std::vector<std::shared_ptr<WorkerClient>> worker_clients_;

  // For multi-node serving
  // engine brpc server, all workers connect to engine_server_,
  // engine_server_ will send a UniqueId for workers to
  // create process group. And workers send worker brpc server
  // address to engine, engine will create WorkerClient for each worker.
  // Engine call workers to step via these WorkerClients.
  std::shared_ptr<DistributedWorkerManager> distributed_worker_manager_ =
      nullptr;

  std::unique_ptr<DiTForwardInputFactory> forward_input_factory_;

 private:
  // setup workers internal
  void setup_workers(const runtime::Options& options);
  // init models
  bool init_model();
  // options
  runtime::Options options_;
  // num of worker_clients
  int64_t worker_clients_num_;
};

}  // namespace xllm
