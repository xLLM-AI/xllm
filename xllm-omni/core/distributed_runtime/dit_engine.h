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

#include <folly/Expected.h>
#include <folly/futures/Future.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_collective_service.h"
#include "xllm-omni/core/framework/batch/dit_batch.h"
#include "xllm-omni/core/framework/parallel_state/dit_parallel_args.h"
#include "xllm-omni/core/transport/dit_worker_transport.h"
#include "xllm/core/common/types.h"
#include "xllm/core/distributed_runtime/distributed_worker_manager.h"

namespace xllm_omni {

// Wait for every worker before returning the driver's media or a transport
// error.
folly::Expected<DiTForwardOutput, xllm::Status> execute_dit_generation(
    const DiTForwardInput& input,
    std::span<const std::unique_ptr<DiTWorkerTransport>> transports);

class DiTEngine final {
 public:
  DiTEngine(const xllm::runtime::Options& options, DiTParallelSizes sizes);

  xllm::Status step(DiTBatch& batch);
  using EncodingGroup = std::vector<std::shared_ptr<DiTRequest>>;
  void prepare_conditioning(const std::vector<EncodingGroup>& groups);
  int32_t encoder_replicas() const { return encoder_replicas_; }
  void release_conditioning(int32_t encoder_root_rank,
                            std::vector<std::string> request_ids);

 private:
  folly::Future<DiTForwardOutput> execute_conditioning(
      const DiTForwardInput& input,
      int32_t encoder_root_rank);
  int32_t encoder_replicas_ = 1;
  int32_t workers_per_encoder_group_ = 0;

  std::shared_ptr<DiTCollectiveService> collective_;
  std::unique_ptr<xllm::DistributedWorkerManager> workers_;
  // Each transport borrows the corresponding manager-owned connection.
  std::vector<std::unique_ptr<DiTWorkerTransport>> transports_;
};

}  // namespace xllm_omni
