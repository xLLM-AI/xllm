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

#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/runtime/forward_input_encoding.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/worker_client.h"

namespace xllm {

using WorkerStepResults =
    std::vector<folly::Try<std::optional<RawForwardOutput>>>;

// Inputs and their borrowed tensor storage stay alive until every RPC
// completes. A successful empty shard still returns a RawForwardOutput.
// RPC and shared-memory read failures must stop the step before the engine
// acknowledges the shared KV mappings or submits EPLB results.
inline WorkerStepResults dispatch_worker_step(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const std::vector<ForwardInput>& inputs) {
  CHECK(!inputs.empty() && workers.size() % inputs.size() == 0);
  const size_t workers_per_dp = workers.size() / inputs.size();
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(workers.size());
  auto worker = workers.begin();
  for (const auto& input : inputs) {
    auto encoding =
        workers_per_dp > 1 ? std::make_shared<ForwardInputEncoding>() : nullptr;
    for (size_t i = 0; i < workers_per_dp; ++i, ++worker) {
      futures.emplace_back((*worker)->step_remote_async(input, encoding));
    }
  }

  auto results = folly::collectAll(futures).get();
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const auto& result = results[rank];
    CHECK(result.hasValue())
        << "Failed to execute model, worker RPC failed at rank " << rank << ": "
        << result.exception().what();
    CHECK(result.value().has_value())
        << "Failed to execute model, missing result from worker rank " << rank;
  }
  return results;
}

// A full DP-local TP/CP width selects drivers; stride 1 retains every EPLB
// shard.
inline WorkerStepResults collect_worker_step_results(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    uint32_t stride) {
  // Only the driver engine owns worker clients in multi-node serving.
  if (workers.empty()) {
    return {};
  }
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(workers.size() / stride);
  for (size_t worker_rank = 0; worker_rank < workers.size();
       worker_rank += stride) {
    futures.emplace_back(workers[worker_rank]->get_last_step_result_async());
  }
  auto results = folly::collectAll(futures).get();
  for (size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    CHECK(result.hasValue() && result.value().has_value())
        << "Failed to get last step results, result has no value at rank "
        << index * stride;
  }
  return results;
}

}  // namespace xllm
