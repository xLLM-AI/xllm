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
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/batch/batch_group.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/runtime/forward_input_encoding.h"
#include "core/runtime/worker_client.h"

namespace xllm {

using WorkerStepResults =
    std::vector<folly::Try<std::optional<RawForwardOutput>>>;

// Borrow input storage until every worker finishes, including empty shards.
inline WorkerStepResults dispatch_worker_step(
    const WorkerClientList& workers,
    const std::vector<ForwardInput>& inputs) {
  const size_t workers_per_dp_rank =
      parallel_state::get_workers_per_dp_rank(workers.size(), inputs.size());
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(workers.size());
  auto worker = workers.begin();
  // Model-side CP consumes the full DP input, just like the other TP workers.
  for (const auto& input : inputs) {
    const auto encoding = workers_per_dp_rank > 1
                              ? std::make_shared<ForwardInputEncoding>()
                              : nullptr;
    for (size_t rank = 0; rank < workers_per_dp_rank; ++rank, ++worker) {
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

inline std::vector<RawForwardOutput> take_driver_outputs(
    WorkerStepResults&& results,
    size_t dp_size) {
  const size_t stride = results.size() / dp_size;
  std::vector<RawForwardOutput> outputs;
  outputs.reserve(dp_size);
  for (size_t rank = 0; rank < dp_size; ++rank) {
    outputs.emplace_back(std::move(results[rank * stride].value().value()));
  }
  return outputs;
}

template <typename GetResult>
std::vector<RawForwardOutput> collect_worker_step_outputs(
    const WorkerClientList& workers,
    const BatchGroup& batch,
    EplbController* eplb,
    GetResult get_result) {
  if (workers.empty()) {
    return {};
  }
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  const auto group_size =
      parallel_state::get_workers_per_dp_rank(workers.size(), batch.size());
  const bool all_shards = eplb && eplb->requires_all_worker_results();
  const auto worker_stride = all_shards ? 1 : group_size;
  futures.reserve(all_shards ? workers.size() : batch.size());
  for (size_t worker_rank = 0; worker_rank < workers.size();
       worker_rank += worker_stride) {
    futures.emplace_back(std::invoke(get_result, *workers[worker_rank]));
  }
  auto results = folly::collectAll(futures).get();
  for (size_t index = 0; index < results.size(); ++index) {
    const auto& result = results[index];
    CHECK(result.hasValue() && result.value().has_value())
        << "Failed to get last step results, result has no value at rank "
        << index * worker_stride;
  }
  if (eplb) {
    eplb->on_step_completed(results, batch.contains_graph_warmup());
  }

  return take_driver_outputs(std::move(results), batch.size());
}

}  // namespace xllm
