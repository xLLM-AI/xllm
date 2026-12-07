/* Copyright 2025-2026 The xLLM Authors.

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

#include <glog/logging.h>

#include <concepts>
#include <memory>
#include <utility>
#include <vector>

#include "core/disaggregation/pd_scheduler.h"
#include "scheduler/continuous_scheduler.h"
#include "scheduler/dit_scheduler.h"

namespace xllm {

template <typename TargetEngine>
  requires requires(TargetEngine* engine, BatchGroup& batch) {
    static_cast<Engine*>(engine);
    { engine->step(batch) } -> std::same_as<ForwardOutput>;
    {
      engine->collect_step_outputs(batch)
    } -> std::same_as<std::vector<RawForwardOutput>>;
  }
std::unique_ptr<Scheduler> create_continuous_scheduler(
    TargetEngine* engine,
    SchedulerOptions options,
    std::shared_ptr<DistributedWorkerManager> distributed_worker_manager =
        nullptr,
    std::shared_ptr<ModelResidencyCoordinator> model_residency_coordinator =
        nullptr,
    std::shared_ptr<KVTransferCoordinator> kv_transfer_coordinator = nullptr,
    PDServiceOptions response_options = {}) {
  if (options.enable_disagg_pd()) {
    CHECK(kv_transfer_coordinator != nullptr)
        << "Disaggregated PD requires a KV cache transfer coordinator.";
    CHECK(distributed_worker_manager != nullptr)
        << "Disaggregated PD requires a distributed worker manager.";
    return std::make_unique<PDScheduler>(engine,
                                         options,
                                         std::move(distributed_worker_manager),
                                         std::move(model_residency_coordinator),
                                         std::move(kv_transfer_coordinator),
                                         std::move(response_options));
  }
  return std::make_unique<ContinuousScheduler<TargetEngine>>(
      engine,
      options,
      std::move(model_residency_coordinator),
      std::move(distributed_worker_manager));
}

std::unique_ptr<DiTScheduler> create_dit_scheduler(
    DiTEngine* engine,
    DiTScheduler::Options options);

}  // namespace xllm
