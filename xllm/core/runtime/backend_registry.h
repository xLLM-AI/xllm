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

#include <torch/types.h>

#include <functional>
#include <memory>
#include <string>

#include "core/runtime/forward_params.h"

namespace xllm {
class WorkerImpl;
class WorkerService;
class CollectiveCommunicatorBase;
struct ParallelArgs;
namespace runtime {
class Options;
}

struct ApplicationBackend {
  WorkerType worker_type;
  std::function<std::unique_ptr<WorkerImpl>(const ParallelArgs&,
                                            const torch::Device&,
                                            const runtime::Options&)>
      create_worker;
  std::function<std::shared_ptr<WorkerService>(const runtime::Options&,
                                               const torch::Device&)>
      create_worker_service;
  std::function<std::unique_ptr<CollectiveCommunicatorBase>(
      const ParallelArgs&,
      const runtime::Options&)>
      create_communicator;
};

// Applications register before starting worker threads or accepting requests.
void register_application_backend(std::string name, ApplicationBackend backend);
const ApplicationBackend* find_application_backend(const std::string& name);
const ApplicationBackend* find_application_backend(WorkerType worker_type);
}  // namespace xllm
