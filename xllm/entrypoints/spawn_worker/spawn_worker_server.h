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

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "core/common/types.h"

namespace xllm {

class WorkerServer;
class WorkerType;

namespace runtime {
class Options;
}

class SpawnWorkerServer final {
 public:
  SpawnWorkerServer(int32_t local_rank,
                    int32_t global_rank,
                    int32_t device_idx,
                    WorkerType worker_type,
                    const runtime::Options& options,
                    const std::string& communication_backend,
                    const std::string& rank_tablefile);

  ~SpawnWorkerServer();

  void run();

  static void handle_signal(int signum);

 private:
  std::atomic<bool> done_{false};
  std::unique_ptr<WorkerServer> worker_server_;
};

}  // namespace xllm
