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

#include <sys/types.h>
#include <torch/types.h>

#include <cstdint>
#include <string>
#include <thread>

#include "common/macros.h"
#include "core/util/blocking_counter.h"

namespace xllm {
class WorkerType;
namespace runtime {
class Options;
}  // namespace runtime

class WorkerServer final {
 public:
  WorkerServer(int32_t global_rank,
               const torch::Device& d,
               const runtime::Options& options,
               WorkerType worker_type,
               bool use_spawn_worker = false);

  ~WorkerServer();

  void wait_until_ready() { ready_.wait(); }

 private:
  DISALLOW_COPY_AND_ASSIGN(WorkerServer);

  void create_server(const runtime::Options& options,
                     const torch::Device& d,
                     int32_t global_rank,
                     WorkerType worker_type);

  void create_spawn_server(int32_t global_rank,
                           const torch::Device& d,
                           const runtime::Options& options,
                           WorkerType worker_type);

  BlockingCounter ready_{1};
  std::thread worker_thread_;
  pid_t spawned_worker_pid_ = -1;
  std::string server_name_;
};

}  // namespace xllm
