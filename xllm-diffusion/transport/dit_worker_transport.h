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

#include <optional>

#include "core/transport/worker_transport.h"
#include "core/util/threadpool.h"
#include "worker.pb.h"
#include "xllm-diffusion/runtime/dit_forward_params.h"

namespace xllm {
// Borrows the worker client's RPC connection and local transport buffers. The
// distributed worker manager outlives the engine's execution transports.
class DiTWorkerTransport final {
 public:
  DiTWorkerTransport(WorkerTransport& transport,
                     const runtime::Options& options);
  folly::SemiFuture<std::optional<DiTForwardOutput>> execute_async(
      const DiTForwardInput& input);

 private:
  void execute(const DiTForwardInput& input,
               folly::Promise<std::optional<DiTForwardOutput>> promise);
  proto::DistributeWorker_Stub stub_;
  SharedMemoryTransport* input_;
  SharedMemoryTransport* output_;
  bool use_shared_memory_;
  size_t input_capacity_;
  ThreadPool threadpool_{/*num_threads=*/1,
                         /*cpu_binding=*/false,
                         /*pool_name=*/"DiTWorkerTransport.request"};
};
}  // namespace xllm
