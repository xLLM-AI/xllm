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

#include "worker.pb.h"

namespace xllm {

namespace runtime {
class Options;
}
struct ParallelArgs;
class SharedMemoryTransport;
class WorkerType;

// The server must accept RPCs before rendezvous. Process groups can only be
// constructed after every rank has registered its address.
class WorkerEndpoint : public proto::DistributeWorker {
 public:
  virtual void initialize(const ParallelArgs& startup,
                          WorkerType type,
                          std::unique_ptr<SharedMemoryTransport> input,
                          std::unique_ptr<SharedMemoryTransport> output) = 0;
  virtual void begin_shutdown() = 0;

  // A backend can serve its execution protocol on the same channel as the
  // common worker control methods. The endpoint owns the returned service.
  virtual google::protobuf::Service* backend_service() { return nullptr; }
};

using WorkerEndpointFactory =
    std::function<std::shared_ptr<WorkerEndpoint>(const runtime::Options&,
                                                  const torch::Device&)>;

}  // namespace xllm
