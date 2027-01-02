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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "runtime/forward_params.h"

namespace xllm {
namespace runtime {
class Options;
}  // namespace runtime

class SharedMemoryTransport;
class RpcChannel;
class ShmChannel;
class ForwardInputEncoding;

class WorkerTransport final {
 public:
  WorkerTransport(const std::string& worker_address,
                  int32_t rank,
                  const runtime::Options& options);
  ~WorkerTransport();
  WorkerTransport(const WorkerTransport&) = delete;
  WorkerTransport& operator=(const WorkerTransport&) = delete;

  RpcChannel& rpc();
  SharedMemoryTransport* input_shared_memory() const;
  SharedMemoryTransport* output_shared_memory() const;

  void execute_model_async(
      const ForwardInput& input,
      folly::Promise<std::optional<RawForwardOutput>>& promise,
      ForwardInputEncoding* encoding = nullptr);

 private:
  std::unique_ptr<RpcChannel> rpc_;
  std::unique_ptr<ShmChannel> shm_;
};
}  // namespace xllm
