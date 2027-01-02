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

#include <folly/futures/Future.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>

#include "core/transport/shared_memory_transport.h"

namespace xllm {
namespace runtime {
class Options;
}  // namespace runtime

class ShmChannel final {
 public:
  ShmChannel(int32_t rank, const runtime::Options& options);

  bool try_execute(const ForwardInput& input,
                   folly::Promise<std::optional<RawForwardOutput>>& promise);

  SharedMemoryTransport* input() const { return input_shm_manager_.get(); }
  SharedMemoryTransport* output() const { return output_shm_manager_.get(); }

 private:
  const size_t input_shm_size_;
  bool enabled_ = true;
  std::unique_ptr<SharedMemoryTransport> input_shm_manager_;
  std::unique_ptr<SharedMemoryTransport> output_shm_manager_;
};

}  // namespace xllm
