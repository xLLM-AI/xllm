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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/runtime/forward_params.h"

namespace xllm {
class Stream;

// Encodes forward messages into a bounded payload region. Publication and
// shared-memory ownership belong to the transport, not this codec.
class PackedForwardCodec final {
 public:
  PackedForwardCodec(void* data, int64_t capacity)
      : data_(static_cast<char*>(data)),
        capacity_(capacity > 0 ? static_cast<size_t>(capacity) : 0) {}

  static bool can_write_input(const ForwardInput& input, size_t capacity);
  bool input_write(const ForwardInput& input);
  bool input_read(ForwardInput& input,
                  const torch::Device& device,
                  Stream* input_copy_stream);

  bool write_token_output(const ForwardOutput& output,
                          const std::vector<SpeculativeTokenStats>& stats);
  bool read_token_output(RawForwardOutput& output);

 private:
  char* data_;
  size_t capacity_;
};
}  // namespace xllm
