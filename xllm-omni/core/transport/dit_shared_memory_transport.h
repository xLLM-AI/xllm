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

#include "xllm-omni/core/transport/dit_packed_codec.h"
#include "xllm/core/transport/shared_memory_transport.h"

namespace xllm_omni {
class DiTSharedMemoryTransport final {
 public:
  explicit DiTSharedMemoryTransport(xllm::SharedMemoryTransport& transport)
      : transport_(transport) {}
  static bool can_write_input(const DiTForwardInput& input, size_t capacity) {
    return capacity >= sizeof(xllm::ControlMetadata) &&
           DiTPackedForwardCodec::can_write_input(
               input, capacity - sizeof(xllm::ControlMetadata));
  }
  bool input_write(const DiTForwardInput& input) {
    if (!codec().input_write(input)) {
      return false;
    }
    transport_.publish();
    return true;
  }
  bool input_read(DiTForwardInput& input) {
    return transport_.wait_for_input() && codec().input_read(input);
  }
  bool output_write(const DiTForwardOutput& output) {
    if (!codec().dit_output_write(output)) {
      return false;
    }
    transport_.publish();
    return true;
  }
  void publish_result(const DiTForwardOutput& output) {
    // Once the input is consumed the reader needs exactly one completion.
    // Never republish the previous payload or retry an executed forward.
    if (!output_write(output)) {
      codec().write_output_error();
      transport_.publish();
    }
  }
  bool output_read(DiTForwardOutput& output) {
    transport_.wait_for_output();
    return codec().dit_output_read(output);
  }

 private:
  DiTPackedForwardCodec codec() const {
    return DiTPackedForwardCodec(transport_.payload_data(),
                                 transport_.payload_capacity());
  }
  xllm::SharedMemoryTransport& transport_;
};
}  // namespace xllm_omni
