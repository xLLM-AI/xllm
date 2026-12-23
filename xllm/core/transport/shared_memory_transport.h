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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/runtime/forward_params.h"
#include "core/transport/packed_forward_codec.h"
#include "core/util/shared_memory_manager.h"

namespace xllm {
class Stream;

enum class InputDeviceMaterializationPolicy : int8_t {
  MATERIALIZE_ON_READ,
  DEFER_TO_WORKER_PREPARE,
};

struct ControlMetadata {
  volatile uint64_t version;
};

// Owns a shared segment and transports forward messages in its wire format.
class SharedMemoryTransport final {
 public:
  SharedMemoryTransport(const std::string& name, size_t size);
  ~SharedMemoryTransport();

  static std::string input_name(const std::string& prefix, int dp_group);
  static std::string output_name(const std::string& prefix, int rank);

  // Every rank in a DP group must select the same transport before execution.
  static bool can_write_input(const ForwardInput& input, size_t segment_size) {
    return segment_size >= sizeof(ControlMetadata) &&
           PackedForwardCodec::can_write_input(
               input, segment_size - sizeof(ControlMetadata));
  }

  bool input_write(const ForwardInput& input) {
    if (!codec().input_write(input)) {
      return false;
    }
    publish();
    return true;
  }

  bool input_read(ForwardInput& input,
                  const torch::Device& device,
                  InputDeviceMaterializationPolicy policy =
                      InputDeviceMaterializationPolicy::MATERIALIZE_ON_READ);

  bool output_write(
      const ForwardOutput& output,
      const std::vector<SpeculativeTokenStats>& speculative_token_stats);

  // Read into owned storage and replace the destination only on success.
  bool output_read(RawForwardOutput& output);

  // Permanently cancel input reads on this transport without publishing
  // a synthetic request or changing the shared segment for other readers.
  void stop_input_read();
  bool input_read_stopped() const {
    return input_read_stopped_.load(std::memory_order_relaxed);
  }
  void publish_input_error();

  void* base_address() const { return segment_.base_address(); }
  void* payload_data() const { return control_ptr_ + 1; }
  int64_t payload_capacity() const {
    return segment_.size() - sizeof(ControlMetadata);
  }
  const std::string& name() const { return segment_.name(); }
  bool wait_for_input();
  void wait_for_output();
  void publish();

 private:
  PackedForwardCodec codec() const;

  SharedMemoryManager segment_;
  std::atomic<bool> input_read_stopped_{false};
  uint64_t last_version_ = 0;
  ControlMetadata* const control_ptr_;
  std::unique_ptr<Stream> stream_;
};
}  // namespace xllm
