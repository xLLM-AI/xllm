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
struct ControlMetadata {
  uint64_t version;
};
// Owns a shared segment and transports forward messages in its wire format.
class SharedMemoryTransport final {
 public:
  SharedMemoryTransport(const std::string& name, size_t size);
  ~SharedMemoryTransport();

  static std::string input_name(const std::string& master_addr, int dp_group);
  static std::string output_name(const std::string& master_addr, int rank);

  // Check transport support and capacity without copying tensor payloads.
  // Every rank in a DP group must select the same transport before execution.
  static bool can_write_input(const ForwardInput& input, size_t segment_size);

  bool write_token_input(const ForwardInput& input);
  bool read_token_input(
      ForwardInput& input,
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

  void* base_address() const { return segment_.base_address(); }
  void* payload_data() const {
    return static_cast<uint64_t*>(base_address()) + 1;
  }
  size_t payload_capacity() const { return segment_.size() - sizeof(uint64_t); }
  const std::string& name() const { return segment_.name(); }
  bool wait_for_input();
  void wait_for_output();
  void publish();

 private:
  PackedForwardCodec codec() const;

  SharedMemoryManager segment_;
  std::atomic<bool> input_read_stopped_{false};
  uint64_t last_version_ = 0;
  std::unique_ptr<Stream> input_copy_stream_;
};
}  // namespace xllm
