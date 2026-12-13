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

#include "core/transport/shared_memory_transport.h"

#include <glog/logging.h>

#include <chrono>
#include <thread>

#include "core/framework/config/execution_config.h"
#include "core/platform/stream.h"
#include "core/transport/packed_forward_codec.h"
#include "core/util/net.h"

namespace xllm {
namespace {
constexpr std::chrono::microseconds kPollInterval{1};
constexpr size_t kHeaderSize = sizeof(uint64_t);
static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
}  // namespace

SharedMemoryTransport::SharedMemoryTransport(const std::string& name,
                                             size_t size)
    : segment_(name, [size] {
        CHECK_GE(size, kHeaderSize);
        return size;
      }()) {}

SharedMemoryTransport::~SharedMemoryTransport() = default;

std::string SharedMemoryTransport::input_name(const std::string& master_addr,
                                              int dp_group) {
  return "xllm_" + net::extract_port(master_addr) + "_dpg_" +
         std::to_string(dp_group) + "_input";
}

std::string SharedMemoryTransport::output_name(const std::string& master_addr,
                                               int rank) {
  return "xllm_" + net::extract_port(master_addr) + "_rank_" +
         std::to_string(rank) + "_output";
}

void SharedMemoryTransport::stop_input_read() {
  input_read_stopped_.store(true, std::memory_order_relaxed);
}

bool SharedMemoryTransport::wait_for_input() {
  const std::atomic_ref<uint64_t> published_version(
      *static_cast<uint64_t*>(segment_.base_address()));
  while (!input_read_stopped_.load(std::memory_order_relaxed)) {
    const uint64_t version = published_version.load(std::memory_order_acquire);
    if (version != last_version_) {
      last_version_ = version;
      return true;
    }
    std::this_thread::sleep_for(kPollInterval);
  }
  return false;
}

bool SharedMemoryTransport::can_write_input(const DiTForwardInput& input,
                                            size_t segment_size) {
  return segment_size >= kHeaderSize &&
         PackedForwardCodec::can_write_input(input, segment_size - kHeaderSize);
}
bool SharedMemoryTransport::input_write(const DiTForwardInput& input) {
  if (!codec().input_write(input)) {
    return false;
  }
  publish();
  return true;
}

bool SharedMemoryTransport::can_write_input(const ForwardInput& input,
                                            size_t segment_size) {
  return segment_size >= kHeaderSize &&
         PackedForwardCodec::can_write_input(input, segment_size - kHeaderSize);
}
bool SharedMemoryTransport::write_token_input(const ForwardInput& input) {
  if (!codec().write_token_input(input)) {
    return false;
  }
  publish();
  return true;
}

bool SharedMemoryTransport::input_read(DiTForwardInput& input) {
  return wait_for_input() && codec().input_read(input);
}

bool SharedMemoryTransport::read_token_input(
    ForwardInput& input,
    const torch::Device& device,
    InputDeviceMaterializationPolicy policy) {
  if (!wait_for_input()) {
    return false;
  }

  Stream* input_copy_stream = nullptr;
  if (policy == InputDeviceMaterializationPolicy::MATERIALIZE_ON_READ &&
      detail::supports_contiguous_input_buffer(device.type()) &&
      ExecutionConfig::get_instance().use_contiguous_input_buffer()) {
    if (!input_copy_stream_) {
      input_copy_stream_ = std::make_unique<Stream>(device);
    }
    input_copy_stream = input_copy_stream_.get();
  }
  return codec().read_token_input(input, device, input_copy_stream);
}

void SharedMemoryTransport::publish() {
  std::atomic_ref<uint64_t>(*static_cast<uint64_t*>(segment_.base_address()))
      .store(++last_version_, std::memory_order_release);
}
void SharedMemoryTransport::wait_for_output() {
  const std::atomic_ref<uint64_t> published_version(
      *static_cast<uint64_t*>(segment_.base_address()));
  uint64_t version = published_version.load(std::memory_order_acquire);
  while (version == last_version_) {
    std::this_thread::sleep_for(kPollInterval);
    version = published_version.load(std::memory_order_acquire);
  }
  last_version_ = version;
}
PackedForwardCodec SharedMemoryTransport::codec() const {
  return PackedForwardCodec(
      static_cast<char*>(segment_.base_address()) + kHeaderSize,
      static_cast<size_t>(segment_.size()) - kHeaderSize);
}

bool SharedMemoryTransport::output_write(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& stats) {
  if (!codec().write_token_output(output, stats)) {
    return false;
  }
  publish();
  return true;
}
bool SharedMemoryTransport::output_read(RawForwardOutput& output) {
  wait_for_output();
  return codec().read_token_output(output);
}

bool SharedMemoryTransport::dit_output_write(const DiTForwardOutput& output) {
  if (!codec().dit_output_write(output)) {
    return false;
  }
  publish();
  return true;
}
bool SharedMemoryTransport::dit_output_read(RawForwardOutput& output) {
  wait_for_output();
  return codec().dit_output_read(output);
}
}  // namespace xllm
