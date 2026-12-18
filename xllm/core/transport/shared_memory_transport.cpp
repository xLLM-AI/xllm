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
#include "core/runtime/forward_params.h"

namespace xllm {
namespace {
constexpr std::chrono::microseconds kPollInterval{1};
}  // namespace

SharedMemoryTransport::SharedMemoryTransport(const std::string& name,
                                             size_t size)
    : segment_(name, size) {
  CHECK_GE(size, sizeof(ControlMetadata));
  control_ptr_ = static_cast<ControlMetadata*>(base_address());
  if (::xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer()) {
    stream_ = std::make_unique<Stream>();
  }
}

SharedMemoryTransport::~SharedMemoryTransport() = default;

std::string SharedMemoryTransport::input_name(const std::string& prefix,
                                              int dp_group) {
  return prefix + "_dpg_" + std::to_string(dp_group) + "_input";
}

std::string SharedMemoryTransport::output_name(const std::string& prefix,
                                               int rank) {
  return prefix + "_rank_" + std::to_string(rank) + "_output";
}

void SharedMemoryTransport::stop_input_read() {
  input_read_stopped_.store(true, std::memory_order_relaxed);
}

bool SharedMemoryTransport::wait_for_input() {
  while (!input_read_stopped_.load(std::memory_order_relaxed)) {
    if (control_ptr_->version != last_version_) {
      last_version_ = control_ptr_->version;
      std::atomic_thread_fence(std::memory_order_acquire);
      return true;
    }
    std::this_thread::sleep_for(kPollInterval);
  }
  return false;
}

bool SharedMemoryTransport::can_write_input(const DiTForwardInput& input,
                                            size_t segment_size) {
  return segment_size >= sizeof(ControlMetadata) &&
         PackedForwardCodec::can_write_input(
             input, segment_size - sizeof(ControlMetadata));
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
  return segment_size >= sizeof(ControlMetadata) &&
         PackedForwardCodec::can_write_input(
             input, segment_size - sizeof(ControlMetadata));
}
bool SharedMemoryTransport::input_write(const ForwardInput& input) {
  if (!codec().input_write(input)) {
    return false;
  }
  publish();
  return true;
}

bool SharedMemoryTransport::input_read(DiTForwardInput& input) {
  return wait_for_input() && codec().input_read(input);
}

bool SharedMemoryTransport::input_read(
    ForwardInput& input,
    const torch::Device& device,
    InputDeviceMaterializationPolicy policy) {
  return wait_for_input() && codec().input_read(input, device, policy);
}

void SharedMemoryTransport::publish() {
  std::atomic_thread_fence(std::memory_order_release);
  control_ptr_->version = ++last_version_;
}
void SharedMemoryTransport::wait_for_output() {
  while (control_ptr_->version == last_version_) {
    std::this_thread::sleep_for(kPollInterval);
  }
  last_version_ = control_ptr_->version;
  std::atomic_thread_fence(std::memory_order_acquire);
}
PackedForwardCodec SharedMemoryTransport::codec() const {
  return PackedForwardCodec(
      static_cast<char*>(base_address()) + sizeof(ControlMetadata),
      segment_.size() - sizeof(ControlMetadata),
      stream_.get());
}

bool SharedMemoryTransport::token_output_write(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& stats) {
  if (!codec().write_token_output(output, stats)) {
    return false;
  }
  publish();
  return true;
}
bool SharedMemoryTransport::token_output_read(RawForwardOutput& output) {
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
