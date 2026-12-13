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

#include "core/transport/shm_channel.h"

#include <glog/logging.h>

#include <type_traits>
#include <utility>

#include "core/framework/parallel_state/parallel_topology.h"
#include "core/runtime/options.h"

namespace xllm {

ShmChannel::ShmChannel(int32_t rank, const runtime::Options& options)
    : input_shm_size_(options.input_shm_size()) {
  const int32_t world_size =
      static_cast<int32_t>(options.devices().size()) * options.nnodes();
  const int32_t dp_local_tp_size =
      parallel_state::get_workers_per_dp_rank(world_size, options.dp_size());

  const auto& master_addr = options.master_node_addr().value();
  if (rank % dp_local_tp_size == 0) {
    input_shm_manager_ = std::make_unique<SharedMemoryTransport>(
        SharedMemoryTransport::input_name(master_addr, rank / dp_local_tp_size),
        input_shm_size_);
  }
  output_shm_manager_ = std::make_unique<SharedMemoryTransport>(
      SharedMemoryTransport::output_name(master_addr, rank),
      options.output_shm_size());
}

template <typename Input>
  requires(std::is_same_v<Input, ForwardInput> ||
           std::is_same_v<Input, DiTForwardInput>)
bool ShmChannel::try_execute(
    const Input& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  if (!enabled_) {
    return false;
  }
  constexpr bool is_dit = std::is_same_v<Input, DiTForwardInput>;
  if constexpr (is_dit) {
    if (input.model_params.stage != DiTModelParams::Stage::GENERATE) {
      return false;
    }
  }
  bool input_fits;
  if (!input_shm_manager_) {
    input_fits = SharedMemoryTransport::can_write_input(input, input_shm_size_);
  } else if constexpr (is_dit) {
    input_fits = input_shm_manager_->input_write(input);
  } else {
    input_fits = input_shm_manager_->write_token_input(input);
  }
  if (!input_fits) {
    enabled_ = false;
    LOG(ERROR) << "Shared-memory input write failed, falling back to brpc";
    return false;
  }

  auto output = std::make_optional<RawForwardOutput>();
  const bool read_ok = is_dit ? output_shm_manager_->dit_output_read(*output)
                              : output_shm_manager_->output_read(*output);
  if (!read_ok) {
    LOG(ERROR) << "Shared-memory output read failed";
    // Retrying would advance worker state twice.
    output.reset();
  }
  promise.setValue(std::move(output));
  return true;
}

template bool ShmChannel::try_execute(
    const ForwardInput&,
    folly::Promise<std::optional<RawForwardOutput>>&);
template bool ShmChannel::try_execute(
    const DiTForwardInput&,
    folly::Promise<std::optional<RawForwardOutput>>&);

}  // namespace xllm
