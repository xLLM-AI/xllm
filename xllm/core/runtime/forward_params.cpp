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

#include "core/runtime/forward_params.h"

#include <type_traits>

#include "core/runtime/vlm_forward_params.h"

namespace xllm {
namespace {

template <typename Input>
void copy_non_runtime_metadata(const Input& source, Input& target) {
  target.transfer_kv_infos = source.transfer_kv_infos;
  target.input_host_sample_count = source.input_host_sample_count;
  target.skip_sampling_for_logits_only = source.skip_sampling_for_logits_only;
  target.return_selected_hidden = source.return_selected_hidden;
  target.sample_sequence_ids = source.sample_sequence_ids;
  target.sample_prior_output_rows = source.sample_prior_output_rows;
  target.json_object_states = source.json_object_states;
  target.json_object_state_snapshots = source.json_object_state_snapshots;
  target.json_object_errors = source.json_object_errors;
}

}  // namespace

template <typename Input>
bool detail::materialize_contiguous_input(const Input& source,
                                          const torch::Device& device,
                                          Input& target) {
  const auto& source_params = source.input_params;
  if constexpr (std::is_same_v<Input, VlmForwardInput>) {
    if (source_params.multimodal.mm_data.valid() ||
        !source_params.multimodal.deep_stacks.empty()) {
      return false;
    }
  }
  source.set_host_views(target);
  if ((source.token_ids.defined() && !target.token_ids_host.defined()) ||
      (source.positions.defined() && !target.positions_host.defined())) {
    return false;
  }

  target.input_params = source_params.clone();
  target.sampling_params = source.sampling_params;
  const torch::Tensor positions =
      detail::normalize_positions_for_device(target.positions_host);
  auto& target_params = target.input_params;
  const auto& source_embedding = source_params.embedding;
  auto& target_embedding = target_params.embedding;
  const auto& source_draft_input = source_embedding.eagle_draft_input_;
  auto& target_draft_input = target_embedding.eagle_draft_input_;
  target_embedding.input_embedding = torch::Tensor();
  target_embedding.linear_state_indices = torch::Tensor();
  target_draft_input = {};
  target_params.graph.attn_mask = torch::Tensor();
  target_params.graph.tiling_data = torch::Tensor();

  detail::ForwardInputBufferPlan plan;
  if (!plan.add(target.token_ids_host, &target.token_ids) ||
      !plan.add(positions, &target.positions) ||
      !detail::add_attention_to_plan(
          source_params.attention, target_params.attention, plan) ||
      !plan.add(source_embedding.input_embedding,
                &target_embedding.input_embedding) ||
      !plan.add(source_embedding.linear_state_indices,
                &target_embedding.linear_state_indices) ||
      !plan.add(source_draft_input.draft_token_ids_,
                &target_draft_input.draft_token_ids_) ||
      !plan.add(source_draft_input.draft_hidden_states_,
                &target_draft_input.draft_hidden_states_) ||
      !plan.add(source_draft_input.draft_logits_,
                &target_draft_input.draft_logits_) ||
      !plan.add(source_params.graph.attn_mask,
                &target_params.graph.attn_mask) ||
      !plan.add(source_params.graph.tiling_data,
                &target_params.graph.tiling_data) ||
      !detail::add_sampling_to_plan(
          source.sampling_params, target.sampling_params, plan)) {
    return false;
  }

  source.copy_metadata_to(target);
  const uint64_t total_bytes = plan.prepare_layout();
  if (total_bytes > 0) {
    target.runtime.input_host_buffer = plan.build_host_buffer(total_bytes);
    target.runtime.device_input_buffer =
        safe_to(target.runtime.input_host_buffer,
                device,
                /*non_blocking=*/true);
    plan.bind_device_views(target.runtime.device_input_buffer, device);
  }

  target.runtime.device_tensors_ready = true;
  target.runtime.input_host_buffer_has_layout = false;
  return true;
}

void LlmForwardInput::copy_non_runtime_metadata_to(
    LlmForwardInput& inputs) const {
  copy_non_runtime_metadata(*this, inputs);
}

void VlmForwardInput::copy_non_runtime_metadata_to(
    VlmForwardInput& inputs) const {
  copy_non_runtime_metadata(*this, inputs);
}

LlmForwardInput LlmForwardInput::to(const torch::Device& device,
                                    torch::ScalarType dtype) const {
  if (runtime.device_tensors_ready) {
    return clone();
  }

  if (runtime.input_host_buffer_has_layout) {
    LlmForwardInput buffer_inputs;
    const bool materialize_device_buffer =
        ::xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer() &&
        detail::supports_contiguous_forward_input_buffer(device);
    if (detail::unpack_from_input_host_buffer(
            *this, device, dtype, buffer_inputs, materialize_device_buffer)) {
      if (buffer_inputs.runtime.device_tensors_ready) {
        return buffer_inputs;
      }
      return buffer_inputs.to(device, dtype);
    }
  }

  if (::xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer() &&
      detail::supports_contiguous_forward_input_buffer(device)) {
    LlmForwardInput contiguous_inputs;
    if (detail::materialize_contiguous_input(
            *this, device, contiguous_inputs)) {
      return contiguous_inputs;
    }
  }

  LlmForwardInput inputs;
  set_host_views(inputs);
  const torch::Tensor& source_token_ids =
      inputs.token_ids_host.defined() ? inputs.token_ids_host : token_ids;
  const torch::Tensor& source_positions =
      inputs.positions_host.defined() ? inputs.positions_host : positions;
  inputs.token_ids = safe_to(source_token_ids, device, /*non_blocking=*/true);
  inputs.positions = detail::normalize_positions_for_device(
      safe_to(source_positions, device, /*non_blocking=*/true));
  inputs.input_params = input_params.to(device);
  inputs.sampling_params = sampling_params.to(device, dtype);
  copy_metadata_to(inputs);
  inputs.runtime.input_host_buffer = runtime.input_host_buffer;
  inputs.runtime.device_input_buffer = runtime.device_input_buffer;
  inputs.runtime.input_host_buffer_has_layout =
      runtime.input_host_buffer_has_layout;
  inputs.runtime.device_tensors_ready = true;
  return inputs;
}

template bool detail::materialize_contiguous_input(const VlmForwardInput&,
                                                   const torch::Device&,
                                                   VlmForwardInput&);

}  // namespace xllm
