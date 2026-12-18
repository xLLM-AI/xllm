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

#include <glog/logging.h>

#include <cstring>

#include "core/util/utils.h"

namespace xllm {
namespace {

bool valid_host_tensor(const torch::Tensor& tensor, torch::ScalarType dtype) {
  return tensor.device().is_cpu() && tensor.is_contiguous() &&
         tensor.scalar_type() == dtype;
}

constexpr uint64_t kForwardInputBufferAlignment = 16;

struct ForwardInputBufferEntry {
  torch::Tensor host_tensor;
  torch::Tensor& target;
  uint64_t offset;
  uint64_t aligned_bytes;
};

class ForwardInputBufferPlan {
 public:
  bool add(const torch::Tensor& tensor, torch::Tensor& target) {
    if (!tensor.defined()) {
      return true;
    }
    if (!tensor.device().is_cpu()) {
      return false;
    }
    const uint64_t aligned_bytes =
        util::align_up(tensor.nbytes(), kForwardInputBufferAlignment);
    tensor_slices_.push_back({tensor, target, total_bytes_, aligned_bytes});
    total_bytes_ += aligned_bytes;
    return true;
  }

  torch::Tensor build_host_buffer() const {
    if (total_bytes_ == 0) {
      return {};
    }
    auto buffer = torch::empty({static_cast<int64_t>(total_bytes_)},
                               torch::TensorOptions()
                                   .dtype(/*dtype=*/torch::kUInt8)
                                   .device(/*device=*/torch::kCPU)
                                   .pinned_memory(/*pinned_memory=*/true));
    auto* base = static_cast<char*>(buffer.data_ptr());
    for (const auto& entry : tensor_slices_) {
      const size_t bytes = entry.host_tensor.nbytes();
      if (bytes == 0) {
        continue;
      }
      std::memcpy(base + entry.offset,
                  entry.host_tensor.contiguous().data_ptr(),
                  bytes);
      if (entry.aligned_bytes > bytes) {
        std::memset(base + entry.offset + bytes,
                    0,
                    static_cast<size_t>(entry.aligned_bytes - bytes));
      }
    }
    return buffer;
  }

  void bind_device_views(const torch::Tensor& device_buffer) const {
    const auto* base = static_cast<const char*>(device_buffer.data_ptr());
    for (const auto& entry : tensor_slices_) {
      const void* ptr = base + entry.offset;
#if defined(USE_CUDA) || defined(USE_DCU) || defined(USE_MLU) || \
    defined(USE_MUSA)
      entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                          entry.host_tensor.scalar_type(),
                                          ptr,
                                          device_buffer);
#elif defined(USE_NPU)
      entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                          entry.host_tensor.scalar_type(),
                                          ptr);
#else
      (void)ptr;
#endif
    }
  }

 private:
  std::vector<ForwardInputBufferEntry> tensor_slices_;
  uint64_t total_bytes_ = 0;
};

bool add_sampling_to_plan(const SamplingParameters& source,
                          SamplingParameters& target,
                          ForwardInputBufferPlan& plan) {
  return plan.add(source.logits_indices(), target.logits_indices()) &&
         plan.add(source.frequency_penalties(), target.frequency_penalties()) &&
         plan.add(source.presence_penalties(), target.presence_penalties()) &&
         plan.add(source.repetition_penalties(),
                  target.repetition_penalties()) &&
         plan.add(source.temperatures(), target.temperatures()) &&
         plan.add(source.top_p(), target.top_p()) &&
         plan.add(source.min_p(), target.min_p()) &&
         plan.add(source.logits_bias(), target.logits_bias()) &&
         plan.add(source.min_token_positions(), target.min_token_positions()) &&
         plan.add(source.min_tokens_remaining(),
                  target.min_tokens_remaining()) &&
         plan.add(source.min_token_ids(), target.min_token_ids()) &&
         plan.add(source.seeds(), target.seeds()) &&
         plan.add(source.seed_offsets(), target.seed_offsets()) &&
         plan.add(source.bad_words(), target.bad_words()) &&
         plan.add(source.bad_word_suffix(), target.bad_word_suffix()) &&
         plan.add(source.prefix_tokens(), target.prefix_tokens()) &&
         plan.add(source.top_k(), target.top_k()) &&
         plan.add(source.unique_token_ids(), target.unique_token_ids()) &&
         plan.add(source.unique_token_counts(), target.unique_token_counts()) &&
         plan.add(source.unique_token_ids_lens(),
                  target.unique_token_ids_lens()) &&
         plan.add(source.do_sample(), target.do_sample()) &&
         plan.add(source.filter_bitmask(), target.filter_bitmask());
}

template <typename Attention>
bool add_attention_to_plan(const Attention& source,
                           Attention& target,
                           ForwardInputBufferPlan& plan) {
  return plan.add(source.device.kv_seq_lens, target.device.kv_seq_lens) &&
         plan.add(source.device.q_cu_seq_lens, target.device.q_cu_seq_lens) &&
         plan.add(source.device.new_cache_slots,
                  target.device.new_cache_slots) &&
         plan.add(source.device.block_tables, target.device.block_tables) &&
         plan.add(source.device.shared_full_block_table,
                  target.device.shared_full_block_table) &&
         plan.add(source.device.shared_full_slot_mapping,
                  target.device.shared_full_slot_mapping) &&
         plan.add(source.device.paged_kv_indptr,
                  target.device.paged_kv_indptr) &&
         plan.add(source.device.paged_kv_indices,
                  target.device.paged_kv_indices) &&
         plan.add(source.device.paged_kv_last_page_len,
                  target.device.paged_kv_last_page_len) &&
         plan.add(source.device.kv_cache_tokens_nums,
                  target.device.kv_cache_tokens_nums) &&
         plan.add(source.device.history_compressed_kv,
                  target.device.history_compressed_kv) &&
         plan.add(source.device.history_k_rope, target.device.history_k_rope) &&
         plan.add(source.device.ring_cur_seqlen,
                  target.device.ring_cur_seqlen) &&
         plan.add(source.device.ring_cache_seqlen,
                  target.device.ring_cache_seqlen);
}

void copy_forward_request_metadata(const ForwardInput& source,
                                   ForwardInput& target) {
  target.transfer_kv_infos = source.transfer_kv_infos;
  target.skip_sampling_for_logits_only = source.skip_sampling_for_logits_only;
  target.lm_head_output = source.lm_head_output;
  target.sample_sequence_ids = source.sample_sequence_ids;
  target.sample_prior_output_rows = source.sample_prior_output_rows;
  target.json_object_states = source.json_object_states;
  target.json_object_state_snapshots = source.json_object_state_snapshots;
  target.json_object_errors = source.json_object_errors;
}

void copy_forward_metadata(const ForwardInput& source, ForwardInput& target) {
  copy_forward_request_metadata(source, target);
  target.input_host_sample_count = source.input_host_sample_count;
  target.runtime.cache_lease = source.runtime.cache_lease;
  target.runtime.kv_slot_layout = source.runtime.kv_slot_layout;
  target.runtime.metadata_ready_event = source.runtime.metadata_ready_event;
  target.runtime.retained_device_tensors =
      source.runtime.retained_device_tensors;
}

torch::Tensor cpu_view(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.device().is_cpu() ? tensor
                                                      : torch::Tensor();
}

void set_host_views(const ForwardInput& source, ForwardInput& target) {
  target.token_ids_host = source.token_ids_host.defined()
                              ? source.token_ids_host
                              : cpu_view(source.token_ids);
  target.positions_host = source.positions_host.defined()
                              ? source.positions_host
                              : cpu_view(source.positions);
}

bool materialize_contiguous_input(const ForwardInput& source,
                                  const torch::Device& device,
                                  ForwardInput& target) {
  const auto& source_params = source.input_params;
  if (source_params.has_multimodal_input() ||
      (source_params.multimodal &&
       !source_params.multimodal->deep_stacks.empty())) {
    return false;
  }
  set_host_views(source, target);
  if ((source.token_ids.defined() && !target.token_ids_host.defined()) ||
      (source.positions.defined() && !target.positions_host.defined())) {
    return false;
  }

  auto& target_params = target.input_params;
  const auto& source_embedding = source_params.embedding;
  auto& target_embedding = target_params.embedding;
  ForwardInputBufferPlan plan;
  if (!plan.add(target.token_ids_host, target.token_ids) ||
      !add_attention_to_plan(
          source_params.attention, target_params.attention, plan) ||
      !plan.add(source_embedding.input_embedding,
                target_embedding.input_embedding) ||
      !plan.add(source_embedding.linear_state_indices,
                target_embedding.linear_state_indices) ||
      !plan.add(source_embedding.mtp_bootstrap_embeddings,
                target_embedding.mtp_bootstrap_embeddings) ||
      !plan.add(source_params.graph.attn_mask, target_params.graph.attn_mask) ||
      !plan.add(source_params.graph.tiling_data,
                target_params.graph.tiling_data) ||
      !add_sampling_to_plan(
          source.sampling_params, target.sampling_params, plan)) {
    return false;
  }

  if (!plan.add(detail::normalize_positions_for_device(target.positions_host),
                target.positions)) {
    return false;
  }

  target.input_params = source_params.clone();
  target.sampling_params = source.sampling_params;
  target_embedding.input_embedding = torch::Tensor();
  target_embedding.linear_state_indices = torch::Tensor();
  target_embedding.mtp_bootstrap_embeddings = torch::Tensor();
  target_params.graph.attn_mask = torch::Tensor();
  target_params.graph.tiling_data = torch::Tensor();

  target.runtime.input_host_buffer = plan.build_host_buffer();
  if (target.runtime.input_host_buffer.defined()) {
    target.runtime.device_input_buffer = safe_to(
        target.runtime.input_host_buffer,
        torch::TensorOptions().dtype(/*dtype=*/torch::kUInt8).device(device),
        /*non_blocking=*/true);
    plan.bind_device_views(target.runtime.device_input_buffer);
  }

  copy_forward_metadata(source, target);
  target.runtime.device_tensors_ready = true;
  return true;
}

ForwardInput prepare_forward_input(const ForwardInput& source,
                                   const torch::Device& device,
                                   torch::ScalarType dtype) {
  const bool use_vlm_transport = source.uses_vlm_transport();
  if (source.runtime.input_host_buffer_has_layout) {
    ForwardInput target;
    if (detail::unpack_from_input_host_buffer(source, target, device, dtype)) {
      if (target.runtime.device_tensors_ready) {
        if (use_vlm_transport) {
          target.runtime.input_host_buffer_has_layout = false;
        }
        return target;
      }
      return target.to(device, dtype);
    }
  }

  if (detail::supports_contiguous_input_buffer(device.type()) &&
      ExecutionConfig::get_instance().use_contiguous_input_buffer()) {
    ForwardInput target;
    if (materialize_contiguous_input(source, device, target)) {
      return target;
    }
  }

  ForwardInput target;
  set_host_views(source, target);
  target.token_ids =
      safe_to(source.host_token_ids(), device, /*non_blocking=*/true);
  target.positions = detail::normalize_positions_for_device(
      safe_to(source.host_positions(), device, /*non_blocking=*/true));
  target.input_params = source.input_params.to(device);
  target.sampling_params = source.sampling_params.to(device, dtype);
  copy_forward_metadata(source, target);
  target.runtime.input_host_buffer = source.runtime.input_host_buffer;
  target.runtime.device_input_buffer = source.runtime.device_input_buffer;
  if (!use_vlm_transport) {
    target.runtime.input_host_buffer_has_layout =
        source.runtime.input_host_buffer_has_layout;
  }
  target.runtime.device_tensors_ready = true;
  return target;
}

void copy_forward_clone_fields(const ForwardInput& source,
                               ForwardInput& target) {
  target.runtime = source.runtime;
  copy_forward_request_metadata(source, target);
  target.input_host_sample_count = source.input_host_sample_count;
  target.token_ids = source.token_ids;
  target.positions = source.positions;
  target.token_ids_host = source.token_ids_host;
  target.positions_host = source.positions_host;
  target.sampling_params = source.sampling_params;
}

void clear_independent_draft_mapping(AttentionInput& attention,
                                     bool shared_full_cache) {
  if (!shared_full_cache) {
    attention.host.shared_full_block_table = torch::Tensor();
    attention.host.shared_full_slot_mapping = torch::Tensor();
    attention.device.shared_full_block_table = torch::Tensor();
    attention.device.shared_full_slot_mapping = torch::Tensor();
  }
}

}  // namespace

ForwardInput ForwardInput::clone() const {
  ForwardInput target;
  copy_forward_clone_fields(*this, target);
  target.input_params = input_params.clone();
  return target;
}

ForwardInput ForwardInput::to(const torch::Device& device,
                              torch::ScalarType dtype) const {
  if (runtime.device_tensors_ready) {
    ForwardInput target = clone();
    if (uses_vlm_transport()) {
      target.runtime.input_host_buffer_has_layout = false;
    }
    return target;
  }
  return prepare_forward_input(*this, device, dtype);
}

ForwardInput make_llm_draft_input(const ForwardInput& target,
                                  bool shared_full_cache) {
  CHECK(!target.uses_vlm_transport() ||
        !target.runtime.input_host_buffer_has_layout ||
        target.runtime.device_tensors_ready)
      << "Cannot create an LLM draft input from an unmaterialized packed VLM "
         "input.";
  ForwardInput draft = target.clone();
  draft.input_params.multimodal.reset();
  if (target.uses_vlm_transport()) {
    draft.input_params.embedding.linear_state_slot_rows.clear();
    draft.input_params.embedding.full_block_slot_rows.clear();
    draft.input_params.embedding.full_block_lease_epochs.clear();
    draft.input_host_sample_count = kUnknownPackedSampleCount;
    draft.runtime.input_host_buffer_has_layout = false;
  }
  draft.input_params.clear_linear_attention_state();
  clear_independent_draft_mapping(draft.input_params.attention,
                                  shared_full_cache);
  return draft;
}

std::optional<int64_t> ForwardOutput::host_sequence_count() const {
  if (expert_load_data.defined() &&
      !valid_host_tensor(expert_load_data, /*dtype=*/torch::kInt64)) {
    return std::nullopt;
  }
  const auto& next_tokens = sample_output.next_tokens;
  const auto& logprobs = sample_output.logprobs;
  const auto& top_tokens = sample_output.top_tokens;
  const auto& top_logprobs = sample_output.top_logprobs;
  const auto& embeddings = sample_output.embeddings;
  const auto& mm_embeddings = sample_output.mm_embeddings;
  const bool has_tokens = next_tokens.defined();
  const auto token_shape =
      has_tokens ? next_tokens.sizes() : c10::IntArrayRef{};
  const int64_t token_rank = token_shape.size();
  if (has_tokens &&
      ((token_rank != 1 && token_rank != 2) || !next_tokens.device().is_cpu() ||
       !next_tokens.is_contiguous() ||
       (next_tokens.scalar_type() != torch::kInt32 &&
        next_tokens.scalar_type() != torch::kInt64))) {
    return std::nullopt;
  }
  const bool has_logprobs = logprobs.defined();
  if (has_logprobs &&
      (!has_tokens || logprobs.sizes() != token_shape ||
       !valid_host_tensor(logprobs, /*dtype=*/torch::kFloat32))) {
    return std::nullopt;
  }
  const bool has_top_k = top_tokens.defined();
  if (has_top_k != top_logprobs.defined() ||
      (has_top_k &&
       (!has_logprobs ||
        !valid_host_tensor(top_tokens, /*dtype=*/torch::kInt64) ||
        !valid_host_tensor(top_logprobs, /*dtype=*/torch::kFloat32) ||
        top_tokens.dim() != token_rank + 1 ||
        top_tokens.sizes() != top_logprobs.sizes() ||
        top_tokens.sizes().slice(/*N=*/0, token_rank) != token_shape))) {
    return std::nullopt;
  }

  int64_t num_sequences = has_tokens ? token_shape[0] : 0;
  if (embeddings.defined()) {
    if (!valid_host_tensor(embeddings, /*dtype=*/torch::kFloat32) ||
        embeddings.dim() != (token_rank == 2 ? 3 : 2) ||
        embeddings.numel() == 0 ||
        embeddings.sizes().slice(/*N=*/0, token_rank) != token_shape) {
      return std::nullopt;
    }
    num_sequences = embeddings.size(/*dim=*/0);
  } else if (token_rank != 2 && num_sequences == 0) {
    return static_cast<int64_t>(mm_embeddings.size());
  }
  if (mm_embeddings.size() > static_cast<size_t>(num_sequences)) {
    return std::nullopt;
  }
  return num_sequences;
}

}  // namespace xllm
