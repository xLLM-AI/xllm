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
#include <type_traits>

#include "core/runtime/vlm_forward_params.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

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
  return plan.add(source.device.q_seq_lens, target.device.q_seq_lens) &&
         plan.add(source.device.kv_seq_lens, target.device.kv_seq_lens) &&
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
         plan.add(source.device.new_cache_slot_offsets,
                  target.device.new_cache_slot_offsets) &&
         plan.add(source.device.kv_cache_start_offsets,
                  target.device.kv_cache_start_offsets) &&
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

template <typename Source, typename Target>
void copy_forward_request_metadata(const Source& source, Target& target) {
  target.transfer_kv_infos = source.transfer_kv_infos;
  target.skip_sampling_for_logits_only = source.skip_sampling_for_logits_only;
  target.return_selected_hidden = source.return_selected_hidden;
  target.sample_sequence_ids = source.sample_sequence_ids;
  target.sample_prior_output_rows = source.sample_prior_output_rows;
  target.json_object_states = source.json_object_states;
  target.json_object_state_snapshots = source.json_object_state_snapshots;
}

template <typename Input>
void copy_forward_metadata(const Input& source, Input& target) {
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

template <typename Input>
void set_host_views(const Input& source, Input& target) {
  target.token_ids_host = source.token_ids_host.defined()
                              ? source.token_ids_host
                              : cpu_view(source.token_ids);
  target.positions_host = source.positions_host.defined()
                              ? source.positions_host
                              : cpu_view(source.positions);
}

template <typename Input>
bool materialize_contiguous_input(const Input& source,
                                  const torch::Device& device,
                                  Input& target) {
  const auto& source_params = source.input_params;
  if constexpr (std::is_same_v<Input, VlmForwardInput>) {
    if (source_params.multimodal.mm_data.valid() ||
        !source_params.multimodal.deep_stacks.empty()) {
      return false;
    }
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

template <typename Input>
Input prepare_forward_input(const Input& source,
                            const torch::Device& device,
                            torch::ScalarType dtype) {
  constexpr bool is_vlm = std::is_same_v<Input, VlmForwardInput>;
#if defined(USE_CUDA)
  const bool supports_input_buffer = device.type() == torch::kCUDA;
#elif defined(USE_MLU) || defined(USE_MUSA)
  const bool supports_input_buffer = device.type() == torch::kPrivateUse1;
#elif defined(USE_NPU)
  constexpr bool supports_input_buffer = true;
#else
  constexpr bool supports_input_buffer = false;
#endif
  const bool use_contiguous_input_buffer =
      supports_input_buffer &&
      ExecutionConfig::get_instance().use_contiguous_input_buffer();
  if (source.runtime.input_host_buffer_has_layout) {
    Input target;
    if (detail::unpack_from_input_host_buffer(
            source, device, dtype, target, use_contiguous_input_buffer)) {
      if (target.runtime.device_tensors_ready) {
        if constexpr (is_vlm) {
          target.runtime.input_host_buffer_has_layout = false;
        }
        return target;
      }
      return target.to(device, dtype);
    }
  }

  if (use_contiguous_input_buffer) {
    Input target;
    if (materialize_contiguous_input(source, device, target)) {
      return target;
    }
  }

  Input target;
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
  if constexpr (!is_vlm) {
    target.runtime.input_host_buffer_has_layout =
        source.runtime.input_host_buffer_has_layout;
  }
  target.runtime.device_tensors_ready = true;
  return target;
}

template <typename Input>
void copy_forward_clone_fields(const Input& source, Input& target) {
  target.runtime = source.runtime;
  copy_forward_request_metadata(source, target);
  target.input_host_sample_count = source.input_host_sample_count;
  target.token_ids = source.token_ids;
  target.positions = source.positions;
  target.token_ids_host = source.token_ids_host;
  target.positions_host = source.positions_host;
  target.sampling_params = source.sampling_params;
  target.json_object_errors = source.json_object_errors;
}

void clear_independent_draft_mapping(LlmAttentionInput& attention,
                                     bool shared_full_cache) {
  if (!shared_full_cache) {
    attention.host.shared_full_block_table = torch::Tensor();
    attention.host.shared_full_slot_mapping = torch::Tensor();
    attention.device.shared_full_block_table = torch::Tensor();
    attention.device.shared_full_slot_mapping = torch::Tensor();
  }
}

}  // namespace

LlmForwardInput LlmForwardInput::clone() const {
  LlmForwardInput target;
  copy_forward_clone_fields(*this, target);
  target.input_params = input_params.clone();
  return target;
}

LlmForwardInput LlmForwardInput::to(const torch::Device& device,
                                    torch::ScalarType dtype) const {
  if (runtime.device_tensors_ready) {
    return clone();
  }
  return prepare_forward_input(*this, device, dtype);
}

VlmForwardInput VlmForwardInput::clone() const {
  VlmForwardInput target;
  copy_forward_clone_fields(*this, target);
  target.input_params = input_params.clone();
  return target;
}

VlmForwardInput VlmForwardInput::to(const torch::Device& device,
                                    torch::ScalarType dtype) const {
  if (runtime.device_tensors_ready) {
    auto target = clone();
    target.runtime.input_host_buffer_has_layout = false;
    return target;
  }
  return prepare_forward_input(*this, device, dtype);
}

LlmForwardInput make_llm_draft_input(const LlmForwardInput& target,
                                     bool shared_full_cache) {
  LlmForwardInput draft = target.clone();
  draft.input_params.clear_linear_attention_state();
  clear_independent_draft_mapping(draft.input_params.attention,
                                  shared_full_cache);
  return draft;
}

LlmForwardInput make_llm_draft_input(const VlmForwardInput& target,
                                     bool shared_full_cache) {
  CHECK(!target.runtime.input_host_buffer_has_layout ||
        target.runtime.device_tensors_ready)
      << "Cannot create an LLM draft input from an unmaterialized packed VLM "
         "input.";
  LlmForwardInput draft;
  draft.token_ids = target.token_ids;
  draft.positions = target.positions;
  draft.token_ids_host = target.token_ids_host;
  draft.positions_host = target.positions_host;
  auto& params = draft.input_params;
  const auto& source = target.input_params;
  params.meta = source.meta;
  detail::copy_attention_host_input(source.attention.host,
                                    params.attention.host);
  detail::copy_attention_device_input(source.attention.device,
                                      params.attention.device);
  clear_independent_draft_mapping(params.attention, shared_full_cache);
  params.attention.attention_host_buffer =
      source.attention.attention_host_buffer;
  params.attention.attention_device_buffer =
      source.attention.attention_device_buffer;
  params.attention.attention_buffer_bytes =
      source.attention.attention_buffer_bytes;
  params.attention.attention_buffer_capacity =
      source.attention.attention_buffer_capacity;
  params.attention.attention_buffer_owner =
      source.attention.attention_buffer_owner;
  params.embedding.input_embedding = source.embedding.input_embedding;
  params.embedding.embedding_ids = source.embedding.embedding_ids;
  params.embedding.request_ids = source.embedding.request_ids;
  params.embedding.extra_token_ids = source.embedding.extra_token_ids;
  params.embedding.mtp_bootstrap_row_idxes =
      source.embedding.mtp_bootstrap_row_idxes;
  params.embedding.mtp_bootstrap_embeddings =
      source.embedding.mtp_bootstrap_embeddings;
  params.parallel = source.parallel;
  params.expert = source.expert;
  params.graph = source.graph;
  params.multi_block_tables = source.multi_block_tables;
  params.prefill_without_cache = source.prefill_without_cache;
  params.num_accepted_tokens = source.num_accepted_tokens;
  params.mtp_topk_state = source.mtp_topk_state;
  params.num_accepted_tokens_host = source.num_accepted_tokens_host;
  params.attn_metadata = source.attn_metadata;
  params.enable_graph = source.enable_graph;
  draft.sampling_params = target.sampling_params;
  copy_forward_request_metadata(target, draft);
  draft.runtime = target.runtime;
  draft.runtime.input_host_buffer_has_layout = false;
  return draft;
}

}  // namespace xllm
