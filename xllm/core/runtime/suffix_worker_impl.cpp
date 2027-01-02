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

#include "suffix_worker_impl.h"

#include <c10/core/StreamGuard.h>

#include <algorithm>
#include <utility>

#include "common/metrics.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "util/slice.h"
#include "util/timer.h"

namespace xllm {

SuffixWorkerImpl::SuffixWorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options)
    : SpeculativeWorkerImpl(parallel_args, device, options),
      suffix_cache_(options_.speculative_suffix_cache_max_depth(),
                    options_.speculative_suffix_max_cached_requests()) {}

bool SuffixWorkerImpl::prepare_model_decode_continuation(
    ForwardInput& inputs,
    const ForwardOutput& prior_output) {
  auto& input_params = inputs.input_params;
  const int32_t num_sequences = input_params.meta.num_sequences;
  const int32_t block_size = options_.block_size();

  const auto& next_tokens = prior_output.sample_output.next_tokens;
  const auto last_token_ids =
      to_cpu_contiguous(next_tokens.flatten(), /*dtype=*/torch::kInt64);
  const Slice<int64_t> last_tokens_ids_slice =
      tensor_slice<int64_t>(last_token_ids);
  const int32_t last_step_decode_num =
      next_tokens.dim() == 2 ? next_tokens.sizes().back() : 1;

  DecodeBuildBuffers buf;
  DecodeBatchContext batch_ctx = make_decode_batch_context(inputs);
  prepare_decode_buffers(buf,
                         batch_ctx,
                         static_cast<size_t>(num_sequences),
                         /*emit_block_tables=*/false);
  buf.out_kv_seq_lens.reserve(batch_ctx.num_requests);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const auto [token_id, position_offset] =
        resolve_token_with_position_offset(batch_ctx.token_ids[seq_id],
                                           last_tokens_ids_slice,
                                           last_step_decode_num);
    DecodeTokenInput token_input;
    token_input.req_id = seq_id;
    token_input.token_id = token_id;
    token_input.position_offset = position_offset;
    append_decode_token(batch_ctx, token_input, block_size, buf);
    append_decode_request(batch_ctx, seq_id, block_size, buf);
  }

  set_token_position_tensors(inputs, buf);
  update_kv_lengths_and_slots(input_params, buf);
  input_params.attention.rebuild_device_buffer(device_.unwrap());
  return true;
}

std::optional<ForwardOutput> SuffixWorkerImpl::step_empty(
    const ForwardInput& input) {
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    auto output = this->impl_->step(input);
    output->sample_output.clear_embeddings();
    return output;
  } else {
    ForwardInput new_input = input.clone();
    scale_decode_parallel_token_counts(new_input.input_params,
                                       options_.num_speculative_tokens() + 1);

    auto output = run_target_forward(new_input);
    output.sample_output.clear_embeddings();
    return output;
  }
}

std::optional<ForwardOutput> SuffixWorkerImpl::step_prefill(
    const ForwardInput& input) {
  ForwardOutput output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    output = run_target_forward(input);
  }

  const auto& input_params = input.input_params;
  const auto& embedding = input_params.embedding;
  const auto& request_ids = embedding.request_ids;
  const size_t num_samples = input.sampling_params.num_sample_seqs();
  const auto& sampled = output.sample_output.next_tokens;
  if (num_samples && sampled.defined() &&
      sampled.numel() == static_cast<int64_t>(num_samples) &&
      request_ids.size() == num_samples &&
      embedding.embedding_ids.size() == num_samples) {
    const auto responses =
        to_cpu_contiguous(sampled.flatten(), /*dtype=*/torch::kInt);
    const auto next_tokens = tensor_slice(responses);
    const auto token_ids = tensor_slice(input.token_ids_host);
    const auto& host = input_params.attention.host;
    const auto& offsets = host.q_cu_seq_lens;
    torch::Tensor indices;
    if (num_samples + 1 != offsets.size() ||
        std::ranges::any_of(request_ids, &std::string::empty)) {
      indices = to_cpu_contiguous(input.sampling_params.logits_indices(),
                                  /*dtype=*/torch::kInt);
    }
    const auto* positions =
        indices.defined() ? indices.const_data_ptr<int32_t>() : nullptr;
    size_t seq = 0;
    for (size_t sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
      const auto& id = request_ids[sample_idx];
      const int32_t slot = embedding.embedding_ids[sample_idx];
      if (id.empty() || slot < 0 || next_tokens[sample_idx] < 0) {
        continue;
      }
      if (positions) {
        while (offsets[seq + 1] <= positions[sample_idx]) {
          ++seq;
        }
      } else {
        seq = sample_idx;
      }
      suffix_cache_.prefill(slot,
                            id,
                            token_ids.slice(offsets[seq], offsets[seq + 1]),
                            next_tokens[sample_idx],
                            input_params.meta.batch_forward_type.has_decode() &&
                                host.kv_cache_tokens_nums[seq] > 0);
    }
  }

  output.sample_output.clear_embeddings();
  return finalize_step_output(std::move(output));
}

std::optional<ForwardOutput> SuffixWorkerImpl::step_decode(
    const ForwardInput& input) {
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  const int32_t num_val_tokens = num_speculative_tokens + 1;
  const auto& embedding = input.input_params.embedding;
  const auto& request_ids = embedding.request_ids;
  const auto& slots = embedding.embedding_ids;
  const bool has_request_ids =
      request_ids.size() == static_cast<size_t>(num_sequences) &&
      slots.size() == request_ids.size();
  if (has_request_ids) {
    std::unordered_map<int32_t, std::string> current;
    current.reserve(request_ids.size());
    for (int32_t i = 0; i < num_sequences; ++i) {
      if (slots[i] >= 0 && !request_ids[i].empty()) {
        current.emplace(slots[i], request_ids[i]);
      }
    }
    for (const auto& [slot, id] : active_decode_slots_) {
      if (!current.contains(slot)) {
        suffix_cache_.stop_request(slot, id);
      }
    }
    active_decode_slots_ = std::move(current);
  }

  const auto input_token_ids = tensor_slice(input.token_ids_host);
  Timer draft_timer;

  std::vector<int32_t> draft_tokens_flat;
  draft_tokens_flat.reserve(static_cast<size_t>(num_sequences) *
                            num_speculative_tokens);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t fallback_token = input_token_ids[seq_id];
    if (has_request_ids && slots[seq_id] >= 0 && !request_ids[seq_id].empty()) {
      const Draft draft = suffix_cache_.speculate(slots[seq_id],
                                                  request_ids[seq_id],
                                                  fallback_token,
                                                  num_speculative_tokens);
      draft_tokens_flat.insert(draft_tokens_flat.end(),
                               draft.token_ids.begin(),
                               draft.token_ids.end());
    }
    draft_tokens_flat.resize(
        (static_cast<size_t>(seq_id) + 1) * num_speculative_tokens,
        fallback_token);
  }

  ForwardInput validate_input;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(input.runtime.metadata_ready_event))
        << "failed to wait Suffix input metadata ready event";
    prepare_validate_inputs(input, validate_input, draft_tokens_flat);
    validate_input.sampling_params.logits_indices() =
        arange_indices(validate_input.token_ids.numel(), device_);
    validate_input.runtime.metadata_ready_event =
        compute_stream_->record_event_or_sync();
  }
  const auto draft_token_ids =
      validate_input.token_ids.view({num_sequences, num_val_tokens})
          .slice(/*dim=*/1, /*start=*/1);

  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());

  ForwardOutput target_output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    target_output = run_target_forward(validate_input);
  }

  SampleOutput val_output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_validation);
    SamplingParameters verify_params = input.sampling_params;
    if (verify_params.min_token_positions().defined()) {
      // The previous overlap step may have accepted multiple proposals.
      // KV lengths count logical tokens even when mRoPE compresses positions.
      verify_params.min_tokens_remaining() =
          verify_params.min_token_positions() -
          (validate_input.input_params.attention.device.kv_seq_lens -
           num_val_tokens);
    }
    val_output = xllm::rejection_sample(
        verify_params, draft_token_ids, {}, target_output.logits);
  }

  const bool return_output = enable_schedule_overlap() || this->is_driver() ||
                             options_.eplb_worker_config().enabled;
  if (return_output || has_request_ids) {
    val_output.next_tokens =
        to_cpu_contiguous(val_output.next_tokens, /*dtype=*/torch::kInt64);
  }
  if (has_request_ids) {
    const auto accepted_tokens = tensor_slice<int64_t>(val_output.next_tokens);

    std::vector<int32_t> accepted;
    accepted.reserve(num_val_tokens);
    for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
      if (slots[seq_id] < 0 || request_ids[seq_id].empty()) {
        continue;
      }

      accepted.clear();
      for (int32_t j = 0; j < num_val_tokens; ++j) {
        const auto token = accepted_tokens[seq_id * num_val_tokens + j];
        if (token < 0) {
          break;
        }
        accepted.emplace_back(token);
      }

      if (!accepted.empty()) {
        suffix_cache_.add_active_response(slots[seq_id], accepted);
      }
    }
  }

  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

}  // namespace xllm
