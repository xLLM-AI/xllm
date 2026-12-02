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

#include <type_traits>
#include <utility>

#include "common/metrics.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/util/tensor_helper.h"
#include "runtime/vlm_forward_params.h"
#include "util/slice.h"
#include "util/timer.h"

namespace xllm {

template <typename TargetInput>
SuffixWorkerImpl<TargetInput>::SuffixWorkerImpl(
    const ParallelArgs& parallel_args,
    const torch::Device& device,
    const runtime::Options& options)
    : SpeculativeWorkerImpl<TargetInput>(
          parallel_args,
          device,
          options,
          options,
          std::is_same_v<TargetInput, VlmForwardInput> ? WorkerType::VLM
                                                       : WorkerType::LLM),
      suffix_cache_(options_.speculative_suffix_cache_max_depth(),
                    options_.speculative_suffix_max_cached_requests()) {}

template <typename TargetInput>
bool SuffixWorkerImpl<TargetInput>::prepare_model_decode_continuation(
    TargetInput& inputs,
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
                         /*emit_kv_len=*/true,
                         /*emit_block_tables=*/false);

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
  }

  set_token_position_tensors(inputs, buf.out_token_ids, buf.out_positions);
  update_kv_lengths_and_slots(input_params, buf);
  input_params.attention.rebuild_device_buffer(device_.unwrap());
  return true;
}

template <typename TargetInput>
std::optional<ForwardOutput> SuffixWorkerImpl<TargetInput>::step_empty(
    const TargetInput& input) {
  if (!input.input_params.meta.batch_forward_type.is_decode()) {
    auto output = this->impl_->step(input);
    output->sample_output.embeddings = torch::Tensor();
    return output;
  } else {
    TargetInput new_input = input.clone();
    scale_decode_parallel_token_counts(new_input.input_params,
                                       options_.num_speculative_tokens() + 1);

    auto output = run_target_forward(new_input);
    output.sample_output.embeddings = torch::Tensor();
    return output;
  }
}

template <typename TargetInput>
std::optional<ForwardOutput> SuffixWorkerImpl<TargetInput>::step_prefill(
    const TargetInput& input) {
  ForwardOutput output;
  {
    AUTO_COUNTER(speculative_execution_latency_seconds_target);
    output = run_target_forward(input);
  }

  const auto& input_params = input.input_params;
  const int32_t num_sequences = input_params.meta.num_sequences;
  const auto& request_ids = input_params.embedding.request_ids;

  if (request_ids.size() == static_cast<size_t>(num_sequences)) {
    const auto token_ids = tensor_slice(input.token_ids_host);

    int32_t start_idx = 0;
    for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
      int32_t q_len =
          input_params.attention.host.q_seq_lens[static_cast<size_t>(seq_id)];
      Slice<int32_t> seq_tokens = token_ids.slice(start_idx, start_idx + q_len);
      start_idx += q_len;

      const std::string& req_id = request_ids[seq_id];
      if (req_id.empty()) {
        continue;
      }

      suffix_cache_.start_request(req_id, seq_tokens);
    }

    if (output.sample_output.next_tokens.defined() &&
        output.sample_output.next_tokens.numel() ==
            static_cast<int64_t>(num_sequences)) {
      torch::Tensor next_tokens = to_cpu_contiguous(
          output.sample_output.next_tokens.view({-1}), torch::kInt);
      Slice<int32_t> next_tokens_slice = tensor_slice(next_tokens);
      for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
        int32_t token = next_tokens_slice[seq_id];
        if (token < 0) {
          continue;
        }
        const std::string& req_id = request_ids[seq_id];
        if (req_id.empty()) {
          continue;
        }
        suffix_cache_.add_active_response(req_id,
                                          std::span<const int32_t>(&token, 1));
      }
    }
  }

  output.sample_output.embeddings = torch::Tensor();
  return finalize_step_output(std::move(output));
}

template <typename TargetInput>
std::optional<ForwardOutput> SuffixWorkerImpl<TargetInput>::step_decode(
    const TargetInput& input) {
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  const int32_t num_sequences = input.input_params.meta.num_sequences;
  const int32_t num_val_tokens = num_speculative_tokens + 1;
  const auto& request_ids = input.input_params.embedding.request_ids;

  const bool has_request_ids =
      request_ids.size() == static_cast<size_t>(num_sequences);
  if (has_request_ids) {
    std::unordered_set<std::string> current_req_ids;
    for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
      if (!request_ids[seq_id].empty()) {
        current_req_ids.insert(request_ids[seq_id]);
      }
    }

    for (const auto& req_id : suffix_active_decode_req_ids_) {
      if (!current_req_ids.contains(req_id)) {
        suffix_cache_.stop_request(req_id);
      }
    }
    suffix_active_decode_req_ids_ = std::move(current_req_ids);
  }

  const auto input_token_ids = tensor_slice(input.token_ids_host);
  Timer draft_timer;

  std::vector<int32_t> draft_tokens_flat;
  draft_tokens_flat.reserve(static_cast<size_t>(num_sequences) *
                            num_speculative_tokens);

  for (int32_t seq_id = 0; seq_id < num_sequences; ++seq_id) {
    const int32_t fallback_token = input_token_ids[seq_id];
    if (has_request_ids && !request_ids[seq_id].empty()) {
      const Draft draft = suffix_cache_.speculate(
          request_ids[seq_id],
          std::span<const int32_t>(&fallback_token, /*count=*/1),
          num_speculative_tokens);
      draft_tokens_flat.insert(draft_tokens_flat.end(),
                               draft.token_ids.begin(),
                               draft.token_ids.end());
    }
    draft_tokens_flat.resize(
        (static_cast<size_t>(seq_id) + 1) * num_speculative_tokens,
        fallback_token);
  }

  TargetInput validate_input;
  {
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(input.runtime.metadata_ready_event))
        << "failed to wait Suffix input metadata ready event";
    prepare_validate_inputs(input,
                            validate_input,
                            /*expand_decode_metadata_per_token=*/true,
                            draft_tokens_flat);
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
    val_output = xllm::rejection_sample(
        input.sampling_params, draft_token_ids, {}, target_output.logits);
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
      const std::string& req_id = request_ids[seq_id];
      if (req_id.empty()) {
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
        suffix_cache_.add_active_response(
            req_id, std::span<const int32_t>(accepted.data(), accepted.size()));
      }
    }
  }

  return finalize_step_output(std::move(target_output),
                              std::move(val_output),
                              input.json_object_states);
}

template class SuffixWorkerImpl<LlmForwardInput>;
template class SuffixWorkerImpl<VlmForwardInput>;

}  // namespace xllm
