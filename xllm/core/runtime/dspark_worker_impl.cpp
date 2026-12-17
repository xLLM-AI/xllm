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

#include "runtime/dspark_worker_impl.h"

#include <glog/logging.h>

#include <cstdint>
#include <limits>
#include <utility>

#include "common/metrics.h"
#include "core/common/types.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "models/llm/py_causal_lm.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"

namespace xllm {

std::optional<ForwardOutput> DSparkWorkerImpl::run_draft_and_verify(
    const ForwardInput& input) {
  auto* model = dynamic_cast<PyCausalLM*>(impl_->get_causal_lm());
  if (model == nullptr || !model->supports_sharded_sampling()) {
    return DFlashWorkerImpl::run_draft_and_verify(input);
  }
  ForwardInput validate_input;
  ForwardInput draft_forward_input;
  const auto [draft_token_ids, draft_logits] =
      run_decode_draft(input, validate_input, draft_forward_input);
  ForwardInput target_forward_input;
  const auto& params = input.sampling_params;
  if (options_.cp_size() == 1 && PyCausalLM::can_sample_greedy(params) &&
      input.json_object_states.empty()) {
    validate_input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
    validate_input.sampling_params.min_token_ids() = params.min_token_ids();
    validate_input.sampling_params.min_tokens_remaining() =
        params.min_tokens_remaining();
  }
  auto target = run_target_forward(draft_token_ids,
                                   validate_input,
                                   target_forward_input,
                                   /*prepare_on_compute_stream=*/true);
  Timer validation_timer;
  SampleOutput sample;
  if (validate_input.lm_head_output == LmHeadOutput::HIDDEN_ONLY) {
    sample.next_tokens =
        model->greedy_sample(target.selected_hidden,
                             target_forward_input.sampling_params,
                             draft_token_ids);
    target.selected_hidden = torch::Tensor();
  } else {
    sample =
        model->sample(target.logits, params, draft_token_ids, draft_logits);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());
  maybe_broadcast_spec_tokens(sample.next_tokens, params.sampling_mode());
  if (!commit_verified_slots(
          input, validate_input, target, sample.next_tokens)) {
    commit_accepted_tokens(
        input, target.sample_output.embeddings, sample.next_tokens);
  }
  return finish_verify(input, std::move(target), std::move(sample));
}

bool DSparkWorkerImpl::commit_verified_slots(const ForwardInput& input,
                                             const ForwardInput& verify_input,
                                             ForwardOutput& target_output,
                                             torch::Tensor& accepted_tokens) {
  const auto& parallel = input.input_params.parallel;
  if (!draft_impl_->options().enable_graph() || parallel.layer_synchronizer ||
      parallel.layer_wise_load_synchronizer ||
      !input.transfer_kv_infos.empty()) {
    return false;
  }
  const auto& slots =
      verify_input.input_params.attention.device.new_cache_slots;
  const auto& positions = verify_input.positions;
  if (!slots.defined() || slots.numel() != accepted_tokens.numel() ||
      positions.numel() != slots.numel() || accepted_tokens.device().is_cpu()) {
    return false;
  }
  const auto& embeddings = target_output.sample_output.embeddings;
  torch::Tensor host_accepted_tokens;
  StreamEventPtr host_tokens_ready;
  // Reuse the verifier's SWA slots and mask rejected tokens on device.
  // This keeps the context write at the captured width during host readback.
  auto committed_slots = slots.masked_fill(accepted_tokens.flatten().lt(0), -1);
  const auto device_accepted_tokens = accepted_tokens.to(torch::kInt64);
  const auto accepted_ready = compute_stream_->record_event_or_sync();
  {
    c10::StreamGuard guard = prepare_stream_->set_stream_guard();
    CHECK(prepare_stream_->wait_event(accepted_ready));
    host_accepted_tokens = torch::empty(device_accepted_tokens.sizes(),
                                        device_accepted_tokens.options()
                                            .device(torch::kCPU)
                                            .pinned_memory(true));
    host_accepted_tokens.copy_(device_accepted_tokens,
                               /*non_blocking=*/true);
    host_tokens_ready = prepare_stream_->record_event_or_sync();
  }
#if defined(USE_NPU)
  // Positions originate on the prepare stream. The queued write may outlive
  // the verification input.
  positions.record_stream(compute_stream_->get_stream()->unwrap());
#endif
  write_context_kv(input,
                   embeddings.flatten(0, 1),
                   positions,
                   committed_slots,
                   /*wait_for_write=*/false);

  CHECK(host_tokens_ready == nullptr || host_tokens_ready->synchronize());
  if (enable_schedule_overlap() && !options_.enable_disagg_pd() &&
      options_.host_blocks_factor() <= 1.0) {
    // The scheduler can consume accepted tokens while the draft cache write
    // finishes. The next draft reads those slots on the same compute stream.
    target_output.ready_event = std::move(host_tokens_ready);
  } else {
    target_output.ready_event = compute_stream_->record_event_or_sync();
  }
  accepted_tokens = std::move(host_accepted_tokens);
  return true;
}

std::pair<torch::Tensor, torch::Tensor> DSparkWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardInput& draft_forward_input) {
  AUTO_COUNTER(speculative_execution_latency_seconds_draft);

  auto query_input = make_draft_query_input(input);
  query_input.skip_sampling_for_logits_only = true;
  prepare_query_inputs(query_input);

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();

  const ForwardOutput draft_output =
      run_draft_forward(query_input, draft_forward_input, prepare_stream_.get())
          .value();
  const int64_t draft_vocab_size =
      draft_impl_->context_.get_model_args().draft_vocab_size();
  CHECK_EQ(draft_output.logits.size(/*dim=*/-1), draft_vocab_size);
  const int64_t target_vocab_size = draft_vocab_.target_vocab_size();
  const bool remap = draft_vocab_size != target_vocab_size;
  const auto base_logits =
      draft_output.logits.view({-1, num_speculative_tokens, draft_vocab_size});
  prepare_validate_inputs(input, validate_input);
  const bool probabilistic = options_.enable_probabilistic_draft();
  auto sampling = input.sampling_params;
  // The draft forward has already selected the logits for these rows.
  sampling.logits_indices() = torch::Tensor();
  prepare_draft_sampling(probabilistic, sampling);

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  // The first draft query in each row carries its corrected anchor.
  auto previous = draft_forward_input.token_ids
                      .slice(/*dim=*/0,
                             /*start=*/0,
                             num_reqs * num_speculative_tokens,
                             num_speculative_tokens)
                      .to(/*dtype=*/torch::kLong);
  auto* draft_model = draft_impl_->get_causal_lm();
  auto* python = dynamic_cast<PyCausalLM*>(draft_model);
  if (python && !remap && PyCausalLM::can_sample_greedy(sampling)) {
    auto tokens = python->greedy_sample_with_bias(base_logits, previous);
    if (tokens.defined()) {
      return {std::move(tokens), {}};
    }
  }
  sampling = sampling.to(base_logits.device(), base_logits.scalar_type());
  auto token_ids =
      torch::empty({num_reqs, num_speculative_tokens}, previous.options());
  const auto logits_options = probabilistic
                                  ? base_logits.options().dtype(torch::kFloat32)
                                  : base_logits.options();
  const bool retain_draft_logits =
      sampling.sampling_mode() != SamplingMode::GREEDY &&
      !input.sampling_params.seeds().defined();
  auto draft_logits =
      retain_draft_logits
          ? torch::empty({num_reqs, num_speculative_tokens, target_vocab_size},
                         logits_options)
          : torch::Tensor();
  if (remap && retain_draft_logits) {
    draft_logits.fill_(-std::numeric_limits<float>::infinity());
  }
  const auto workspace =
      !retain_draft_logits || remap
          ? torch::empty({num_reqs, draft_vocab_size}, logits_options)
          : torch::Tensor();
  for (int64_t step = 0; step < num_speculative_tokens; ++step) {
    auto bias = draft_model->dspark_markov_bias(previous);
    CHECK_EQ(bias.sizes(), torch::IntArrayRef({num_reqs, draft_vocab_size}))
        << "DSpark markov bias must be [rows, draft_model_vocab].";
    torch::Tensor step_logits =
        workspace.defined() ? workspace : draft_logits.select(/*dim=*/1, step);
    torch::add_out(step_logits, base_logits.select(/*dim=*/1, step), bias);

    auto sampled = python ? python->sample(step_logits, sampling)
                          : sample(step_logits, sampling);
    maybe_broadcast_spec_tokens(sampled.next_tokens, sampling.sampling_mode());
    if (remap) {
      draft_vocab_.draft_id_to_target_id(
          sampled.next_tokens,
          retain_draft_logits ? &step_logits : nullptr,
          retain_draft_logits ? draft_logits.select(/*dim=*/1, step)
                              : torch::Tensor());
    }
    token_ids.select(/*dim=*/1, step).copy_(sampled.next_tokens);
    previous = std::move(sampled.next_tokens);
  }
  return {std::move(token_ids), std::move(draft_logits)};
}

}  // namespace xllm
