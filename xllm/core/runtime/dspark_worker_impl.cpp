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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "common/metrics.h"
#include "core/common/types.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/util/pybind_helper.h"
#include "core/util/tensor_helper.h"
#include "models/llm/py_causal_lm.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

torch::Tensor greedy_target_tokens(CausalLM* model,
                                   const torch::Tensor& hidden,
                                   const SamplingParameters& params,
                                   int64_t width) {
  auto* target = dynamic_cast<PyCausalLM*>(model);
  CHECK(target != nullptr);
  torch::NoGradGuard no_grad;
  pybind11::gil_scoped_acquire gil;
  PyCausalLM::set_active_instance(target);
  return target->python_model()
      .attr("greedy_target_tokens")(
          hidden,
          optional_tensor(params.min_token_ids()),
          optional_tensor(params.min_tokens_remaining()),
          width)
      .cast<torch::Tensor>();
}

torch::Tensor sample_markov_proposal(CausalLM* model,
                                     const torch::Tensor& logits,
                                     const torch::Tensor& anchors) {
  auto* draft = dynamic_cast<PyCausalLM*>(model);
  CHECK(draft != nullptr);
  torch::NoGradGuard no_grad;
  pybind11::gil_scoped_acquire gil;
  auto sampler = draft->python_model().attr("markov_sampler");
  if (sampler.is_none()) {
    return {};
  }
  auto output = sampler(logits, anchors);
  return output.is_none() ? torch::Tensor() : output.cast<torch::Tensor>();
}

}  // namespace

DSparkWorkerImpl::~DSparkWorkerImpl() { drain_pending_execution(); }

void DSparkWorkerImpl::publish_verification() {
  if (!pending_) {
    return;
  }
  const auto& result = *pending_;
  CHECK(!result.ready || result.ready->synchronize());
  embedding_cache_->write_target_context(
      result.embedding_ids, result.request_ids, result.host_tokens);
  pending_.reset();
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_prefill(
    const ForwardInput& input) {
  publish_verification();
  return DFlashWorkerImpl::step_prefill(input);
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_empty(
    const ForwardInput& input) {
  publish_verification();
  return DFlashWorkerImpl::step_empty(input);
}

bool DSparkWorkerImpl::can_continue_on_device(const ForwardInput& input) const {
  const auto& params = input.input_params;
  if (!pending_ || params.meta.is_graph_warmup ||
      params.embedding.embedding_ids != pending_->embedding_ids ||
      params.embedding.request_ids != pending_->request_ids ||
      params.multi_block_tables.empty() || !input.transfer_kv_infos.empty() ||
      params.parallel.layer_synchronizer ||
      params.parallel.layer_wise_load_synchronizer ||
      !input.json_object_states.empty() ||
      !input.json_object_state_snapshots.empty()) {
    return false;
  }
  // Only negative anchors refer to a pending result. A prompt boundary or
  // a scheduler-supplied anchor must use the normal per-request state.
  const auto tokens = tensor_slice<int32_t>(input.token_ids_host);
  return std::all_of(
      tokens.begin(), tokens.end(), [](int32_t token) { return token < 0; });
}

std::optional<ForwardOutput> DSparkWorkerImpl::step_decode(
    const ForwardInput& raw_input) {
  if (draft_impl_->context_.get_model_args().model_type() !=
      kDeepseekV41DSparkModelType) {
    return DFlashWorkerImpl::step_decode(raw_input);
  }

  validate_decode_input(raw_input);
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  // A continuing batch can start the draft before the host has the exact
  // positions needed for target verification.
  std::optional<SubmittedDraft> early_draft;
  if (can_continue_on_device(raw_input)) {
    early_draft = submit_draft(raw_input, pending_->tokens);
  }
  publish_verification();
  auto input = prepare_decode_input(raw_input);
  return verify_draft(
      input, early_draft ? std::move(*early_draft) : submit_draft(input));
}

DSparkWorkerImpl::SubmittedDraft DSparkWorkerImpl::submit_draft(
    const ForwardInput& input,
    const torch::Tensor& accepted_tokens) {
  AUTO_COUNTER(speculative_execution_latency_seconds_draft);
  auto query_input = make_draft_query_input(input);
  query_input.skip_sampling_for_logits_only = true;
  prepare_query_inputs(query_input);
  if (accepted_tokens.defined()) {
    // The accepted-token copy was ordered on this same stream. The draft
    // reads the committed SWA ring and never writes the provisional slots.
    c10::StreamGuard guard = prepare_stream_->set_stream_guard();
    const auto offsets =
        accepted_tokens.ge(0).sum(/*dim=*/1, /*keepdim=*/true) - 1;
    const int64_t batch = accepted_tokens.size(0);
    auto anchors = query_input.token_ids.view({batch, -1}).select(1, 0);
    anchors.copy_(accepted_tokens.gather(1, offsets).flatten());
    const auto delta = offsets.to(torch::kInt32);
    query_input.positions.view({batch, -1}).add_(delta);
    auto& attention = query_input.input_params.attention;
    attention.device.kv_seq_lens.add_(delta.flatten());
    // Bound the number of ring pages copied into the captured table even
    // when the accepted prefix crosses a page boundary.
    for (int32_t& length : attention.host.kv_seq_lens) {
      length += options_.num_speculative_tokens();
    }
  }
  SubmittedDraft draft;
  draft.logits =
      run_draft_forward(query_input, draft.input, prepare_stream_.get())
          .value()
          .logits;
  return draft;
}

std::optional<ForwardOutput> DSparkWorkerImpl::verify_draft(
    const ForwardInput& input,
    SubmittedDraft draft) {
  ForwardInput validate_input;
  const auto [draft_token_ids, draft_logits] =
      sample_draft(input, validate_input, draft);
  draft.logits = torch::Tensor();
  ForwardInput target_forward_input;
  const auto& params = input.sampling_params;
  const bool python_target =
      ModelConfig::is_python_model_impl(impl_->options().model_impl());
  if (python_target && options_.cp_size() == 1 && params.is_all_greedy() &&
      !params.is_embeddings() && !params.logits_bias().defined() &&
      !params.frequency_penalties().defined() &&
      !params.presence_penalties().defined() &&
      !params.repetition_penalties().defined() &&
      !params.filter_bitmask().defined() && !params.bad_words().defined() &&
      input.json_object_states.empty() &&
      input.json_object_state_snapshots.empty()) {
    // Project just the selected rows on each TP shard for plain greedy
    // requests.
    validate_input.lm_head_output = LmHeadOutput::HIDDEN_ONLY;
    validate_input.sampling_params.min_token_ids() = params.min_token_ids();
    validate_input.sampling_params.min_tokens_remaining() =
        params.min_tokens_remaining();
  }
  auto target = run_target_forward(draft_token_ids,
                                   validate_input,
                                   target_forward_input,
                                   /*prepare_on_compute_stream=*/python_target);
  Timer validation_timer;
  SampleOutput sample;
  if (validate_input.lm_head_output == LmHeadOutput::HIDDEN_ONLY) {
    const int64_t width = draft_token_ids.size(1) + 1;
    const auto tokens =
        greedy_target_tokens(impl_->get_causal_lm(),
                             target.selected_hidden,
                             target_forward_input.sampling_params,
                             width);
    target.selected_hidden = torch::Tensor();
    sample.next_tokens = greedy_rejection_sample(
        draft_token_ids, tokens.view({draft_token_ids.size(0), width}));
  } else {
    sample =
        rejection_sample(params, draft_token_ids, draft_logits, target.logits);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());
  maybe_broadcast_spec_tokens(sample.next_tokens, params.sampling_mode());
  if (!commit_verified_slots(
          input, validate_input, target, sample.next_tokens)) {
    commit_accepted_tokens(
        input, target.sample_output.embeddings, sample.next_tokens);
  }
  if (pending_) {
    target.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(std::move(draft.input)));
    target.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(std::move(target_forward_input)));
    return finalize_step_output(
        std::move(target), std::move(sample), input.json_object_states);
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
                                        torch::TensorOptions()
                                            .dtype(torch::kInt64)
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

  if (this->enable_schedule_overlap() && !options_.enable_disagg_pd() &&
      options_.host_blocks_factor() <= 1.0 &&
      input.json_object_states.empty() &&
      input.json_object_state_snapshots.empty() &&
      !input.input_params.meta.is_graph_warmup &&
      ModelConfig::is_python_model_impl(impl_->options().model_impl())) {
    const auto& embedding = input.input_params.embedding;
    pending_.emplace(PendingVerification{embedding.embedding_ids,
                                         embedding.request_ids,
                                         device_accepted_tokens,
                                         host_accepted_tokens,
                                         host_tokens_ready});
    target_output.next_tokens_host = std::move(host_accepted_tokens);
    target_output.ready_event = std::move(host_tokens_ready);
    return true;
  }
  CHECK(host_tokens_ready == nullptr || host_tokens_ready->synchronize());
  target_output.ready_event = compute_stream_->record_event_or_sync();
  accepted_tokens = std::move(host_accepted_tokens);
  return true;
}

std::pair<torch::Tensor, torch::Tensor> DSparkWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardInput& draft_forward_input) {
  auto draft = submit_draft(input);
  auto proposal = sample_draft(input, validate_input, draft);
  draft_forward_input = std::move(draft.input);
  return proposal;
}

std::pair<torch::Tensor, torch::Tensor> DSparkWorkerImpl::sample_draft(
    const ForwardInput& input,
    ForwardInput& validate_input,
    const SubmittedDraft& draft) {
  AUTO_COUNTER(speculative_execution_latency_seconds_draft);
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();
  prepare_validate_inputs(input, validate_input);

  const auto base_logits = draft.logits.view(
      {-1, num_speculative_tokens, draft.logits.size(/*dim=*/-1)});
  const bool probabilistic = options_.enable_probabilistic_draft();
  auto sampling = input.sampling_params;
  // The draft forward has already selected the logits for these rows.
  sampling.logits_indices() = torch::Tensor();
  prepare_draft_sampling(probabilistic, sampling);
  sampling = sampling.to(base_logits.device(), base_logits.scalar_type());

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  // The first draft query in each row carries its corrected anchor.
  const torch::Tensor anchors = draft.input.token_ids
                                    .slice(/*dim=*/0,
                                           /*start=*/0,
                                           num_reqs * num_speculative_tokens,
                                           num_speculative_tokens)
                                    .to(torch::kLong);
  if (draft_impl_->context_.get_model_args().model_type() ==
          kDeepseekV41DSparkModelType &&
      draft_impl_->options().enable_graph() && sampling.is_all_greedy() &&
      !sampling.logits_bias().defined() &&
      !sampling.frequency_penalties().defined() &&
      !sampling.presence_penalties().defined() &&
      !sampling.repetition_penalties().defined() &&
      !draft_impl_->get_causal_lm()->d2t().defined()) {
    auto proposal = sample_markov_proposal(
        draft_impl_->get_causal_lm(), base_logits, anchors);
    if (proposal.defined()) {
      return {std::move(proposal), {}};
    }
  }

  const int64_t draft_vocab_size = base_logits.size(/*dim=*/-1);
  auto token_ids =
      torch::empty({num_reqs, num_speculative_tokens}, anchors.options());
  const auto logits_options = probabilistic
                                  ? base_logits.options().dtype(torch::kFloat32)
                                  : base_logits.options();
  const bool retain_draft_logits =
      sampling.sampling_mode() != SamplingMode::GREEDY &&
      !input.sampling_params.seeds().defined();
  const int64_t target_vocab_size = draft_vocab_.target_vocab_size();
  const bool remap_draft_logits =
      retain_draft_logits && draft_vocab_size != target_vocab_size;
  auto draft_logits =
      retain_draft_logits
          ? torch::empty({num_reqs, num_speculative_tokens, target_vocab_size},
                         logits_options)
          : torch::Tensor();
  if (remap_draft_logits) {
    draft_logits.fill_(-std::numeric_limits<float>::infinity());
  }
  const auto workspace =
      !retain_draft_logits || remap_draft_logits
          ? torch::empty({num_reqs, draft_vocab_size}, logits_options)
          : torch::Tensor();
  auto previous = anchors;
  for (int64_t step = 0; step < num_speculative_tokens; ++step) {
    auto bias = draft_impl_->get_causal_lm()->dspark_markov_bias(previous);
    CHECK_EQ(bias.sizes(), torch::IntArrayRef({num_reqs, draft_vocab_size}))
        << "DSpark markov bias must be [rows, draft_model_vocab].";
    torch::Tensor step_logits =
        workspace.defined() ? workspace : draft_logits.select(/*dim=*/1, step);
    torch::add_out(step_logits, base_logits.select(/*dim=*/1, step), bias);

    auto sampled = sample(step_logits, sampling);
    maybe_broadcast_spec_tokens(sampled.next_tokens, sampling.sampling_mode());
    if (remap_draft_logits) {
      draft_vocab_.draft_id_to_target_id(sampled.next_tokens,
                                         &step_logits,
                                         draft_logits.select(/*dim=*/1, step));
    } else {
      draft_vocab_.draft_id_to_target_id(sampled.next_tokens);
    }
    token_ids.select(/*dim=*/1, step).copy_(sampled.next_tokens);
    previous = sampled.next_tokens;
  }
  return {std::move(token_ids), std::move(draft_logits)};
}

}  // namespace xllm
