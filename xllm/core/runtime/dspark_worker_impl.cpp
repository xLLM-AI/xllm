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
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/types.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model/seq_lens.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

bool DSparkWorkerImpl::uses_request_row_draft_kv() const {
  return draft_impl_->context_.get_model_args().model_type() ==
         kDeepseekV41DSparkModelType;
}

bool DSparkWorkerImpl::prepare_context_kv_write(const ForwardInput& input,
                                                torch::Tensor& hidden,
                                                torch::Tensor& positions,
                                                torch::Tensor& slots) const {
  const auto& params = input.input_params;
  const auto& replay_starts = params.meta.swa_replay.decoder_starts;
  if (replay_starts.empty() || params.meta.batch_forward_type.is_decode() ||
      !uses_request_row_draft_kv()) {
    return true;
  }
  const auto query_lengths =
      util::q_seq_lens_view(params.attention.host.q_cu_seq_lens);
  const auto& kv_lengths = params.attention.host.kv_seq_lens;
  CHECK_EQ(query_lengths.size(), replay_starts.size());
  CHECK_EQ(kv_lengths.size(), replay_starts.size());
  std::vector<int64_t> tail_rows;
  tail_rows.reserve(positions.numel());
  int64_t end = 0;
  for (size_t seq = 0; seq < replay_starts.size(); ++seq) {
    end += query_lengths[seq];
    const int32_t keep =
        std::clamp(kv_lengths[seq] - replay_starts[seq], 0, query_lengths[seq]);
    for (int64_t row = end - keep; row < end; ++row) {
      tail_rows.emplace_back(row);
    }
  }
  CHECK_EQ(end, positions.numel());
  if (tail_rows.empty()) {
    return false;
  }
  if (tail_rows.size() != static_cast<size_t>(end)) {
    const torch::Tensor rows = async_h2d_tensor(tail_rows, positions.device());
    hidden = hidden.index_select(0, rows);
    positions = positions.index_select(0, rows);
    slots = slots.index_select(0, rows);
  }
  return true;
}

torch::Tensor DSparkWorkerImpl::build_draft_logits_indices(
    int32_t num_reqs) const {
  const int64_t num_logits =
      static_cast<int64_t>(num_reqs) * options_.num_speculative_tokens();
  return arange_indices(num_logits, device_);
}

std::pair<torch::Tensor, torch::Tensor> DSparkWorkerImpl::run_decode_draft(
    const ForwardInput& input,
    ForwardInput& validate_input,
    ForwardInput& draft_forward_input) {
  Timer draft_timer;

  auto query_input = make_draft_query_input(input);
  query_input.skip_sampling_for_logits_only = true;
  prepare_query_inputs(query_input);

  const int32_t num_speculative_tokens = options_.num_speculative_tokens();

  const ForwardOutput draft_output =
      run_draft_forward(query_input, draft_forward_input, prepare_stream_.get())
          .value();
  prepare_validate_inputs(input, validate_input);

  const auto base_logits = draft_output.logits.view(
      {-1, num_speculative_tokens, draft_output.logits.size(/*dim=*/-1)});
  const bool probabilistic = options_.enable_probabilistic_draft();
  auto sampling = input.sampling_params;
  // The draft forward has already selected the logits for these rows.
  sampling.logits_indices() = torch::Tensor();
  prepare_draft_sampling(probabilistic, sampling);
  sampling = sampling.to(base_logits.device(), base_logits.scalar_type());

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  // The first draft query in each row carries its corrected anchor.
  const torch::Tensor anchors = draft_forward_input.token_ids
                                    .slice(/*dim=*/0,
                                           /*start=*/0,
                                           num_reqs * num_speculative_tokens,
                                           num_speculative_tokens)
                                    .to(torch::kLong);
  if (uses_request_row_draft_kv() && draft_impl_->options().enable_graph() &&
      sampling.is_all_greedy() && !sampling.logits_bias().defined() &&
      !sampling.frequency_penalties().defined() &&
      !sampling.presence_penalties().defined() &&
      !sampling.repetition_penalties().defined() &&
      !draft_impl_->get_causal_lm()->d2t().defined()) {
    auto proposal = draft_impl_->get_causal_lm()->dspark_greedy_proposal(
        base_logits, anchors);
    if (proposal.defined()) {
      COUNTER_ADD(speculative_execution_latency_seconds_draft,
                  draft_timer.elapsed_seconds());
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
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return {std::move(token_ids), std::move(draft_logits)};
}

}  // namespace xllm
