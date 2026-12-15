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
#include "core/framework/model/model_type.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

#if defined(USE_NPU)
bool DSparkWorkerImpl::init_model(const std::string& model_weights_path,
                                  int32_t random_seed,
                                  MasterStatus master_status) {
  proposal_graphs_.clear();
  return DFlashWorkerImpl::init_model(
      model_weights_path, random_seed, master_status);
}
#endif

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

  const torch::Tensor anchors = anchor_token_ids(input);
  const int32_t num_speculative_tokens = options_.num_speculative_tokens();

  const ForwardOutput draft_output =
      run_draft_forward(query_input, draft_forward_input, prepare_stream_.get())
          .value();
  prepare_validate_inputs(input, validate_input);

  const auto base_logits = draft_output.logits.view(
      {-1, num_speculative_tokens, draft_output.logits.size(/*dim=*/-1)});
  const bool probabilistic = options_.enable_probabilistic_draft();
  auto sampling = input.sampling_params;
  prepare_draft_sampling(probabilistic, sampling);
  sampling = sampling.to(base_logits.device(), base_logits.scalar_type());

  const int64_t num_reqs = base_logits.size(/*dim=*/0);
  const int64_t draft_vocab_size = base_logits.size(/*dim=*/-1);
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
  auto propose = [&](const torch::Tensor& proposal_logits,
                     const torch::Tensor& proposal_anchors) {
    auto token_ids = torch::empty({num_reqs, num_speculative_tokens},
                                  proposal_anchors.options());
    const auto workspace =
        !retain_draft_logits || remap_draft_logits
            ? torch::empty({num_reqs, draft_vocab_size}, logits_options)
            : torch::Tensor();
    auto previous = proposal_anchors;
    for (int64_t step = 0; step < num_speculative_tokens; ++step) {
      auto bias = draft_impl_->get_causal_lm()->dspark_markov_bias(previous);
      CHECK_EQ(bias.sizes(), torch::IntArrayRef({num_reqs, draft_vocab_size}))
          << "DSpark markov bias must be [rows, draft_model_vocab].";
      torch::Tensor step_logits = workspace.defined()
                                      ? workspace
                                      : draft_logits.select(/*dim=*/1, step);
      torch::add_out(
          step_logits, proposal_logits.select(/*dim=*/1, step), bias);

      auto sampled = sample(step_logits, sampling);
      maybe_broadcast_spec_tokens(sampled.next_tokens,
                                  sampling.sampling_mode());
      if (remap_draft_logits) {
        draft_vocab_.draft_id_to_target_id(
            sampled.next_tokens,
            &step_logits,
            draft_logits.select(/*dim=*/1, step));
      } else {
        draft_vocab_.draft_id_to_target_id(sampled.next_tokens);
      }
      token_ids.select(/*dim=*/1, step).copy_(sampled.next_tokens);
      previous = sampled.next_tokens;
    }
    return token_ids;
  };

  torch::Tensor token_ids;
#if defined(USE_NPU)
  // Capture only fixed greedy shapes with no request-owned logits transforms
  // or CP broadcasts. Each graph retains a full block of vocabulary logits.
  constexpr int64_t kMaxProposalBatch = 32;
  const bool capture_proposal =
      options_.enable_graph() && !probabilistic &&
      parallel_args_.cp_size() == 1 &&
      is_deepseek_v4_family(impl_->context_.get_model_args().model_type()) &&
      num_reqs > 0 && num_reqs <= kMaxProposalBatch &&
      (num_reqs & (num_reqs - 1)) == 0 && !sampling.logits_bias().defined() &&
      !sampling.repetition_penalties().defined() &&
      !sampling.frequency_penalties().defined() &&
      !sampling.presence_penalties().defined();
  if (capture_proposal) {
    auto graph =
        proposal_graphs_.try_emplace(num_reqs, base_logits, anchors, propose)
            .first;
    token_ids = graph->second.replay(base_logits, anchors);
  } else {
    token_ids = propose(base_logits, anchors);
  }
#else
  token_ids = propose(base_logits, anchors);
#endif
  COUNTER_ADD(speculative_execution_latency_seconds_draft,
              draft_timer.elapsed_seconds());
  return {std::move(token_ids), std::move(draft_logits)};
}

}  // namespace xllm
