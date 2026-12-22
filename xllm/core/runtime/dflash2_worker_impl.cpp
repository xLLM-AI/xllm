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

#include "runtime/dflash2_worker_impl.h"

#include <glog/logging.h>

#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "common/metrics.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/sampling/logits_processor.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "core/util/tensor_helper.h"
#include "runtime/forward_params.h"
#include "runtime/llm_worker_impl.h"
#include "util/timer.h"

namespace xllm {

bool DFlash2WorkerImpl::init_model(const std::string& model_weights_path,
                                   int32_t random_seed,
                                   MasterStatus master_status) {
  const bool result = DFlashWorkerImpl::init_model(
      model_weights_path, random_seed, master_status);
  if (result && draft_impl_->get_status() == WorkerImpl::Status::LOADED) {
    CHECK(!target_is_hybrid_recurrent_ || impl_->options().enable_graph())
        << "DFlash2 requires ACL Graph to preserve hybrid recurrent target "
           "checkpoints.";
    if (options_.enable_probabilistic_draft()) {
      const ModelArgs& draft_args = draft_impl_->context_.get_model_args();
      const ModelArgs& target_args = impl_->context_.get_model_args();
      CHECK_EQ(draft_args.draft_vocab_size(), target_args.vocab_size())
          << "DFlash2 probabilistic drafts require draft and target vocabulary "
             "sizes to match.";
    }
  }
  return result;
}

std::optional<ForwardOutput> DFlash2WorkerImpl::run_draft_and_verify(
    const ForwardInput& input) {
  ForwardInput validate_input;
  ForwardInput draft_forward_input;
  torch::Tensor draft_token_ids;
  torch::Tensor draft_logprobs;
  torch::Tensor draft_token_logprobs;
  torch::Tensor candidate_ids;
  {
    Timer draft_timer;
    const int32_t batch_size = input.input_params.meta.num_sequences;
    const int32_t num_speculative_tokens = options_.num_speculative_tokens();
    const auto& draft_device = draft_impl_->device();

    ForwardOutput draft_output;
    torch::Tensor anchors;
    if (pending_draft_context_) {
      auto pending = std::move(*pending_draft_context_);
      pending_draft_context_.reset();
      draft_forward_input = std::move(pending.prepared_input);
      draft_output = std::move(pending.output);
      anchors = std::move(pending.anchors);
      prepare_validate_inputs(input, validate_input);
    } else {
      auto query_input = make_draft_query_input(input);
      query_input.skip_sampling_for_logits_only = true;
      prepare_query_inputs(query_input);
      anchors = anchor_token_ids(input);
      query_input.lm_head_output = LmHeadOutput::LOGITS_AND_HIDDEN;
      draft_output =
          run_draft_forward(
              query_input, draft_forward_input, prepare_stream_.get())
              .value();
      prepare_validate_inputs(input, validate_input);
    }

    SamplingParameters draft_sampling_params = input.sampling_params;
    prepare_draft_sampling(options_.enable_probabilistic_draft(),
                           draft_sampling_params);
    const auto temperatures =
        safe_to(draft_sampling_params.temperatures(),
                torch::device(draft_device).dtype(/*dtype=*/torch::kFloat32),
                /*non_blocking=*/true);
    const bool probabilistic =
        draft_sampling_params.sampling_mode() != SamplingMode::GREEDY;
    torch::Tensor selector_noise;
    if (probabilistic) {
      const auto selector_top_k =
          draft_impl_->context_.get_model_args().dflash2_selector_top_k();
      selector_noise =
          gumbel_noise(draft_sampling_params,
                       {batch_size, num_speculative_tokens, selector_top_k},
                       draft_device);
      this->broadcast_spec_tokens(selector_noise);
    }

    const auto unary_logits =
        draft_output.logits.view({batch_size,
                                  num_speculative_tokens,
                                  draft_output.logits.size(/*dim=*/-1)});
    const auto hidden_states = draft_output.selected_hidden.view(
        {batch_size,
         num_speculative_tokens,
         draft_output.selected_hidden.size(/*dim=*/-1)});

    auto candidates = draft_impl_->get_causal_lm()->dflash2_candidates(
        hidden_states, unary_logits, anchors);
    const auto shape = candidates.candidate_ids.sizes();
    const int64_t draft_width = shape[1];
    const int64_t top_k = shape[2];
    auto edge_scores = candidates.edge_logits.to(/*dtype=*/torch::kFloat32);
    if (temperatures.defined()) {
      apply_temperatures(edge_scores, temperatures);
    }
    if (probabilistic) {
      edge_scores = torch::log_softmax(edge_scores, /*dim=*/-1);
      if (!input.sampling_params.seeds().defined()) {
        draft_logprobs = torch::empty(shape, edge_scores.options());
      }
    }

    auto path_indices = torch::empty(shape.slice(/*N=*/0, /*M=*/2),
                                     candidates.candidate_ids.options());
    torch::Tensor previous_indices;
    for (int64_t step = 0; step < draft_width; ++step) {
      const auto step_scores = edge_scores.select(/*dim=*/1, step);
      const auto candidate_scores =
          step == 0
              ? step_scores.select(/*dim=*/1, /*index=*/0)
              : index_select_2d(
                    step_scores,
                    /*dim=*/1,
                    previous_indices.unsqueeze(/*dim=*/1).expand({-1, top_k}));
      if (probabilistic) {
        auto noise = selector_noise.select(/*dim=*/1, step);
        previous_indices =
            torch::sub_out(noise, candidate_scores, noise).argmax(/*dim=*/-1);
      } else {
        previous_indices = candidate_scores.argmax(/*dim=*/-1);
      }
      path_indices.select(/*dim=*/1, step).copy_(previous_indices);
      if (draft_logprobs.defined()) {
        draft_logprobs.select(/*dim=*/1, step).copy_(candidate_scores);
      }
    }

    draft_token_ids =
        index_select_2d(candidates.candidate_ids, /*dim=*/-1, path_indices);
    if (draft_logprobs.defined()) {
      draft_token_logprobs =
          index_select_2d(draft_logprobs, /*dim=*/-1, path_indices);
      candidate_ids = std::move(candidates.candidate_ids);
    }
    COUNTER_ADD(speculative_execution_latency_seconds_draft,
                draft_timer.elapsed_seconds());
  }
  ForwardInput target_forward_input;
  auto target = run_target_forward(
      draft_token_ids,
      validate_input,
      target_forward_input,
      /*prepare_on_compute_stream=*/
      ModelConfig::is_python_model_impl(impl_->options().model_impl()));
  Timer validation_timer;
  SampleOutput sample;
  if (draft_logprobs.defined()) {
    const auto [grouped_logits, raw_logprobs] = prepare_target_logits(
        input.sampling_params, draft_token_ids, target.logits);
    auto [first_reject, final_logits, rejected_draft_index, valid_reject] =
        prepare_resample_inputs(
            draft_token_ids, grouped_logits, {}, draft_token_logprobs);
    const auto indices = rejected_draft_index.expand(
        {candidate_ids.size(/*dim=*/0), candidate_ids.size(/*dim=*/-1)});
    const auto vocab_indices =
        index_select_2d(candidate_ids, /*dim=*/1, indices)
            .to(/*dtype=*/torch::kLong);
    auto proposal = index_select_2d(draft_logprobs, /*dim=*/1, indices);
    proposal.masked_fill_(valid_reject.logical_not(),
                          -std::numeric_limits<float>::infinity());
    auto target_candidates = final_logits.gather(/*dim=*/1, vocab_indices);
    compute_residual_log_weights(target_candidates, std::move(proposal));
    final_logits.scatter_(/*dim=*/1, vocab_indices, target_candidates);
    sample = finalize_rejection_sample(input.sampling_params,
                                       draft_token_ids,
                                       grouped_logits,
                                       raw_logprobs,
                                       first_reject,
                                       final_logits);
  } else {
    sample = xllm::rejection_sample(
        input.sampling_params, draft_token_ids, {}, target.logits);
  }
  COUNTER_ADD(speculative_execution_latency_seconds_validation,
              validation_timer.elapsed_seconds());
  return finalize_verify_with_prelaunch(input,
                                        std::move(validate_input),
                                        std::move(draft_forward_input),
                                        std::move(target_forward_input),
                                        std::move(target),
                                        std::move(sample));
}

}  // namespace xllm
