/* Copyright 2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/speculative/rejection_sampler.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <limits>
#include <tuple>
#include <utility>

#include "core/framework/sampling/logits_processor.h"
#include "core/framework/sampling/sampler.h"
#if defined(USE_NPU)
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#endif

#include "core/util/tensor_helper.h"

namespace xllm {

namespace {

torch::Tensor first_rejected_indices(const torch::Tensor& accepted) {
  return torch::constant_pad_nd(accepted.to(/*dtype=*/torch::kInt32),
                                /*pad=*/{0, 1})
      .argmin(/*dim=*/1, /*keepdim=*/true);
}

torch::Tensor build_accepted_tokens(const torch::Tensor& draft_token_ids,
                                    const torch::Tensor& first_reject,
                                    const torch::Tensor& final_token) {
  const auto columns = torch::arange(draft_token_ids.size(/*dim=*/1) + 1,
                                     first_reject.options());
  auto committed = torch::cat({draft_token_ids, final_token}, /*dim=*/1);
  committed.masked_fill_(columns > first_reject, /*value=*/-1);
  return committed.scatter_(/*dim=*/1, first_reject, final_token);
}

}  // namespace

// Compute log(max(p - q, 0)) in place.
void compute_residual_log_weights(torch::Tensor& target,
                                  torch::Tensor proposal) {
  proposal.sub_(target)
      .nan_to_num_(/*nan=*/0.0)
      .clamp_max_(/*max=*/0)
      .exp_()
      .neg_()
      .log1p_();
  target.add_(proposal);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
prepare_resample_inputs(const torch::Tensor& draft_token_ids,
                        const torch::Tensor& target_logits,
                        const torch::Tensor& draft_logits,
                        const torch::Tensor& draft_token_logprobs) {
  const int64_t draft_width = draft_token_ids.size(/*dim=*/1);
  const int64_t vocab_size = target_logits.size(/*dim=*/-1);
  const auto target_prefix =
      target_logits.narrow(/*dim=*/1, /*start=*/0, /*length=*/draft_width);
  const auto target_lse =
      torch::logsumexp(target_prefix.to(/*dtype=*/torch::kFloat32), /*dim=*/-1);
  const auto draft_vocab_indices =
      draft_token_ids.clamp_min(/*min=*/0).to(/*dtype=*/torch::kLong);
  auto log_ratio =
      index_select_2d(target_prefix, /*dim=*/-1, draft_vocab_indices)
          .to(/*dtype=*/torch::kFloat32)
          .sub_(target_lse);
  torch::Tensor draft_lse;
  if (draft_logits.defined()) {
    const auto draft_logits_fp32 = draft_logits.to(/*dtype=*/torch::kFloat32);
    draft_lse = torch::logsumexp(draft_logits_fp32, /*dim=*/-1);
    log_ratio.sub_(
        index_select_2d(draft_logits_fp32, /*dim=*/-1, draft_vocab_indices)
            .sub_(draft_lse));
  } else if (draft_token_logprobs.defined()) {
    log_ratio.sub_(draft_token_logprobs);
  }

  const auto log_coin =
      torch::rand(draft_token_ids.sizes(), target_lse.options()).log_();
  const auto valid_drafts = draft_token_ids.ge(/*other=*/0);
  auto first_reject =
      first_rejected_indices(log_coin.lt(log_ratio).logical_and(valid_drafts));
  auto rejected_draft_index = first_reject.clamp_max(draft_width - 1);
  auto valid_reject =
      first_reject.lt(draft_width)
          .logical_and(valid_drafts.gather(/*dim=*/1, rejected_draft_index));
  const auto target_gather_indices =
      first_reject.expand({target_logits.size(/*dim=*/0), vocab_size});
  auto final_logits =
      index_select_2d(target_logits, /*dim=*/1, target_gather_indices)
          .to(/*dtype=*/torch::kFloat32);

  if (draft_lse.defined() || draft_token_logprobs.defined()) {
    final_logits.sub_(
        torch::where(valid_reject,
                     target_lse.gather(/*dim=*/1, rejected_draft_index),
                     /*other=*/0));
    if (draft_lse.defined()) {
      auto proposal =
          index_select_2d(
              draft_logits,
              /*dim=*/1,
              rejected_draft_index.expand({draft_token_ids.size(/*dim=*/0),
                                           draft_logits.size(/*dim=*/-1)}))
              .to(/*dtype=*/torch::kFloat32);
      proposal.sub_(draft_lse.gather(/*dim=*/1, rejected_draft_index))
          .masked_fill_(valid_reject.logical_not(),
                        -std::numeric_limits<float>::infinity());
      compute_residual_log_weights(final_logits, std::move(proposal));
    }
  } else {
    const auto token =
        draft_vocab_indices.gather(/*dim=*/1, rejected_draft_index);
    auto score = final_logits.gather(/*dim=*/1, token);
    score.masked_fill_(valid_reject, -std::numeric_limits<float>::infinity());
    final_logits.scatter_(/*dim=*/1, token, score);
  }
  return {std::move(first_reject),
          std::move(final_logits),
          std::move(rejected_draft_index),
          std::move(valid_reject)};
}

namespace {

torch::Tensor greedy_rejection_sample(const torch::Tensor& draft_token_ids,
                                      const torch::Tensor& target_token_ids) {
  const int64_t draft_width = draft_token_ids.size(/*dim=*/1);
  if (draft_width == 0) {
    return target_token_ids;
  }

  const torch::Tensor target_prefix =
      target_token_ids.narrow(/*dim=*/1, /*start=*/0, /*length=*/draft_width);
#if defined(USE_NPU)
  if (target_prefix.device().type() == torch::kPrivateUse1) {
    const auto bonus =
        target_token_ids.narrow(/*dim=*/1, /*start=*/draft_width, /*length=*/1);
    return kernel::npu::tilelang::greedy_prefix_verify(
        draft_token_ids, target_prefix, bonus);
  }
#endif
  const torch::Tensor accepted = target_prefix == draft_token_ids;
  const auto first_reject = first_rejected_indices(accepted);
  const auto final_token = target_token_ids.gather(/*dim=*/1, first_reject);
  return build_accepted_tokens(draft_token_ids, first_reject, final_token);
}

SampleOutput build_sample_output(const SamplingParameters& params,
                                 torch::Tensor next_tokens,
                                 const torch::Tensor& raw_logprobs) {
  SampleOutput output;
  output.next_tokens = std::move(next_tokens);
  if (raw_logprobs.defined()) {
    output.logprobs = index_select_2d(
        raw_logprobs,
        /*dim=*/-1,
        output.next_tokens.clamp_min(/*min=*/0).to(/*dtype=*/torch::kLong));
    output.logprobs.masked_fill_(output.next_tokens.lt(/*other=*/0),
                                 /*value=*/0);
    if (const auto top_k = params.max_top_logprobs(); top_k > 0) {
      auto [values, indices] = raw_logprobs.topk(top_k, /*dim=*/-1);
      output.top_logprobs = std::move(values);
      output.top_tokens = std::move(indices);
    }
  }
  return output;
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> prepare_target_logits(
    const SamplingParameters& params,
    const torch::Tensor& draft_token_ids,
    torch::Tensor& target_logits) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(target_logits.dim(), 2);
  const int64_t batch_size = draft_token_ids.size(/*dim=*/0);
  const int64_t num_val_tokens = draft_token_ids.size(/*dim=*/1) + 1;
  auto grouped_logits = target_logits.view(
      {batch_size, num_val_tokens, target_logits.size(/*dim=*/-1)});
  torch::Tensor raw_logprobs =
      params.logprobs()
          ? torch::log_softmax(
                grouped_logits, /*dim=*/-1, /*dtype=*/torch::kFloat32)
          : torch::Tensor();
  if (const auto& bias = params.logits_bias(); bias.defined()) {
    grouped_logits.add_(bias.unsqueeze(/*dim=*/-2));
  }
  const bool has_token_penalties = params.repetition_penalties().defined() ||
                                   params.frequency_penalties().defined();
  const bool has_bad_words = params.bad_words().defined();
  const bool has_min_tokens = params.min_token_ids().defined();
  if (has_token_penalties || has_bad_words) {
    SamplingParameters step_params = params;
    step_params.logits_bias() = torch::Tensor();
    auto first_logits = grouped_logits.select(/*dim=*/1, /*index=*/0);
    apply_sampling_penalties(first_logits, step_params);
    const bool update_bad_word_suffix =
        has_bad_words && params.bad_words().size(/*dim=*/-1) > 1;
    for (int64_t column = 1; column < num_val_tokens; ++column) {
      if (has_min_tokens) {
        step_params.min_tokens_remaining() =
            params.min_tokens_remaining() - column;
      }
      if (has_token_penalties || update_bad_word_suffix) {
        const auto prefix =
            draft_token_ids.narrow(/*dim=*/1, /*start=*/0, column);
        if (has_token_penalties) {
          step_params.prefix_tokens() =
              params.prefix_tokens().defined()
                  ? torch::cat({params.prefix_tokens(), prefix}, /*dim=*/1)
                  : prefix;
        }
        if (update_bad_word_suffix) {
          step_params.bad_word_suffix() =
              append_token_suffix(params.bad_word_suffix(), prefix);
        }
      }
      torch::Tensor row_logits = grouped_logits.select(1, column);
      apply_sampling_penalties(row_logits, step_params);
    }
  } else if (has_min_tokens) {
    // Verify columns share their stop ids but have different remaining lengths.
    const torch::Tensor& ids = params.min_token_ids();
    const torch::Tensor& remaining = params.min_tokens_remaining();
    const torch::Tensor columns =
        torch::arange(num_val_tokens, remaining.options());
    SamplingParameters row_params;
    row_params.min_tokens_remaining() =
        (remaining.reshape({batch_size, 1}) - columns).reshape({-1});
    row_params.min_token_ids() =
        ids.unsqueeze(1)
            .expand({batch_size, num_val_tokens, ids.size(1)})
            .reshape({target_logits.size(0), ids.size(1)});
    apply_sampling_penalties(target_logits, row_params);
  }
  const auto expand_per_request =
      [num_val_tokens](const torch::Tensor& tensor) {
        if (!tensor.defined()) {
          return tensor;
        }
        return num_val_tokens == 1
                   ? tensor.contiguous()
                   : tensor.repeat_interleave(num_val_tokens, /*dim=*/0);
      };
  // MTP installs the bitmask at full validate width; other workers pass a
  // per-sequence [batch, words] mask, repeated here per verify row.
  if (const auto& bitmask = params.filter_bitmask(); bitmask.defined()) {
    apply_token_bitmask_inplace(target_logits,
                                bitmask.size(/*dim=*/0) == batch_size
                                    ? expand_per_request(bitmask)
                                    : bitmask);
  }
  if (!params.is_all_greedy()) {
    if (params.temperatures().defined()) {
      apply_temperatures(grouped_logits, params.temperatures());
    }
    apply_min_p(grouped_logits, params.min_p());
    if (params.top_k().defined() || params.top_p().defined()) {
      apply_top_k_top_p(target_logits,
                        expand_per_request(params.top_k()),
                        expand_per_request(params.top_p()));
    }
  }
  return {std::move(grouped_logits), std::move(raw_logprobs)};
}

SampleOutput finalize_rejection_sample(const SamplingParameters& params,
                                       const torch::Tensor& draft_token_ids,
                                       const torch::Tensor& grouped_logits,
                                       const torch::Tensor& raw_logprobs,
                                       const torch::Tensor& first_reject,
                                       const torch::Tensor& final_logits) {
  const auto final_token = gumbel_sample(final_logits).unsqueeze(/*dim=*/1);
  auto next_tokens =
      build_accepted_tokens(draft_token_ids, first_reject, final_token);
  if (params.sampling_mode() == SamplingMode::MIXED) {
    const auto greedy = greedy_rejection_sample(
        draft_token_ids, grouped_logits.argmax(/*dim=*/-1));
    const auto do_sample =
        params.do_sample().to(grouped_logits.device()).unsqueeze(/*dim=*/1);
    next_tokens = torch::where(do_sample, next_tokens, greedy);
  }
  return build_sample_output(params, std::move(next_tokens), raw_logprobs);
}

SampleOutput rejection_sample_greedy_tokens(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& target_token_ids) {
  SampleOutput output;
  output.next_tokens = greedy_rejection_sample(
      draft_token_ids,
      target_token_ids.view(
          {draft_token_ids.size(0), draft_token_ids.size(1) + 1}));
  return output;
}

SampleOutput rejection_sample(const SamplingParameters& params,
                              const torch::Tensor& draft_token_ids,
                              const torch::Tensor& draft_logits,
                              torch::Tensor target_logits) {
  const auto [grouped_logits, raw_logprobs] =
      prepare_target_logits(params, draft_token_ids, target_logits);
  if (params.sampling_mode() == SamplingMode::GREEDY) {
    return build_sample_output(
        params,
        greedy_rejection_sample(draft_token_ids,
                                grouped_logits.argmax(/*dim=*/-1)),
        raw_logprobs);
  }
  const int64_t draft_width = draft_token_ids.size(/*dim=*/1);
  if (draft_width == 0 || params.seeds().defined()) {
    // Sampling at logical token offsets keeps seeded output independent of
    // batch position and the number of accepted drafts.
    auto sampled = gumbel_sample(params, grouped_logits);
    if (draft_width > 0) {
      sampled = greedy_rejection_sample(draft_token_ids, sampled)
                    .to(sampled.scalar_type());
    }
    return build_sample_output(params, std::move(sampled), raw_logprobs);
  }
  auto rejection = prepare_resample_inputs(
      draft_token_ids, grouped_logits, draft_logits, {});
  return finalize_rejection_sample(params,
                                   draft_token_ids,
                                   grouped_logits,
                                   raw_logprobs,
                                   std::get<0>(rejection),
                                   std::get<1>(rejection));
}

}  // namespace xllm
