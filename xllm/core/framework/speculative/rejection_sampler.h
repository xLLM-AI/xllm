/* Copyright 2025-2026 The xLLM Authors.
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

#pragma once
#include <torch/types.h>

#include <tuple>
#include <utility>

#include "core/framework/sampling/sampling_params.h"

namespace xllm {

SampleOutput rejection_sample(const SamplingParameters& params,
                              const torch::Tensor& draft_token_ids,
                              const torch::Tensor& draft_logits,
                              torch::Tensor target_logits);

// Target IDs include the bonus token in the last column.
torch::Tensor greedy_rejection_sample(const torch::Tensor& draft_token_ids,
                                      const torch::Tensor& target_token_ids);

std::pair<torch::Tensor, torch::Tensor> prepare_target_logits(
    const SamplingParameters& params,
    const torch::Tensor& draft_token_ids,
    torch::Tensor& target_logits);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
prepare_resample_inputs(const torch::Tensor& draft_token_ids,
                        const torch::Tensor& target_logits,
                        const torch::Tensor& draft_logits,
                        const torch::Tensor& draft_token_logprobs);

SampleOutput finalize_rejection_sample(const SamplingParameters& params,
                                       const torch::Tensor& draft_token_ids,
                                       const torch::Tensor& grouped_logits,
                                       const torch::Tensor& raw_logprobs,
                                       const torch::Tensor& first_reject,
                                       const torch::Tensor& final_logits);

void compute_residual_log_weights(torch::Tensor& target_logprobs,
                                  torch::Tensor draft_logprobs);

}  // namespace xllm
