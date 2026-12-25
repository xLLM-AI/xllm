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

#include "core/framework/sampling/sampling_params.h"

namespace xllm {

inline constexpr int64_t kNoTokenId = 2152;
inline constexpr int64_t kYesTokenId = 9693;

SampleOutput sample(torch::Tensor& logits, const SamplingParameters& params);

torch::Tensor gumbel_sample(const SamplingParameters& params,
                            const torch::Tensor& logits);
torch::Tensor gumbel_sample(const torch::Tensor& logits);

// The 0.0 greedy-row sentinel is already placed on mixed batches.
torch::Tensor gumbel_noise(const SamplingParameters& params,
                           torch::IntArrayRef sizes,
                           const torch::Device& device);

}  // namespace xllm
