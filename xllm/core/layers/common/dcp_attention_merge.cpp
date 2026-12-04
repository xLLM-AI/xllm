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

#include "layers/common/dcp_attention_merge.h"

#include <glog/logging.h>

#include <limits>

namespace xllm::layer {

torch::Tensor merge_dcp_attention_shards(const torch::Tensor& partial_outputs,
                                         const torch::Tensor& partial_lse) {
  CHECK_EQ(partial_outputs.dim(), 4)
      << "partial outputs must have shape [dcp, tokens, heads, value]";
  CHECK_EQ(partial_lse.dim(), 4)
      << "partial LSE must have shape [dcp, tokens, heads, 1]";
  CHECK_EQ(partial_lse.size(/*dim=*/-1), 1);
  for (int64_t dim = 0; dim < 3; ++dim) {
    CHECK_EQ(partial_outputs.size(dim), partial_lse.size(dim));
  }

  const auto lse =
      partial_lse.squeeze(/*dim=*/-1).to(/*dtype=*/torch::kFloat32);
  const auto finite_lse = torch::isfinite(lse);
  const auto sanitized_lse = torch::where(
      finite_lse,
      lse,
      torch::full_like(lse, -std::numeric_limits<float>::infinity()));
  const auto max_lse =
      std::get<0>(sanitized_lse.max(/*dim=*/0, /*keepdim=*/true));
  const auto safe_max_lse = torch::where(
      torch::isfinite(max_lse), max_lse, torch::zeros_like(max_lse));
  const auto weights = torch::exp(sanitized_lse - safe_max_lse);
  const auto denominator = weights.sum(/*dim=*/0).clamp_min(/*min=*/1);

  const auto safe_outputs = torch::where(finite_lse.unsqueeze(/*dim=*/-1),
                                         partial_outputs,
                                         torch::zeros_like(partial_outputs));
  const auto weighted_output = (safe_outputs.to(/*dtype=*/torch::kFloat32) *
                                weights.unsqueeze(/*dim=*/-1))
                                   .sum(/*dim=*/0);
  return (weighted_output / denominator.unsqueeze(/*dim=*/-1))
      .to(partial_outputs.scalar_type());
}

}  // namespace xllm::layer
