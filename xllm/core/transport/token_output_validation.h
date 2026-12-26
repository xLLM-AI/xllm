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

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "core/runtime/forward_params.h"

namespace xllm {
inline std::optional<int64_t> validated_token_sequence_count(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& stats) {
  const auto& sample_output = output.sample_output;
  const auto& expert_load_data = output.expert_load_data;
  const auto valid_host_tensor = [](const torch::Tensor& tensor,
                                    torch::ScalarType dtype) {
    return tensor.device().is_cpu() && tensor.is_contiguous() &&
           tensor.scalar_type() == dtype;
  };
  if (expert_load_data.defined() &&
      !valid_host_tensor(expert_load_data, /*dtype=*/torch::kInt64)) {
    return std::nullopt;
  }
  const auto& next_tokens = sample_output.next_tokens;
  const auto& logprobs = sample_output.logprobs;
  const auto& top_tokens = sample_output.top_tokens;
  const auto& top_logprobs = sample_output.top_logprobs;
  const auto& embeddings = sample_output.embeddings;
  const auto& mm_embeddings = sample_output.mm_embeddings;
  const bool has_tokens = next_tokens.defined();
  const auto token_shape =
      has_tokens ? next_tokens.sizes() : c10::IntArrayRef{};
  const int64_t token_rank = token_shape.size();
  if (has_tokens &&
      ((token_rank != 1 && token_rank != 2) || !next_tokens.device().is_cpu() ||
       !next_tokens.is_contiguous() ||
       (next_tokens.scalar_type() != torch::kInt32 &&
        next_tokens.scalar_type() != torch::kInt64))) {
    return std::nullopt;
  }
  const bool has_logprobs = logprobs.defined();
  if (has_logprobs &&
      (!has_tokens || logprobs.sizes() != token_shape ||
       !valid_host_tensor(logprobs, /*dtype=*/torch::kFloat32))) {
    return std::nullopt;
  }
  const bool has_top_k = top_tokens.defined();
  if (has_top_k != top_logprobs.defined() ||
      (has_top_k &&
       (!has_logprobs ||
        !valid_host_tensor(top_tokens, /*dtype=*/torch::kInt64) ||
        !valid_host_tensor(top_logprobs, /*dtype=*/torch::kFloat32) ||
        top_tokens.dim() != token_rank + 1 ||
        top_tokens.sizes() != top_logprobs.sizes() ||
        top_tokens.sizes().slice(/*N=*/0, token_rank) != token_shape))) {
    return std::nullopt;
  }

  int64_t num_sequences = has_tokens ? token_shape[0] : 0;
  if (embeddings.defined()) {
    if (!valid_host_tensor(embeddings, /*dtype=*/torch::kFloat32) ||
        embeddings.dim() != (token_rank == 2 ? 3 : 2) ||
        embeddings.numel() == 0 ||
        embeddings.sizes().slice(/*N=*/0, token_rank) != token_shape) {
      return std::nullopt;
    }
    num_sequences = embeddings.size(/*dim=*/0);
  } else if (token_rank != 2 && num_sequences == 0) {
    num_sequences = static_cast<int64_t>(mm_embeddings.size());
  }
  if (mm_embeddings.size() > static_cast<size_t>(num_sequences) ||
      (!stats.empty() && stats.size() != static_cast<size_t>(num_sequences))) {
    return std::nullopt;
  }
  return num_sequences;
}

}  // namespace xllm
