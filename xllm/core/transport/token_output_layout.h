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

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

#include "core/runtime/forward_params.h"

namespace xllm {

inline std::optional<int64_t> host_sequence_output_count(
    const ForwardOutput& output,
    std::span<const SpeculativeTokenStats> stats) {
  const auto& sample = output.sample_output;
  const auto& tokens = sample.next_tokens;
  const auto& embeddings = sample.embeddings;
  const auto valid_host_tensor = [](const torch::Tensor& tensor,
                                    torch::ScalarType dtype) {
    return !tensor.defined() ||
           (tensor.device().is_cpu() && tensor.is_contiguous() &&
            tensor.scalar_type() == dtype);
  };
  if ((tokens.defined() &&
       (!tokens.device().is_cpu() || !tokens.is_contiguous() ||
        (tokens.scalar_type() != torch::kInt32 &&
         tokens.scalar_type() != torch::kInt64) ||
        (tokens.dim() != 1 && tokens.dim() != 2))) ||
      !valid_host_tensor(sample.logprobs, /*dtype=*/torch::kFloat32) ||
      !valid_host_tensor(sample.top_tokens, /*dtype=*/torch::kInt64) ||
      !valid_host_tensor(sample.top_logprobs, /*dtype=*/torch::kFloat32) ||
      !valid_host_tensor(embeddings, /*dtype=*/torch::kFloat32) ||
      !valid_host_tensor(output.expert_load_data, /*dtype=*/torch::kInt64)) {
    return std::nullopt;
  }
  if ((sample.logprobs.defined() &&
       (!tokens.defined() || sample.logprobs.sizes() != tokens.sizes())) ||
      sample.top_tokens.defined() != sample.top_logprobs.defined() ||
      (sample.top_tokens.defined() &&
       (!sample.logprobs.defined() ||
        sample.top_tokens.dim() != tokens.dim() + 1 ||
        sample.top_tokens.sizes() != sample.top_logprobs.sizes() ||
        sample.top_tokens.sizes().slice(/*N=*/0, tokens.dim()) !=
            tokens.sizes()))) {
    return std::nullopt;
  }
  const bool speculative = tokens.defined() && tokens.dim() == 2;
  const int64_t num_token_sequences =
      tokens.defined() ? tokens.size(/*dim=*/0) : 0;
  if (embeddings.defined() &&
      (embeddings.dim() != (speculative ? 3 : 2) || embeddings.numel() == 0 ||
       (speculative && embeddings.size(/*dim=*/1) != tokens.size(/*dim=*/1)))) {
    return std::nullopt;
  }
  const int64_t num_embedding_sequences =
      embeddings.defined() ? embeddings.size(/*dim=*/0) : 0;
  const int64_t num_sequences =
      std::max({num_token_sequences,
                num_embedding_sequences,
                static_cast<int64_t>(sample.mm_embeddings.size())});
  if ((!stats.empty() && stats.size() != static_cast<size_t>(num_sequences)) ||
      (embeddings.defined() && num_embedding_sequences != num_sequences) ||
      ((speculative || num_token_sequences > 0 ||
        (tokens.defined() && embeddings.defined())) &&
       num_token_sequences != num_sequences) ||
      (sample.eagle_draft_input_.defined() &&
       !sample.eagle_draft_input_.has_sequences(num_sequences))) {
    return std::nullopt;
  }
  return num_sequences;
}

}  // namespace xllm
