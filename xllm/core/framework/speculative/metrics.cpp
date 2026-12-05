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

#include "core/framework/speculative/metrics.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/metrics.h"
#include "core/util/tensor_helper.h"

namespace xllm {
namespace {

void record_accepted_tokens_per_position(
    const std::vector<int64_t>& accepted_counts) {
  thread_local std::vector<bvar::Adder<double>*> counters;
  for (size_t pos = counters.size(); pos < accepted_counts.size(); ++pos) {
    counters.push_back(CHECK_NOTNULL(
        MULTI_COUNTER_speculative_num_accepted_tokens_per_pos.get_stats(
            {std::to_string(pos)})));
  }
  int64_t accepted = 0;
  for (size_t pos = accepted_counts.size(); pos > 0; --pos) {
    accepted += accepted_counts[pos - 1];
    *counters[pos - 1] << accepted;
  }
}

template <typename TokenId>
std::vector<SpeculativeTokenStats> record_spec_metrics(
    const torch::Tensor& next_tokens,
    const std::vector<char>& constrained_mask) {
  const int64_t num_requests = next_tokens.size(/*dim=*/0);
  const int64_t num_verify_tokens = next_tokens.size(/*dim=*/1);
  const int64_t num_draft_tokens = num_verify_tokens - 1;
  const torch::Tensor host_tokens =
      to_cpu_contiguous(next_tokens, get_scalar_type<TokenId>());
  const TokenId* tokens = host_tokens.const_data_ptr<TokenId>();

  std::vector<SpeculativeTokenStats> stats;
  stats.reserve(num_requests);
  std::vector<int64_t> accepted_counts;
  int64_t num_constrained_requests = 0;
  int64_t num_constrained_accepted_draft_tokens = 0;
  for (int64_t req_idx = 0; req_idx < num_requests; ++req_idx) {
    const TokenId* row = tokens + req_idx * num_verify_tokens;
    const TokenId* padding = std::find_if(
        row, row + num_verify_tokens, [](TokenId token) { return token < 0; });
    const int64_t num_accepted_draft_tokens = padding - row - 1;
    stats.push_back({.num_accepted_draft_tokens_ = num_accepted_draft_tokens,
                     .proposed_tokens = num_draft_tokens,
                     .verified_rounds = 1});
    if (num_accepted_draft_tokens > 0) {
      const auto accepted_drafts =
          static_cast<size_t>(num_accepted_draft_tokens);
      if (accepted_counts.size() < accepted_drafts) {
        accepted_counts.resize(accepted_drafts);
      }
      ++accepted_counts[accepted_drafts - 1];
    }
    if (!constrained_mask.empty() && constrained_mask[req_idx] != 0) {
      ++num_constrained_requests;
      num_constrained_accepted_draft_tokens += num_accepted_draft_tokens;
    }
  }
  COUNTER_ADD(speculative_num_drafts_total, num_requests);
  COUNTER_ADD(speculative_num_draft_tokens_total,
              num_requests * num_draft_tokens);
  COUNTER_ADD(speculative_num_draft_tokens_constrained_total,
              num_constrained_requests * num_draft_tokens);
  COUNTER_ADD(speculative_num_accepted_tokens_constrained_total,
              num_constrained_accepted_draft_tokens);
  record_accepted_tokens_per_position(accepted_counts);
  return stats;
}

}  // namespace

std::vector<SpeculativeTokenStats> record_spec_metrics(
    const torch::Tensor& next_tokens,
    const std::vector<char>& constrained_mask) {
  return next_tokens.scalar_type() == torch::kInt64
             ? record_spec_metrics<int64_t>(next_tokens, constrained_mask)
             : record_spec_metrics<int32_t>(next_tokens, constrained_mask);
}

}  // namespace xllm
