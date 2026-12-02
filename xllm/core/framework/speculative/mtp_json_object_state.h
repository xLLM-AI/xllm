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

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/framework/constrained/json_object_grammar.h"
#include "core/util/tensor_helper.h"

namespace xllm::detail {

// Draft IDs are [seq, step], with one state per [seq, verify_position].
inline std::vector<JsonObjectGrammarState> replay_draft_states(
    const std::vector<JsonObjectGrammarState>& initial_states,
    const torch::Tensor& draft_token_ids) {
  const auto cpu_tokens =
      to_cpu_contiguous(draft_token_ids, /*dtype=*/torch::kInt32);
  const auto tokens = cpu_tokens.accessor<int32_t, 2>();
  const size_t num_sequences = initial_states.size();
  const size_t num_speculative_tokens = tokens.size(/*dim=*/1);
  CHECK_EQ(tokens.size(/*dim=*/0), static_cast<int64_t>(num_sequences))
      << "JSON draft token ids must match grammar state rows";

  std::vector<JsonObjectGrammarState> validation_states;
  validation_states.reserve(num_sequences * (num_speculative_tokens + 1));
  for (size_t seq_idx = 0; seq_idx < num_sequences; ++seq_idx) {
    JsonObjectGrammarState state = initial_states[seq_idx].clone_state();
    validation_states.push_back(state);
    bool replaying = state.initialized();
    for (size_t draft_idx = 0; draft_idx < num_speculative_tokens;
         ++draft_idx) {
      if (replaying) {
        replaying = state.accept_token(tokens[seq_idx][draft_idx]);
      }
      validation_states.push_back(state);
    }
  }
  return validation_states;
}

inline std::vector<JsonTokenMismatch> find_json_token_mismatches(
    const std::vector<JsonObjectGrammarState>& initial_states,
    const torch::Tensor& accepted_tokens) {
  const auto cpu_tokens =
      to_cpu_contiguous(accepted_tokens, /*dtype=*/torch::kInt64);
  const auto tokens = cpu_tokens.accessor<int64_t, 2>();
  const auto num_rows = static_cast<size_t>(tokens.size(/*dim=*/0));
  const auto row_width = static_cast<size_t>(tokens.size(/*dim=*/1));
  CHECK_EQ(initial_states.size(), num_rows)
      << "JSON accepted output rows must match grammar state rows";

  std::vector<JsonTokenMismatch> mismatches;
  mismatches.reserve(num_rows);
  for (size_t sequence_index = 0; sequence_index < num_rows; ++sequence_index) {
    const JsonObjectGrammarState& state = initial_states[sequence_index];
    if (!state.initialized()) {
      continue;
    }
    if (std::optional<JsonTokenMismatch> mismatch =
            state.clone_state().advance_tokens(state.num_accepted_tokens(),
                                               row_width,
                                               tokens[sequence_index].data())) {
      mismatch->sequence_index = sequence_index;
      mismatches.push_back(*mismatch);
    }
  }
  return mismatches;
}

}  // namespace xllm::detail
