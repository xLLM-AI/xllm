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

#include "core/framework/speculative/mtp_json_object_state.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <vector>

#include "core/framework/constrained/json_object_grammar.h"

namespace xllm {
namespace {

JsonObjectGrammar make_mtp_grammar() {
  return JsonObjectGrammar({"{", "\"a\"", ":", "1", "}", "stop"},
                           /*stop_token_ids=*/{5});
}

TEST(MtpJsonObjectStateTest, BuildsSequenceMajorRowsForMixedAcceptedDrafts) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state(), JsonObjectGrammarState()};
  const auto draft_token_ids = torch::tensor(/*values=*/{{0, 1, 2}, {4, 4, 4}},
                                             /*options=*/torch::kInt32);

  const auto validation_states =
      detail::replay_draft_states(initial_states, draft_token_ids);

  ASSERT_EQ(validation_states.size(), 8u);
  EXPECT_EQ(validation_states[0].fingerprint(),
            initial_states[0].fingerprint());
  for (size_t row = 4; row < validation_states.size(); ++row) {
    EXPECT_FALSE(validation_states[row].initialized());
  }
  EXPECT_EQ(initial_states[0].snapshot().token_ids, std::vector<int32_t>{});
}

TEST(MtpJsonObjectStateTest, PreservesAcceptedPrefixAfterMiddleInvalidDraft) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state()};
  const auto draft_token_ids =
      torch::tensor(/*values=*/{{0, 2, -1}}, /*options=*/torch::kInt32);

  const auto validation_states =
      detail::replay_draft_states(initial_states, draft_token_ids);

  ASSERT_EQ(validation_states.size(), 4u);
  EXPECT_EQ(validation_states[0].fingerprint(),
            initial_states[0].fingerprint());
  EXPECT_TRUE(validation_states[1].is_valid());
  EXPECT_NE(validation_states[1].fingerprint(),
            initial_states[0].fingerprint());
  EXPECT_EQ(validation_states[2].fingerprint(),
            validation_states[1].fingerprint());
  EXPECT_EQ(validation_states[3].fingerprint(),
            validation_states[1].fingerprint());
}

TEST(MtpJsonObjectStateTest, FiveDraftRowsReplayFromCommittedState) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state()};
  const std::vector<int32_t> draft_tokens = {0, 1, 2, 3, 4};
  const auto draft_token_ids =
      torch::tensor(draft_tokens, /*options=*/torch::kInt32)
          .unsqueeze(/*dim=*/0);

  const std::vector<JsonObjectGrammarState> validation_states =
      detail::replay_draft_states(initial_states, draft_token_ids);

  ASSERT_EQ(validation_states.size(), 6u);
  JsonObjectGrammarState committed_state = initial_states[0];
  for (size_t token_idx = 0; token_idx < draft_tokens.size(); ++token_idx) {
    EXPECT_EQ(validation_states[token_idx].fingerprint(),
              committed_state.fingerprint());
    ASSERT_TRUE(validation_states[token_idx].clone_state().accept_token(
        draft_tokens[token_idx]));
    ASSERT_TRUE(committed_state.accept_token(draft_tokens[token_idx]));
  }
  EXPECT_EQ(validation_states.back().fingerprint(),
            committed_state.fingerprint());
  EXPECT_TRUE(validation_states.back().clone_state().accept_token(/*stop=*/5));
  EXPECT_TRUE(committed_state.accept_token(/*stop=*/5));
}

TEST(MtpJsonObjectStateTest,
     ReasoningDisabledValidationRowsRejectReasoningEndMarker) {
  JsonObjectGrammar grammar(
      {"{", "\"a\"", ":", "1", "}", "stop", " thinking", " response"},
      /*stop_token_ids=*/{5},
      /*reasoning_end_token_ids=*/{7});
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state(/*reasoning_phase=*/false)};
  const auto draft_token_ids =
      torch::tensor(/*values=*/{{0, 1, 2, 3, 4}}, /*options=*/torch::kInt32);

  const std::vector<JsonObjectGrammarState> validation_states =
      detail::replay_draft_states(initial_states, draft_token_ids);

  ASSERT_EQ(validation_states.size(), 6u);
  for (const JsonObjectGrammarState& state : validation_states) {
    EXPECT_FALSE(state.in_reasoning());
    EXPECT_FALSE(state.clone_state().accept_token(/*reasoning_end=*/7));
  }
}

TEST(MtpJsonObjectStateTest, ReplaysFiveStepMixedAcceptedOutputRows) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state(), JsonObjectGrammarState()};
  const auto accepted_tokens =
      torch::tensor(/*values=*/{{0, 1, 2, 3, 4, 5}, {5, 4, 3, 2, 1, 0}},
                    /*options=*/torch::kInt64);

  const auto mismatches =
      detail::find_json_token_mismatches(initial_states, accepted_tokens);

  EXPECT_TRUE(mismatches.empty());
}

TEST(MtpJsonObjectStateTest, ReportsFirstAcceptedOutputMismatchPerSequence) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  JsonObjectGrammarState committed_state = grammar.initial_state();
  ASSERT_TRUE(committed_state.accept_token(/*open_object=*/0));
  const std::vector<JsonObjectGrammarState> initial_states = {
      committed_state, JsonObjectGrammarState()};
  const auto accepted_tokens =
      torch::tensor(/*values=*/{{1, 4, 3, -1, -1, -1}, {5, 4, 3, 2, 1, 0}},
                    /*options=*/torch::kInt64);

  const auto mismatches =
      detail::find_json_token_mismatches(initial_states, accepted_tokens);

  ASSERT_EQ(mismatches.size(), 1u);
  EXPECT_EQ(mismatches[0].sequence_index, 0u);
  EXPECT_EQ(mismatches[0].token_offset, 1u);
  EXPECT_EQ(mismatches[0].token_id, 4);
  EXPECT_EQ(mismatches[0].committed_tokens, 2u);
}

TEST(MtpJsonObjectStateTest, AcceptedOutputStopsAtAnyNegativePadding) {
  JsonObjectGrammar grammar = make_mtp_grammar();
  const std::vector<JsonObjectGrammarState> initial_states = {
      grammar.initial_state()};
  const auto accepted_tokens =
      torch::tensor(/*values=*/{{0, -2}}, /*options=*/torch::kInt64);

  const auto mismatches =
      detail::find_json_token_mismatches(initial_states, accepted_tokens);
  EXPECT_TRUE(mismatches.empty());
}

}  // namespace
}  // namespace xllm
