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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "common/metrics.h"
#include "core/framework/speculative/metrics.h"
#include "tests/core/framework/sampling/sampling_test_utils.h"

namespace xllm {

namespace {

using testutil::make_rejection_params;

TEST(SpeculativeTokenStatsTest, CountsOneRoundForEveryVerifiedRow) {
  for (const torch::ScalarType dtype : {torch::kInt32, torch::kInt64}) {
    const auto tokens = torch::tensor({{10, -1, -1, -1, -1, -1, -1, -1},
                                       {20, 21, -1, -1, -1, -1, -1, -1},
                                       {30, 31, 32, 33, 34, 35, 36, 37},
                                       {40, -1, -1, -1, -1, -1, -1, -1}},
                                      dtype);
    const auto stats = record_spec_metrics(tokens, {});
    ASSERT_EQ(stats.size(), 4U);
    const std::vector<int64_t> accepted{0, 1, 7, 0};
    for (size_t row = 0; row < accepted.size(); ++row) {
      EXPECT_EQ(stats[row].num_accepted_draft_tokens_, accepted[row]);
      EXPECT_EQ(stats[row].verified_rounds, 1);
    }
  }
}

TEST(SpeculativeTokenStatsTest, GreedyExcludesTargetTokens) {
  const torch::Tensor num_draft_tokens = torch::tensor(
      {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}, {1, 2, 3}}, torch::kInt64);
  // Reject at each possible position, then accept the entire final row.
  // One-hot logits make the greedy target deterministic: draft columns force
  // tokens 9/2/3, the bonus column always picks 8.
  const int64_t vocab_size = 10;
  torch::Tensor target_logits =
      torch::zeros({4, 4, vocab_size}, torch::kFloat32);
  target_logits.scatter_(
      /*dim=*/-1,
      torch::tensor({{9, 2, 3, 8}, {1, 9, 3, 8}, {1, 2, 9, 8}, {1, 2, 3, 8}},
                    torch::kInt64)
          .unsqueeze(/*dim=*/-1),
      /*value=*/10.0f);
  SamplingParameters rejection_params = make_rejection_params();
  const SampleOutput sampled =
      rejection_sample(rejection_params,
                       num_draft_tokens,
                       {},
                       testutil::flatten_rows(target_logits));
  const torch::Tensor& masked_tokens = sampled.next_tokens;
  ASSERT_TRUE(torch::equal(
      masked_tokens,
      torch::tensor(
          {{9, -1, -1, -1}, {1, 9, -1, -1}, {1, 2, 9, -1}, {1, 2, 3, 8}},
          torch::kInt64)));

  std::array<bvar::Adder<double>*, 3> per_pos;
  std::array<double, 3> before;
  for (size_t pos = 0; pos < per_pos.size(); ++pos) {
    per_pos[pos] =
        MULTI_COUNTER_speculative_num_accepted_tokens_per_pos.get_stats(
            {std::to_string(pos)});
    before[pos] = per_pos[pos]->get_value();
  }
  const auto stats = record_spec_metrics(masked_tokens, {});
  ASSERT_EQ(stats.size(), 4);
  for (size_t row = 0; row < stats.size(); ++row) {
    EXPECT_EQ(stats[row].num_accepted_draft_tokens_, static_cast<int64_t>(row));
    EXPECT_EQ(stats[row].proposed_tokens, 3);
    EXPECT_EQ(stats[row].verified_rounds, 1);
  }
  for (size_t pos = 0; pos < per_pos.size(); ++pos) {
    EXPECT_DOUBLE_EQ(per_pos[pos]->get_value() - before[pos],
                     per_pos.size() - pos);
  }
}

TEST(SpeculativeTokenStatsTest, BlockHandlesSingleAndZeroDrafts) {
  const torch::Tensor num_draft_tokens =
      torch::tensor({{1}, {1}}, torch::kInt64);
  const int64_t vocab_size = 10;
  torch::Tensor target_logits =
      torch::zeros({2, 2, vocab_size}, torch::kFloat32);
  target_logits.scatter_(
      /*dim=*/-1,
      torch::tensor({{9, 8}, {1, 8}}, torch::kInt64).unsqueeze(/*dim=*/-1),
      /*value=*/10.0f);
  SamplingParameters rejection_params = make_rejection_params();
  const SampleOutput sampled =
      rejection_sample(rejection_params,
                       num_draft_tokens,
                       {},
                       testutil::flatten_rows(target_logits));
  const auto stats = record_spec_metrics(sampled.next_tokens, {});
  ASSERT_EQ(stats.size(), 2);
  EXPECT_EQ(stats[0].num_accepted_draft_tokens_, 0);
  EXPECT_EQ(stats[0].proposed_tokens, 1);
  EXPECT_EQ(stats[1].num_accepted_draft_tokens_, 1);
  EXPECT_EQ(stats[1].proposed_tokens, 1);

  const torch::Tensor empty_drafts = torch::empty({2, 0}, torch::kInt64);
  torch::Tensor bonus_only_logits =
      torch::zeros({2, 1, vocab_size}, torch::kFloat32);
  bonus_only_logits.scatter_(/*dim=*/-1,
                             torch::full({2, 1, 1}, 8, torch::kInt64),
                             /*value=*/10.0f);
  const SampleOutput bonus_only =
      rejection_sample(rejection_params,
                       empty_drafts,
                       {},
                       testutil::flatten_rows(bonus_only_logits));
  const torch::Tensor& bonus_only_tokens = bonus_only.next_tokens;
  ASSERT_TRUE(
      torch::equal(bonus_only_tokens, torch::full({2, 1}, 8, torch::kInt64)));
  const auto zero_stats = record_spec_metrics(bonus_only_tokens, {});
  ASSERT_EQ(zero_stats.size(), 2);
  for (const SpeculativeTokenStats& row_stats : zero_stats) {
    EXPECT_EQ(row_stats.num_accepted_draft_tokens_, 0);
    EXPECT_EQ(row_stats.proposed_tokens, 0);
    EXPECT_EQ(row_stats.verified_rounds, 1);
  }
}

}  // namespace
}  // namespace xllm
