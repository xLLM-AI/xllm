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

#include "scheduler/linear_prefix_admission_policy.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/prefix/block_hasher.h"

namespace xllm {
namespace {

std::vector<XXH3Key> prompt_hashes(const std::vector<int32_t>& tokens,
                                   size_t block_size = 4) {
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(), tokens, block_size, hashes);
  return hashes;
}

std::vector<XXH3Key> branch_hashes(int32_t suffix,
                                   size_t shared_tokens = 8,
                                   size_t prompt_tokens = 40) {
  std::vector<int32_t> tokens(prompt_tokens, suffix);
  std::fill_n(tokens.begin(), shared_tokens, 1);
  return prompt_hashes(tokens);
}

LinearPrefixAdmissionPolicy::Options admission_options(
    size_t max_entries = 64,
    size_t min_distinct_successors = 4) {
  return {.chunk_size = 16,
          .max_entries = max_entries,
          .min_distinct_successors = min_distinct_successors};
}

Sequence make_sequence(const std::vector<int32_t>& tokens) {
  SequenceParams params;
  params.seq_capacity = 1024;
  return Sequence(/*index=*/0,
                  tokens,
                  /*input_embedding=*/torch::Tensor(),
                  MMData(),
                  IncrementalDecoder("", 0, false, false),
                  params);
}

}  // namespace

TEST(LinearPrefixAdmissionPolicyTest,
     AdmitsHotFrontPrefixBetweenChunkBoundaries) {
  LinearPrefixAdmissionPolicy policy(/*block_size=*/4, admission_options());
  const std::vector<XXH3Key> probe = branch_hashes(6);
  EXPECT_EQ(policy.find_checkpoint_tokens(probe), 0u);
  for (int32_t suffix = 2; suffix < 5; ++suffix) {
    policy.observe(branch_hashes(suffix));
    EXPECT_EQ(policy.find_checkpoint_tokens(probe), 0u);
  }
  policy.observe(branch_hashes(5));
  EXPECT_EQ(policy.find_checkpoint_tokens(probe), 8u);
}

TEST(LinearPrefixAdmissionPolicyTest,
     RepeatedIdenticalPromptsDoNotCreateCheckpoint) {
  LinearPrefixAdmissionPolicy policy(/*block_size=*/4, admission_options());
  const std::vector<XXH3Key> hashes =
      prompt_hashes(std::vector<int32_t>(40, 1));
  for (int32_t i = 0; i < 8; ++i) {
    policy.observe(hashes);
    EXPECT_EQ(policy.find_checkpoint_tokens(hashes), 0u);
  }
}

TEST(LinearPrefixAdmissionPolicyTest,
     IgnoresBoundariesAtChunkMultipleOrBelowBlockSize) {
  LinearPrefixAdmissionPolicy policy(/*block_size=*/4, admission_options());
  // Shared prefix of 16 tokens is already on chunk_size boundary (16).
  for (int32_t suffix = 2; suffix < 7; ++suffix) {
    policy.observe(branch_hashes(suffix, /*shared_tokens=*/16));
  }
  EXPECT_EQ(
      policy.find_checkpoint_tokens(branch_hashes(9, /*shared_tokens=*/16)),
      0u);
}

TEST(LinearPrefixAdmissionPolicyTest, EvictsColdEntriesWhenMaxEntriesReached) {
  using Clock = LinearPrefixAdmissionPolicy::Clock;
  LinearPrefixAdmissionPolicy policy(
      /*block_size=*/4,
      admission_options(/*max_entries=*/6, /*min_distinct_successors=*/4));
  const Clock::time_point start{};
  const std::vector<XXH3Key> probe = branch_hashes(6, 8, 12);
  policy.observe(prompt_hashes(std::vector<int32_t>(8, 1)), start);
  for (int32_t cold = 10; cold < 14; ++cold) {
    policy.observe(prompt_hashes(std::vector<int32_t>(4, cold)),
                   start + std::chrono::seconds(cold - 9));
  }
  for (int32_t suffix = 2; suffix <= 5; ++suffix) {
    const Clock::time_point now = start + std::chrono::seconds(suffix + 3);
    policy.observe(branch_hashes(suffix, 8, 12), now);
    EXPECT_EQ(policy.find_checkpoint_tokens(probe, now), suffix == 5 ? 8u : 0u);
  }
}

TEST(LinearPrefixAdmissionPolicyTest, PlanCheckpointStickyOnSequence) {
  LinearPrefixAdmissionPolicy policy(/*block_size=*/4, admission_options());
  for (int32_t suffix = 2; suffix < 6; ++suffix) {
    std::vector<int32_t> tokens(12, suffix);
    std::fill_n(tokens.begin(), 8, 1);
    Sequence seq = make_sequence(tokens);
    const size_t planned = policy.plan_checkpoint(&seq);
    EXPECT_EQ(planned, 0u);
  }
  std::vector<int32_t> probe_tokens(40, 99);
  std::fill_n(probe_tokens.begin(), 8, 1);
  Sequence probe_seq = make_sequence(probe_tokens);
  EXPECT_EQ(policy.plan_checkpoint(&probe_seq), 8u);
  EXPECT_EQ(probe_seq.linear_prefix_checkpoint_tokens(), 8u);
  // Subsequent calls return the sticky planned checkpoint.
  EXPECT_EQ(policy.plan_checkpoint(&probe_seq), 8u);
}

}  // namespace xllm
