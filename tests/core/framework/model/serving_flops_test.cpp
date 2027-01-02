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

#include "core/framework/model/serving_flops.h"

#include <gtest/gtest.h>

#include <optional>

namespace xllm {
namespace {

ModelArgs dense_model() {
  ModelArgs args;
  args.model_type("qwen3")
      .hidden_size(8)
      .intermediate_size(12)
      .n_layers(2)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(4)
      .vocab_size(16);
  return args;
}

TEST(ServingFlopsTest, CountsOnlyNewQueriesButAttendsToCachedKeys) {
  const ModelArgs args = dense_model();
  // Across both layers: 1920 FLOPs per token for projections and 64 per
  // causal pair. Only the last prefill token needs the 256-FLOP LM head.
  EXPECT_EQ(estimate_serving_flops(args, {3}, {0}, /*logits_rows=*/1), 6400);
  EXPECT_EQ(estimate_serving_flops(args, {4}, {3}, /*logits_rows=*/1), 2432);
  EXPECT_EQ(estimate_serving_flops(args, {3, 4}, {0, 3}, /*logits_rows=*/2),
            8832);
}

TEST(ServingFlopsTest, ChunkingPreservesWorkWithoutRepeatingTheLmHead) {
  const ModelArgs args = dense_model();
  const auto first = estimate_serving_flops(args, {2}, {0}, /*logits_rows=*/0);
  const auto last = estimate_serving_flops(args, {4}, {2}, /*logits_rows=*/1);
  ASSERT_EQ(first, 4032);
  ASSERT_EQ(last, 4544);
  EXPECT_EQ(estimate_serving_flops(args, {4}, {0}, /*logits_rows=*/1),
            *first + *last);
}

TEST(ServingFlopsTest, UsesExplicitHeadWidthAndDefaultsToMultiHeadAttention) {
  ModelArgs args = dense_model();
  args.model_type("llama").n_kv_heads(std::nullopt).head_dim(2);
  EXPECT_EQ(estimate_serving_flops(args, {1}, {0}, /*logits_rows=*/1), 1952);
}

TEST(ServingFlopsTest, LongPrefillDoesNotOverflowTheTokenPairCount) {
  // The causal triangle alone has more than INT32_MAX query-key pairs.
  EXPECT_EQ(
      estimate_serving_flops(dense_model(), {65536}, {0}, /*logits_rows=*/1),
      137566880000.0);
}

TEST(ServingFlopsTest, OmitsEmptyAndUnsupportedInputs) {
  ModelArgs args = dense_model();
  EXPECT_FALSE(estimate_serving_flops(args, {}, {}, /*logits_rows=*/0));
  EXPECT_FALSE(estimate_serving_flops(args, {3}, {}, /*logits_rows=*/1));
  args.model_type("qwen3_moe");
  EXPECT_FALSE(estimate_serving_flops(args, {3}, {0}, /*logits_rows=*/1));
  args.model_type("qwen2").sliding_window(2);
  EXPECT_FALSE(estimate_serving_flops(args, {3}, {0}, /*logits_rows=*/1));
}

}  // namespace
}  // namespace xllm
