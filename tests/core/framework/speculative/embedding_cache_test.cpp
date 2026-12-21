/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/framework/speculative/embedding_cache.h"

#include <gtest/gtest.h>

namespace xllm {

TEST(EmbeddingCacheTest, RetainsAcceptedTargetPrefixAfterOutputReuse) {
  EmbeddingCache cache(/*total_nums=*/2);
  const std::vector<int32_t> ids{0, 1};
  const std::vector<std::string> requests{"full", "partial"};
  const auto tokens = torch::tensor({{11, 12, 13, 14}, {21, 22, -1, -1}},
                                    /*options=*/torch::kInt);
  auto hidden = torch::arange(/*end=*/16, /*options=*/torch::kFloat)
                    .reshape(/*shape=*/{2, 4, 2});
  const auto expected_hidden = hidden.clone();
  cache.write_target_context(ids, requests, tokens, hidden);
  hidden.zero_();

  const auto states = cache.read_decode_states(
      /*embedding_ids=*/{1, 0}, /*request_ids=*/{"partial", "full"});
  EXPECT_EQ(states[0].accepted_token_ids_, (std::vector<int32_t>{21, 22}));
  EXPECT_EQ(states[1].accepted_token_ids_,
            (std::vector<int32_t>{11, 12, 13, 14}));
  EXPECT_TRUE(torch::equal(states[0].accepted_embeddings_,
                           expected_hidden[1].narrow(/*dim=*/0,
                                                     /*start=*/0,
                                                     /*length=*/2)));
  EXPECT_TRUE(torch::equal(states[1].accepted_embeddings_, expected_hidden[0]));
  EXPECT_EQ(
      cache.read_accepted_prefix_lengths(
          /*embedding_ids=*/{0, 1}, /*request_ids=*/{"recycled", "partial"}),
      (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(cache
                .read_decode_states(/*embedding_ids=*/{0},
                                    /*request_ids=*/{"recycled"})[0]
                .token_id,
            -1);
}

TEST(EmbeddingCacheTest, DeferredTokensFollowBatchIdentityAndSlotReuse) {
  EmbeddingCache cache(/*total_nums=*/2);
  const std::vector<int32_t> ids{0, 1};
  const std::vector<std::string> requests{"finished", "continuing"};
  const auto tokens = torch::tensor({{11, -1}, {21, 22}}, torch::kLong);
  cache.defer_target_context(ids, requests, tokens, tokens.clone(), nullptr);
  EXPECT_TRUE(cache.pending_tokens(ids, requests).is_same(tokens));
  EXPECT_FALSE(cache.pending_tokens({1, 0}, requests).defined());
  EXPECT_FALSE(cache.pending_tokens(ids, {"new", "continuing"}).defined());

  const std::vector<int64_t> next{31};
  cache.write_prefill_target_context({0}, {"new"}, next);
  EXPECT_FALSE(cache.pending_tokens(ids, requests).defined());
  const auto states = cache.read_decode_states(ids, {"new", "continuing"});
  EXPECT_EQ(states[0].token_id, 31);
  EXPECT_EQ(states[0].position_offset, 0);
  EXPECT_EQ(states[1].token_id, 22);
  EXPECT_EQ(states[1].position_offset, 1);
}

TEST(EmbeddingCacheTest, BootstrapKeepsAcceptedContextUntilSlotReuse) {
  EmbeddingCache cache(/*total_nums=*/1);
  const auto hidden = torch::tensor({{{1.0f, 2.0f}, {3.0f, 4.0f}}});
  cache.write_target_context(
      /*embedding_ids=*/{0},
      /*request_ids=*/{"active"},
      torch::tensor({{11, 12}}, /*options=*/torch::kInt),
      hidden);
  auto bootstrap = torch::tensor(/*values=*/{9.0f, 9.0f});
  const auto expected_position =
      torch::tensor(/*data=*/{4, 7, 5}, /*options=*/torch::kInt);
  auto mrope_position = expected_position.clone();
  cache.write_mtp_bootstrap_context(
      /*embedding_id=*/0,
      /*request_id=*/"active",
      /*token_id=*/12,
      bootstrap,
      mrope_position);
  const auto active = cache.read_decode_states(
      /*embedding_ids=*/{0}, /*request_ids=*/{"active"});
  EXPECT_EQ(active[0].accepted_token_ids_, (std::vector<int32_t>{11, 12}));
  EXPECT_TRUE(torch::equal(active[0].accepted_embeddings_, hidden[0]));

  cache.write_mtp_bootstrap_context(
      /*embedding_id=*/0,
      /*request_id=*/"recycled",
      /*token_id=*/19,
      bootstrap,
      mrope_position);
  bootstrap.zero_();
  mrope_position.zero_();
  const auto recycled = cache.read_decode_states(
      /*embedding_ids=*/{0}, /*request_ids=*/{"recycled"});
  EXPECT_EQ(recycled[0].accepted_token_ids_, std::vector<int32_t>{19});
  EXPECT_TRUE(
      torch::equal(recycled[0].prefill_mrope_position_, expected_position));
  EXPECT_TRUE(torch::equal(recycled[0].accepted_embeddings_,
                           torch::tensor({{9.0f, 9.0f}})));
}

TEST(EmbeddingCacheTest, AdvancesDecodeTailWithoutDraftEmbeddings) {
  EmbeddingCache cache(/*total_nums=*/1);
  const std::vector<int32_t> ids{0};
  const std::vector<std::string> requests{"req"};
  cache.write_target_context(
      ids, requests, torch::tensor({{41, 42, -1}}, /*options=*/torch::kInt));
  const auto states = cache.read_decode_states(ids, requests);
  EXPECT_EQ(states[0].token_id, 42);
  EXPECT_EQ(states[0].position_offset, 1);
}

}  // namespace xllm
