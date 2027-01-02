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

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_types.h"
#include "core/framework/speculative/first_draft_cache.h"

namespace xllm {

TEST(EmbeddingCacheTest, ReordersDecodeTailsAndIgnoresRecycledSlots) {
  EmbeddingCache cache(/*total_nums=*/2);
  const std::vector<int32_t> ids{0, 1};
  const std::vector<std::string> requests{"full", "partial"};
  const auto tokens = torch::tensor({{11, 12, 13, 14}, {21, 22, -1, -1}},
                                    /*options=*/torch::kInt);
  cache.write_target_context(ids, requests, tokens);
  const auto states = cache.read_decode_states(
      /*embedding_ids=*/{1, 0}, /*request_ids=*/{"partial", "full"});
  EXPECT_EQ(states[0].token_id, 22);
  EXPECT_EQ(states[0].position_offset, 1);
  EXPECT_EQ(states[1].token_id, 14);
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

TEST(EagleDraftInputTest, AcceptsFlattenedHyperConnections) {
  ModelArgs args;
  args.model_type() = "deepseek_v4_mtp";
  args.hidden_size() = 2;
  args.hc_mult() = 4;
  EagleDraftInput draft{torch::tensor(/*values=*/{1}, /*options=*/torch::kInt),
                        torch::ones(/*size=*/{1, 8})};
  EXPECT_TRUE(draft.valid_handoff(
      /*vocab_size=*/8, mtp_hidden_state_width(args), /*dtype=*/torch::kFloat));
}

TEST(EagleDraftInputTest, RejectsIncompatibleHandoff) {
  EagleDraftInput draft{torch::tensor(/*values=*/{7}, /*options=*/torch::kInt),
                        torch::tensor(/*values=*/{{1.f, 2.f}})};
  EXPECT_TRUE(draft.valid_handoff(
      /*vocab_size=*/8, /*hidden_size=*/2, /*dtype=*/torch::kFloat));
  EXPECT_FALSE(draft.valid_handoff(
      /*vocab_size=*/7, /*hidden_size=*/2, /*dtype=*/torch::kFloat));
  EXPECT_FALSE(draft.valid_handoff(
      /*vocab_size=*/8, /*hidden_size=*/1, /*dtype=*/torch::kFloat));
  EXPECT_FALSE(draft.valid_handoff(
      /*vocab_size=*/8, /*hidden_size=*/2, /*dtype=*/torch::kHalf));
}

TEST(FirstDraftCacheTest, ReleaseDropsUnconsumedProposal) {
  FirstDraftCache cache;
  EmbeddingInput embedding;
  embedding.embedding_ids = {0};
  embedding.request_ids = {"cancelled"};
  auto topk = MtpTopkState::from_tensor(torch::tensor(/*values=*/{{41}}));
  std::weak_ptr<const MtpTopkState> retained = topk;
  cache.write(
      embedding,
      {{torch::tensor(/*values=*/{11}), torch::tensor(/*values=*/{{1.f}})},
       std::move(topk),
       {}},
      {});
  EXPECT_FALSE(retained.expired());
  cache.release(embedding.embedding_ids);
  EXPECT_TRUE(retained.expired());
}

TEST(FirstDraftCacheTest, PreservesTopkAcrossLocalBatches) {
  FirstDraftCache cache;
  EmbeddingInput embedding;
  embedding.embedding_ids = {0, 1};
  embedding.request_ids = {"a", "b"};
  cache.write(
      embedding,
      {{torch::tensor(/*values=*/{11, 22}),
        torch::tensor(/*values=*/{{1.f}, {2.f}})},
       MtpTopkState::from_tensor(torch::tensor(/*values=*/{{41}, {42}})),
       {}},
      {});
  embedding.embedding_ids = {2};
  embedding.request_ids = {"c"};
  cache.write(
      embedding,
      {{torch::tensor(/*values=*/{33}), torch::tensor(/*values=*/{{3.f}})},
       MtpTopkState::from_tensor(torch::tensor(/*values=*/{{43}})),
       {}},
      {});
  embedding.embedding_ids = {1, 2, 0};
  embedding.request_ids = {"b", "c", "a"};
  const auto draft = cache.take(embedding, /*keep_logits=*/false);
  ASSERT_NE(draft.topk_, nullptr);
  EXPECT_TRUE(torch::equal(*draft.topk_->as_tensor(),
                           torch::tensor(/*values=*/{{42}, {43}, {41}})));
}

TEST(FirstDraftCacheTest, RetainsSingleStepTokensWithoutHiddenStates) {
  FirstDraftCache cache;
  EmbeddingInput embedding;
  embedding.embedding_ids = {0, 1};
  embedding.request_ids = {"a", "b"};
  cache.write(
      embedding, {{torch::tensor(/*values=*/{11, 22}), {}}, nullptr, {}}, {});
  embedding.embedding_ids = {1};
  embedding.request_ids = {"b"};
  cache.write(
      embedding, {{torch::tensor(/*values=*/{33}), {}}, nullptr, {}}, {});
  embedding.embedding_ids = {1, 0};
  embedding.request_ids = {"b", "a"};
  const auto draft = cache.take(embedding, /*keep_logits=*/false);
  EXPECT_FALSE(draft.input_.hidden_states_.defined());
  EXPECT_TRUE(torch::equal(draft.input_.token_ids_,
                           torch::tensor(/*values=*/{33, 11})));
}

TEST(FirstDraftCacheTest, MixesTransferredAndReorderedLocalProposals) {
  FirstDraftCache cache;
  EmbeddingInput embedding;
  embedding.embedding_ids = {0, 1};
  embedding.request_ids = {"a", "b"};
  cache.write(embedding,
              {{torch::tensor(/*values=*/{11, 22}),
                torch::tensor(/*values=*/{{1.f}, {2.f}})},
               nullptr,
               {}},
              {});
  embedding.embedding_ids = {1, 2, 0};
  embedding.request_ids = {"b", "remote", "a"};
  embedding.eagle_draft_input_indices_ = {1};
  embedding.eagle_draft_input_ = {
      torch::tensor(/*values=*/{33}, /*options=*/torch::kInt),
      torch::tensor(/*values=*/{{3.f}})};
  const auto draft = cache.take(embedding, /*keep_logits=*/false);
  EXPECT_TRUE(torch::equal(
      draft.input_.token_ids_,
      torch::tensor(/*values=*/{22, 33, 11}, /*options=*/torch::kLong)));
  EXPECT_TRUE(torch::equal(draft.input_.hidden_states_,
                           torch::tensor(/*values=*/{{2.f}, {3.f}, {1.f}})));
}

}  // namespace xllm
