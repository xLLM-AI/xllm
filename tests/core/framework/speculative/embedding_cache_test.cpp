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
