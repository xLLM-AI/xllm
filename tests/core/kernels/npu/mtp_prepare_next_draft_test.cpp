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

#include "core/kernels/npu/tilelang/mtp_prepare_next_draft.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

namespace xllm::kernel::npu {
namespace {

class MtpPrepareNextDraftTest : public ::testing::Test {};

TEST_F(MtpPrepareNextDraftTest, ProducesExpectedOutputsForMixedAcceptance) {
  constexpr int32_t kBlockSize = 4;
  constexpr int64_t kHiddenSize = 16;
  const torch::Tensor accepted_tokens_cpu = torch::tensor(
      {{10, 11, 12, 13}, {20, 21, -1, -1}, {30, -1, -1, -1}}, torch::kLong);
  const torch::Tensor accepted_embeddings_cpu =
      torch::arange(3 * 4 * kHiddenSize, torch::kFloat)
          .reshape({3, 4, kHiddenSize})
          .to(torch::kBFloat16);
  const torch::Tensor placeholder_cpu =
      torch::full({kHiddenSize}, -7.0, torch::kBFloat16);
  const torch::Tensor base_positions_cpu =
      torch::tensor({4, 8, 12}, torch::kInt);
  const torch::Tensor base_kv_seq_lens_cpu =
      torch::tensor({5, 9, 13}, torch::kInt);
  const torch::Tensor block_tables_cpu = torch::tensor(
      {{10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}, {30, 31, 32, 33, 34}},
      torch::kInt);
  const torch::Device npu_device("npu:0");

  const auto output =
      try_mtp_prepare_next_draft(accepted_tokens_cpu.to(npu_device),
                                 accepted_embeddings_cpu.to(npu_device),
                                 placeholder_cpu.to(npu_device),
                                 base_positions_cpu.to(npu_device),
                                 base_kv_seq_lens_cpu.to(npu_device),
                                 block_tables_cpu.to(npu_device),
                                 kBlockSize);
  ASSERT_TRUE(output.has_value());

  const torch::Tensor expected_tokens =
      torch::tensor({12, 13, 20, 21, 30, 30}, torch::kInt);
  const torch::Tensor expected_embeddings =
      torch::stack({accepted_embeddings_cpu[0][2],
                    accepted_embeddings_cpu[0][3],
                    accepted_embeddings_cpu[1][0],
                    accepted_embeddings_cpu[1][1],
                    placeholder_cpu,
                    accepted_embeddings_cpu[2][0]});
  const torch::Tensor expected_positions =
      torch::tensor({7, 8, 9, 10, 12, 13}, torch::kInt);
  const torch::Tensor expected_kv_seq_lens =
      torch::tensor(/*data=*/{8, 9, 10, 11, 13, 14}, /*options=*/torch::kInt);
  const torch::Tensor expected_slots =
      torch::tensor({47, 48, 91, 90, 134, 133}, torch::kInt);

  EXPECT_TRUE(torch::equal(output->token_ids.cpu(), expected_tokens));
  EXPECT_TRUE(torch::equal(output->embeddings.cpu(), expected_embeddings));
  EXPECT_TRUE(torch::equal(output->positions.cpu(), expected_positions));
  EXPECT_TRUE(torch::equal(output->kv_seq_lens.cpu(), expected_kv_seq_lens));
  EXPECT_TRUE(torch::equal(output->cache_slots.cpu(), expected_slots));
}

TEST_F(MtpPrepareNextDraftTest, ConvertsInt64Metadata) {
  const torch::Device device("npu:0");
  const torch::Tensor tokens =
      torch::tensor({{10, 11, 12, 13}}, torch::kLong).to(device);
  const torch::Tensor hidden =
      torch::arange(/*end=*/64, /*options=*/torch::kFloat)
          .reshape(/*shape=*/{1, 4, 16})
          .to(/*dtype=*/torch::kFloat16)
          .to(device);
  const torch::Tensor placeholder = torch::full({16}, -7, hidden.options());
  const torch::Tensor positions = torch::tensor({126}, torch::kLong).to(device);
  const torch::Tensor lengths = torch::tensor({127}, torch::kLong).to(device);
  const torch::Tensor tables =
      torch::tensor({{10, 20}}, torch::kLong).to(device);
  const auto first = try_mtp_prepare_next_draft(tokens,
                                                hidden,
                                                placeholder,
                                                positions,
                                                lengths,
                                                tables,
                                                /*block_size=*/128);
  ASSERT_TRUE(first.has_value());
  EXPECT_TRUE(torch::equal(first->cache_slots.cpu(),
                           torch::tensor({2561, 2562}, torch::kInt)));
  tokens.slice(/*dim=*/1, /*start=*/1).fill_(-1);
  positions.fill_(256);
  const auto second = try_mtp_prepare_next_draft(tokens,
                                                 hidden,
                                                 placeholder,
                                                 positions,
                                                 lengths,
                                                 tables,
                                                 /*block_size=*/128);
  ASSERT_TRUE(second.has_value());
  EXPECT_TRUE(torch::equal(second->token_ids.cpu(),
                           torch::tensor({10, 10}, torch::kInt)));
  EXPECT_TRUE(torch::equal(second->embeddings[0].cpu(), placeholder.cpu()));
  EXPECT_TRUE(torch::equal(second->embeddings[1].cpu(), hidden[0][0].cpu()));
  EXPECT_TRUE(torch::equal(second->positions.cpu(),
                           torch::tensor({256, 257}, torch::kInt)));
  EXPECT_TRUE(torch::equal(
      second->kv_seq_lens.cpu(),
      torch::tensor(/*data=*/{127, 128}, /*options=*/torch::kInt)));
  EXPECT_TRUE(torch::equal(
      second->cache_slots.cpu(),
      torch::tensor(/*values=*/{2560, 1407}, /*options=*/torch::kInt)));
}

TEST_F(MtpPrepareNextDraftTest, RefreshesSharedSlotsAcrossAcceptanceAndPages) {
  const torch::Device device("npu:0");
  const torch::Tensor tokens =
      torch::tensor({{10, 11, 12}, {20, -1, -1}, {30, -1, -1}}, torch::kLong)
          .to(device);
  const torch::Tensor positions =
      torch::tensor(/*values=*/{4, 6, 4}, /*options=*/torch::kInt).to(device);
  const torch::Tensor lengths =
      torch::tensor({5, 7, 5}, torch::kInt).to(device);
  const torch::Tensor tables =
      torch::tensor({{10, 11, 12}, {20, 21, 22}, {0, 0, 0}}, torch::kInt)
          .to(device);
  const torch::Tensor shared_tables =
      torch::tensor({{60, 62, 64}, {100, 102, 104}, {60, 60, 60}}, torch::kInt)
          .to(device);
  const torch::Tensor hidden = torch::ones(
      /*size=*/{3, 3, 16}, tokens.options().dtype(/*dtype=*/torch::kBFloat16));
  const torch::Tensor placeholder =
      torch::zeros(/*size=*/{16}, hidden.options());
  const auto output = try_mtp_prepare_next_draft(tokens,
                                                 hidden,
                                                 placeholder,
                                                 positions,
                                                 lengths,
                                                 tables,
                                                 /*block_size=*/4,
                                                 shared_tables);
  ASSERT_TRUE(output.has_value());
  EXPECT_TRUE(torch::equal(
      output->cache_slots.cpu(),
      torch::tensor(/*data=*/{46, 47, 88, 87, 2, 1}, /*options=*/torch::kInt)));
  EXPECT_TRUE(torch::equal(output->shared_cache_slots.cpu(),
                           torch::tensor(/*data=*/{250, 251, 416, 411, -1, -1},
                                         /*options=*/torch::kInt)));

  const auto shifted = try_mtp_prepare_next_draft(tokens,
                                                  hidden,
                                                  placeholder,
                                                  positions,
                                                  lengths,
                                                  tables,
                                                  /*block_size=*/4,
                                                  shared_tables,
                                                  /*draft_position_offset=*/-1);
  ASSERT_TRUE(shifted.has_value());
  EXPECT_TRUE(torch::equal(shifted->cache_slots.cpu(),
                           torch::tensor(/*values=*/{45, 46, 87, 86, 1, 0},
                                         /*options=*/torch::kInt)));
  EXPECT_TRUE(
      torch::equal(shifted->shared_cache_slots.cpu(),
                   torch::tensor(/*values=*/{249, 250, 411, 410, -1, -1},
                                 /*options=*/torch::kInt)));

  positions.fill_(/*value=*/10);
  lengths.fill_(/*value=*/11);
  const auto out_of_range = try_mtp_prepare_next_draft(tokens,
                                                       hidden,
                                                       placeholder,
                                                       positions,
                                                       lengths,
                                                       tables,
                                                       /*block_size=*/4,
                                                       shared_tables);
  ASSERT_TRUE(out_of_range.has_value());
  EXPECT_TRUE(torch::equal(out_of_range->shared_cache_slots.cpu(),
                           torch::tensor(/*data=*/{-1, -1, -1, 419, -1, -1},
                                         /*options=*/torch::kInt)));
  positions.copy_(
      torch::tensor(/*values=*/{4, 6, 4}, /*options=*/torch::kInt).to(device));
  lengths.copy_(
      torch::tensor(/*values=*/{5, 7, 5}, /*options=*/torch::kInt).to(device));
}

TEST_F(MtpPrepareNextDraftTest, RejectsUnsupportedHostInputs) {
  const torch::Tensor tokens =
      torch::tensor(/*values=*/{{1, 2}}, /*options=*/torch::kLong);
  const torch::Tensor embeddings =
      torch::zeros(/*size=*/{1, 2, 16}, /*options=*/torch::kBFloat16);
  const torch::Tensor placeholder =
      torch::zeros(/*size=*/{16}, /*options=*/torch::kBFloat16);
  const torch::Tensor positions =
      torch::tensor(/*values=*/{1}, /*options=*/torch::kInt);
  const torch::Tensor kv_seq_lens =
      torch::tensor(/*values=*/{2}, /*options=*/torch::kInt);
  const torch::Tensor block_tables =
      torch::tensor(/*values=*/{{0, 1}}, /*options=*/torch::kInt);

  EXPECT_FALSE(try_mtp_prepare_next_draft(tokens,
                                          embeddings,
                                          placeholder,
                                          positions,
                                          kv_seq_lens,
                                          block_tables,
                                          /*block_size=*/4)
                   .has_value());
}

TEST_F(MtpPrepareNextDraftTest,
       PreparesVerifierPrefixWithSharedPagesAndPadding) {
  const torch::Device device("npu:0");
  const torch::Tensor positions = torch::tensor({4, 8}, torch::kInt).to(device);
  const torch::Tensor lengths = torch::tensor({5, 9}, torch::kInt).to(device);
  const torch::Tensor tables =
      torch::tensor({{10, 11, 12}, {0, 0, 0}}, /*options=*/torch::kInt)
          .to(device);
  const torch::Tensor shared_tables =
      torch::tensor({{60, 62, 64}, {60, 60, 60}}, /*options=*/torch::kInt)
          .to(device);
  const auto token_dtype = torch::kInt;
  const torch::Tensor tokens =
      torch::tensor(/*data=*/{{10, 11, -1}, {20, -1, -1}}, token_dtype)
          .to(device);
  const auto output = try_mtp_prepare_draft_prefix(tokens,
                                                   positions,
                                                   lengths,
                                                   tables,
                                                   /*block_size=*/4,
                                                   shared_tables);
  ASSERT_TRUE(output.has_value());
  EXPECT_TRUE(
      torch::equal(output->token_ids.cpu(),
                   torch::tensor(/*data=*/{10, 11, 0, 20, 0, 0}, token_dtype)));
  EXPECT_TRUE(
      torch::equal(output->positions.cpu(),
                   torch::tensor(/*data=*/{4, 5, 6, 8, 9, 10}, token_dtype)));
  EXPECT_TRUE(torch::equal(output->kv_seq_lens.cpu(),
                           torch::tensor(/*data=*/{7, 11}, token_dtype)));
  EXPECT_TRUE(
      torch::equal(output->cache_slots.cpu(),
                   torch::tensor(/*data=*/{44, 45, 46, 0, 1, 2}, token_dtype)));
  EXPECT_TRUE(torch::equal(
      output->shared_cache_slots.cpu(),
      torch::tensor(/*data=*/{248, 249, 250, -1, -1, -1}, token_dtype)));
  EXPECT_TRUE(torch::equal(output->logits_indices.cpu(),
                           torch::tensor(/*data=*/{1, 3}, token_dtype)));

  positions.fill_(/*value=*/1);
  lengths.fill_(/*value=*/12);
  tokens.fill_(/*value=*/-1);
  tokens.select(/*dim=*/1, /*index=*/0).fill_(/*value=*/42);
  const auto boundary = try_mtp_prepare_draft_prefix(tokens,
                                                     positions,
                                                     lengths,
                                                     tables,
                                                     /*block_size=*/4,
                                                     shared_tables);
  ASSERT_TRUE(boundary.has_value());
  EXPECT_TRUE(
      torch::equal(boundary->cache_slots.cpu(),
                   torch::tensor(/*data=*/{51, 0, 0, 3, 0, 0}, token_dtype)));
  EXPECT_TRUE(torch::equal(
      boundary->shared_cache_slots.cpu(),
      torch::tensor(/*data=*/{259, -1, -1, -1, -1, -1}, token_dtype)));
  EXPECT_TRUE(torch::equal(boundary->logits_indices.cpu(),
                           torch::tensor(/*data=*/{0, 3}, token_dtype)));
}

}  // namespace
}  // namespace xllm::kernel::npu
