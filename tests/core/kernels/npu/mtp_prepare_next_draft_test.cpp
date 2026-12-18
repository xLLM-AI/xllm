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

TEST(MtpPrepareNextDraftTest, RightAlignsAcceptedPrefixAndMapsSharedSlots) {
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
      torch::tensor(/*data=*/{4, 8, 12, 0}, /*options=*/torch::kLong);
  const torch::Tensor base_kv_seq_lens_cpu =
      torch::tensor(/*data=*/{5, 9, 13, 0}, /*options=*/torch::kLong);
  const torch::Tensor block_tables_cpu = torch::tensor(
      {{10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}, {0, 0, 0, 0, 0}},
      /*options=*/torch::kLong);
  const auto shared_tables = torch::tensor(
      {{60, 61, 62, 63, 64}, {100, 101, 102, 103, 104}, {60, 60, 60, 60, 60}},
      /*options=*/torch::kInt);
  const torch::Device npu_device("npu:0");

  const auto output =
      try_mtp_prepare_next_draft(accepted_tokens_cpu.to(npu_device),
                                 accepted_embeddings_cpu.to(npu_device),
                                 placeholder_cpu.to(npu_device),
                                 base_positions_cpu.to(npu_device),
                                 base_kv_seq_lens_cpu.to(npu_device),
                                 block_tables_cpu.to(npu_device),
                                 kBlockSize,
                                 shared_tables.to(npu_device));
  ASSERT_TRUE(output.has_value());

  const torch::Tensor expected_tokens =
      torch::tensor(/*data=*/{10, 11, 12, 13, 0, 0, 20, 21, 0, 0, 0, 30},
                    /*options=*/torch::kInt);
  const torch::Tensor expected_embeddings =
      torch::stack({accepted_embeddings_cpu[0][0],
                    accepted_embeddings_cpu[0][1],
                    accepted_embeddings_cpu[0][2],
                    accepted_embeddings_cpu[0][3],
                    placeholder_cpu,
                    placeholder_cpu,
                    accepted_embeddings_cpu[1][0],
                    accepted_embeddings_cpu[1][1],
                    placeholder_cpu,
                    placeholder_cpu,
                    placeholder_cpu,
                    accepted_embeddings_cpu[2][0]});
  const torch::Tensor expected_positions =
      torch::tensor(/*data=*/{5, 6, 7, 8, 9, 9, 9, 10, 13, 13, 13, 13},
                    /*options=*/torch::kInt);
  const torch::Tensor expected_kv_seq_lens =
      torch::tensor(/*data=*/{9, 11, 14}, /*options=*/torch::kInt);
  const torch::Tensor expected_slots =
      torch::tensor(/*data=*/{45, 46, 47, 48, 0, 0, 89, 90, 0, 0, 0, 1},
                    /*options=*/torch::kInt);

  EXPECT_TRUE(torch::equal(output->token_ids.cpu(), expected_tokens));
  EXPECT_TRUE(torch::equal(output->embeddings.cpu(), expected_embeddings));
  EXPECT_TRUE(torch::equal(output->positions.cpu(), expected_positions));
  EXPECT_TRUE(torch::equal(output->kv_seq_lens.cpu(), expected_kv_seq_lens));
  EXPECT_TRUE(torch::equal(output->cache_slots.cpu(), expected_slots));
  EXPECT_TRUE(torch::equal(
      output->shared_cache_slots.cpu(),
      torch::tensor(
          /*data=*/{245, 246, 247, 248, -1, -1, 409, 410, -1, -1, -1, -1},
          /*options=*/torch::kInt)));
}

TEST(MtpPrepareNextDraftTest, VerifierPrefixSamplesLastAcceptedRow) {
  const torch::Device device("npu:0");
  const torch::Tensor positions =
      torch::tensor(/*data=*/{4, 8}, /*options=*/torch::kInt).to(device);
  const torch::Tensor lengths =
      torch::tensor(/*data=*/{8, 9}, /*options=*/torch::kInt).to(device);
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
                           torch::tensor(/*data=*/{10, 11}, token_dtype)));
  EXPECT_TRUE(
      torch::equal(output->cache_slots.cpu(),
                   torch::tensor(/*data=*/{47, 48, 0, 0, 0, 0}, token_dtype)));
  EXPECT_TRUE(torch::equal(
      output->shared_cache_slots.cpu(),
      torch::tensor(/*data=*/{251, 256, -1, -1, -1, -1}, token_dtype)));
  EXPECT_TRUE(torch::equal(output->logits_indices.cpu(),
                           torch::tensor(/*data=*/{1, 3}, token_dtype)));
}

}  // namespace
}  // namespace xllm::kernel::npu
