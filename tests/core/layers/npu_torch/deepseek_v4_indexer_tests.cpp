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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "core/layers/common/attention_metadata.h"
#include "framework/model/model_params.h"
#include "layers/common/dsa_metadata_builder.h"

namespace xllm {
namespace layer {

TEST(DeepseekV4IndexerTest, DsaTokenSlotsTrackCurrentDecodeStep) {
  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 2;
  params.attention.host.kv_seq_lens = {5, 8};
  params.attention.host.q_cu_seq_lens = {0, 1, 2};
  params.attention.device.q_cu_seq_lens = torch::tensor(
      params.attention.host.q_cu_seq_lens, /*options=*/torch::kInt32);
  params.attention.device.new_cache_slots =
      torch::tensor({10, 20}, torch::kInt32);
  params.multi_block_tables = {
      torch::tensor({{0}, {1}}, torch::kInt32),
      torch::tensor({{0}, {1}}, torch::kInt32),
  };

  const auto positions = torch::tensor({4, 7}, torch::kInt64);
  const std::vector<DSAGroupInfo> group_infos = {
      {DSACacheType::SLIDING_WINDOW, 1, 128},
      {DSACacheType::TOKEN, 4, 128},
  };
  const std::vector<std::vector<DSACacheInfo>> caches_info = {{
      {1, DSACacheType::TOKEN, 4, 128},
      {0, DSACacheType::SLIDING_WINDOW, 1, 128},
  }};

  auto metadata =
      DSAMetadataBuilder::build(params, positions, caches_info, group_infos);

  ASSERT_TRUE(metadata.dsa_metadata != nullptr);
  const auto& dsa = *metadata.dsa_metadata;
  ASSERT_EQ(dsa.slot_mappings.size(), 1);
  ASSERT_EQ(dsa.slot_mappings[0].size(), 2);

  const auto token_slots = dsa.slot_mappings[0][0];
  const auto expected_slots = torch::tensor({129}, torch::kInt32);
  EXPECT_TRUE(torch::equal(token_slots, expected_slots))
      << "token slots should include only current-step committed compressed "
         "slots";
}

TEST(DeepseekV4IndexerTest, DsaSwaBlockTableUsesLogicalColumnsWithoutWrap) {
  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 1;
  params.attention.host.kv_seq_lens = {1537};
  params.attention.host.q_cu_seq_lens = {0, 1};
  params.attention.device.q_cu_seq_lens = torch::tensor(
      params.attention.host.q_cu_seq_lens, /*options=*/torch::kInt32);
  params.meta.kv_max_seq_len = 1537;
  params.attention.device.new_cache_slots =
      torch::tensor({10 * 128}, torch::kInt32);
  params.multi_block_tables = {
      torch::tensor({{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}},
                    torch::kInt32),
  };

  const auto positions = torch::tensor({1536}, torch::kInt64);
  const std::vector<DSAGroupInfo> group_infos = {
      {DSACacheType::SLIDING_WINDOW, 1, 128},
  };
  const std::vector<std::vector<DSACacheInfo>> caches_info = {{
      {0, DSACacheType::SLIDING_WINDOW, 1, 128},
  }};

  auto metadata =
      DSAMetadataBuilder::build(params, positions, caches_info, group_infos);

  ASSERT_TRUE(metadata.dsa_metadata != nullptr);
  const auto& dsa = *metadata.dsa_metadata;
  ASSERT_EQ(dsa.block_tables.size(), 1);
  ASSERT_EQ(dsa.block_tables[0].size(), 1);
  ASSERT_EQ(dsa.slot_mappings.size(), 1);
  ASSERT_EQ(dsa.slot_mappings[0].size(), 1);

  const auto expected_bt = torch::tensor(
      {{-1, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10}}, torch::kInt32);
  EXPECT_TRUE(torch::equal(dsa.block_tables[0][0].cpu(), expected_bt));

  const auto expected_slot = torch::tensor({10 * 128}, torch::kInt32);
  EXPECT_TRUE(torch::equal(dsa.slot_mappings[0][0].cpu(), expected_slot));
}

TEST(DeepseekV4IndexerTest, DsaSwaUsesExplicitBlockParallelSlots) {
  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.meta.num_sequences = 3;
  params.meta.kv_max_seq_len = 8;
  params.attention.host.kv_seq_lens = {8, 8, 8};
  params.attention.host.q_cu_seq_lens = {0, 1, 2, 3};
  params.attention.device.q_cu_seq_lens = torch::tensor(
      params.attention.host.q_cu_seq_lens, /*options=*/torch::kInt32);
  params.attention.host.new_cache_slots = {5, 6, 7};
  params.multi_block_tables = {
      torch::tensor({{0, 1, 2}, {0, 1, 2}, {0, 1, 2}}, torch::kInt32)};

  const torch::Tensor positions = torch::tensor({5, 6, 7}, torch::kInt64);
  const std::vector<DSAGroupInfo> group_infos = {
      {DSACacheType::SLIDING_WINDOW, 1, 4}};
  const std::vector<std::vector<DSACacheInfo>> caches_info = {{
      {0, DSACacheType::SLIDING_WINDOW, 1, 4},
  }};

  const AttentionMetadata metadata =
      DSAMetadataBuilder::build(params, positions, caches_info, group_infos);

  ASSERT_TRUE(metadata.dsa_metadata != nullptr);
  ASSERT_EQ(metadata.dsa_metadata->slot_mappings.size(), 1);
  ASSERT_EQ(metadata.dsa_metadata->slot_mappings[0].size(), 1);
  EXPECT_TRUE(torch::equal(metadata.dsa_metadata->slot_mappings[0][0],
                           torch::tensor({5, 6, 7}, torch::kInt32)));
}

TEST(DeepseekV4IndexerTest, DsaDummyAttentionUsesPositionDevice) {
  ModelParams params_owner;
  ModelParams& params = params_owner;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 1;
  params.meta.kv_max_seq_len = 0;
  params.attention.host.kv_seq_lens = {0};
  params.attention.host.q_cu_seq_lens = {0, 0};

  const auto positions = torch::empty({0}, torch::kInt64);
  const std::vector<DSAGroupInfo> group_infos;
  const std::vector<std::vector<DSACacheInfo>> caches_info;

  auto metadata =
      DSAMetadataBuilder::build(params, positions, caches_info, group_infos);

  EXPECT_EQ(metadata.q_cu_seq_lens_host_.size(), 1);
  EXPECT_TRUE(metadata.slot_mapping.defined());
  EXPECT_EQ(metadata.slot_mapping.device(), positions.device());
}

}  // namespace layer
}  // namespace xllm
