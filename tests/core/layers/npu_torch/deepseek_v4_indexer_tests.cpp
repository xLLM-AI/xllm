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

#include <span>

#include "core/framework/model_context/model_context.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/layers/common/attention_metadata.h"
#include "framework/model/model_params.h"
#include "layers/common/dsa_metadata_builder.h"

namespace xllm {
namespace layer {

TEST(DeepseekV4IndexerTest, WindowOnlyDraftKeepsJustTheTargetWindow) {
  const auto context = [](const ModelArgs& args) {
    return ModelContext(ParallelArgs(1, 1, nullptr),
                        args,
                        QuantArgs{},
                        torch::TensorOptions().device(torch::kCPU));
  };
  ModelArgs args;
  args.model_type("deepseek_v4").n_layers(2).compress_ratios({128, 4});
  const auto target = context(args);
  args.model_type("deepseek_v4_dspark").n_layers(1).compress_ratios({1});
  auto draft = context(args);
  draft.inherit_cache_tables(target);
  ASSERT_EQ(draft.cache_tables().slots().size(), 1u);
  EXPECT_EQ(draft.cache_tables().slots().front().pool, BlockType::SWA);

  args.model_type("deepseek_v4_mtp").compress_ratios({128});
  auto mtp = context(args);
  mtp.inherit_cache_tables(target);
  EXPECT_EQ(mtp.cache_tables().history_slot(128), 2);
}

TEST(DeepseekV4IndexerTest, ProLayersUseExportedBlockTables) {
  const std::vector<int32_t> ratios = {128, 128, 4};
  std::vector<std::vector<DSACacheInfo>> caches;
  std::vector<DSAGroupInfo> groups;
  DSAMetadataBuilder::build_cache_info(
      ratios, CacheTableLayout::deepseek_v4(ratios), 128, caches, groups);

  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 1;
  params.attention.host.kv_seq_lens = {128};
  params.attention.host.q_cu_seq_lens = {0, 1};
  params.attention.device.q_cu_seq_lens = torch::tensor({0, 1}, torch::kInt32);
  // The batch exports SWA, C4 and C128 even when layer 0 uses C128.
  params.multi_block_tables = {torch::full({1, 1}, 10, torch::kInt32),
                               torch::full({1, 1}, 41, torch::kInt32),
                               torch::full({1, 1}, 3, torch::kInt32)};
  const auto metadata = DSAMetadataBuilder::build(
      params, torch::tensor({127}, torch::kInt64), caches, groups);
  const auto& dsa = *metadata.dsa_metadata;
  ASSERT_EQ(dsa.block_tables.size(), 3);
  EXPECT_EQ(dsa.block_tables[0][0].item<int32_t>(), 3);
  EXPECT_EQ(dsa.slot_mappings[0][0].item<int32_t>(), 3 * 128);
  for (const int index : {0, 1, 7}) {
    EXPECT_EQ(dsa.block_tables[2][index].item<int32_t>(), 41);
    EXPECT_EQ(dsa.slot_mappings[2][index].item<int32_t>(), 41 * 128 + 31);
  }
  EXPECT_EQ(dsa.slot_mappings[2][2].item<int32_t>(), 10 * 128 + 127);
}

TEST(DeepseekV4IndexerTest, C128LayerUsesTheExportedHistoryTable) {
  const std::vector<int32_t> ratios = {128, 128, 4};
  const std::vector<int32_t> local = {128};
  for (const size_t count : {2, 3}) {
    const auto tables =
        CacheTableLayout::deepseek_v4(std::span(ratios).first(count));
    std::vector<std::vector<DSACacheInfo>> caches;
    std::vector<DSAGroupInfo> groups;
    DSAMetadataBuilder::build_cache_info(local, tables, 128, caches, groups);
    ModelParams params;
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.num_sequences = 1;
    params.attention.host.kv_seq_lens = {128};
    params.attention.host.q_cu_seq_lens = {0, 1};
    params.attention.device.q_cu_seq_lens =
        torch::tensor({0, 1}, torch::kInt32);
    params.multi_block_tables = {torch::full({1, 1}, 10, torch::kInt32)};
    if (count == 3) {
      params.multi_block_tables.push_back(
          torch::full({1, 1}, 41, torch::kInt32));
    }
    params.multi_block_tables.push_back(torch::full({1, 1}, 3, torch::kInt32));
    ASSERT_EQ(groups.size(), params.multi_block_tables.size());
    const auto metadata = DSAMetadataBuilder::build(
        params, torch::tensor({127}, torch::kInt64), caches, groups);
    const auto& dsa = *metadata.dsa_metadata;
    ASSERT_EQ(dsa.block_tables.size(), 1);
    EXPECT_EQ(dsa.block_tables[0][0].item<int32_t>(), 3);
    EXPECT_EQ(dsa.slot_mappings[0][0].item<int32_t>(), 3 * 128);
    EXPECT_EQ(dsa.slot_mappings[0][1].item<int32_t>(), 10 * 128 + 127);
  }
}

TEST(DeepseekV4IndexerTest, GraphPaddingKeepsEmptyHistoryInItsExportedSlot) {
  const std::vector<int32_t> ratios = {128, 4};
  std::vector<std::vector<DSACacheInfo>> caches;
  std::vector<DSAGroupInfo> groups;
  DSAMetadataBuilder::build_cache_info(
      ratios, CacheTableLayout::deepseek_v4(ratios), 128, caches, groups);

  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 2;
  params.meta.actual_num_sequences = 2;
  params.attention.host.kv_seq_lens = {128, 128};
  params.attention.host.q_cu_seq_lens = {0, 1, 2};
  params.attention.device.q_cu_seq_lens =
      torch::tensor({0, 1, 2}, torch::kInt32);
  params.multi_block_tables = {
      torch::tensor({10, 11}, torch::kInt32).view({2, 1}),
      torch::full({2, 1}, -1, torch::kInt32),
      torch::tensor({3, 5}, torch::kInt32).view({2, 1})};
  const auto eager = DSAMetadataBuilder::build(
      params, torch::tensor({127, 127}, torch::kInt64), caches, groups);

  params.enable_graph = true;
  params.meta.num_sequences = 4;
  params.attention.host.kv_seq_lens = {128, 128, 0, 0};
  params.attention.host.q_cu_seq_lens = {0, 1, 2, 2, 2};
  params.attention.device.q_cu_seq_lens =
      torch::tensor({0, 1, 2, 2, 2}, torch::kInt32);
  params.attention.device.block_tables = torch::zeros({4, 3}, torch::kInt32);
  const auto graph = DSAMetadataBuilder::build(
      params, torch::tensor({127, 127, 0, 0}, torch::kInt64), caches, groups);
  const auto& dsa = *graph.dsa_metadata;
  EXPECT_TRUE(torch::equal(dsa.block_tables[1][0],
                           torch::full({4, 3}, -1, torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(dsa.slot_mappings[0][0],
                   torch::tensor({3 * 128, 5 * 128, -1, -1}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(dsa.slot_mappings[1][0],
                           torch::full({4}, -1, torch::kInt32)));
  // Compare the active SWA, C4 and C128 rows independently of bucket size.
  const auto& unpadded = *eager.dsa_metadata;
  const auto check_slot = [&](size_t layer, size_t index) {
    const auto& table = dsa.block_tables[layer][index];
    const auto& slots = dsa.slot_mappings[layer][index];
    EXPECT_TRUE(torch::equal(table.slice(0, 0, 2).slice(1, 0, 1),
                             unpadded.block_tables[layer][index]));
    EXPECT_TRUE(torch::equal(slots.slice(0, 0, 2),
                             unpadded.slot_mappings[layer][index]));
    EXPECT_TRUE(
        torch::equal(slots.slice(0, 2), torch::full({2}, -1, torch::kInt32)));
  };
  check_slot(1, 2);  // SWA
  check_slot(1, 0);  // C4
  check_slot(0, 0);  // C128
}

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
