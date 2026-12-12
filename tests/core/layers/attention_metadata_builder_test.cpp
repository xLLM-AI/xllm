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

#include "core/layers/common/attention_metadata_builder.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <memory>

#include "core/common/constants.h"
#include "core/framework/batch/batch_forward_type.h"
#include "core/framework/model/model_params.h"
#include "core/layers/common/attention_metadata.h"

namespace xllm::layer {
namespace {

ModelParams make_params() {
  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::PREFILL;
  params.meta.num_sequences = 3;
  params.meta.q_max_seq_len = 1;
  params.meta.kv_max_seq_len = 8;
  params.attention.host.q_seq_lens = {1, 1, 1};
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
  params.attention.device.q_seq_lens = torch::tensor({1, 1, 1}, options);
  params.attention.device.kv_seq_lens = torch::tensor({1, 4, 8}, options);
  params.attention.device.q_cu_seq_lens = torch::arange(/*end=*/4, options);
  params.attention.device.kv_cache_tokens_nums =
      torch::tensor({7, 0, 5}, options);
  params.embedding.linear_state_ids = {4, 2, 9};
  params.embedding.linear_state_indices = torch::tensor({4, 2, 9}, options);
  params.linear_state_validity_mask = {0, 1, 0};
  return params;
}

TEST(AttentionMetadataBuilderTest, LinearPrefillSchedulesRespectChunkSize) {
  const auto options = torch::TensorOptions().dtype(/*dtype=*/torch::kInt32);
  for (const int32_t block_size : {16, 64}) {
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens =
        torch::tensor(/*values=*/{0, block_size, 2 * block_size + 1}, options);
    AttentionMetadataBuilder::build_linear_prefill(metadata, block_size);
    EXPECT_TRUE(torch::equal(metadata.batch,
                             torch::tensor(/*values=*/{0, 1, 1}, options)));
    EXPECT_TRUE(torch::equal(metadata.token_block_offset,
                             torch::tensor(/*values=*/{0, 0, 1}, options)));
    EXPECT_TRUE(torch::equal(
        metadata.chunk_indices,
        torch::tensor(/*values=*/{{0, 0}, {1, 0}, {1, 1}}, options)));
  }
}

TEST(AttentionMetadataBuilderTest, HostKvViewKeepsItsLengthsAfterReplacement) {
  ModelParams params = make_params();
  params.attention.host.kv_seq_lens = {3, 5};
  auto metadata = AttentionMetadataBuilder::build(params);
  const torch::Tensor previous_lengths = metadata.kv_lengths_host_tensor();
  params.attention.host.kv_seq_lens = {2, 7, 8};
  metadata = AttentionMetadataBuilder::build(params);
  EXPECT_TRUE(torch::equal(
      previous_lengths,
      torch::tensor(/*values=*/{3, 5}, /*options=*/torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      metadata.kv_lengths_host_tensor(),
      torch::tensor(/*values=*/{2, 7, 8}, /*options=*/torch::kInt32)));
}

TEST(AttentionMetadataBuilderTest, PreservesSharedFullFinalAddresses) {
  ModelParams params = make_params();
  const auto options = torch::TensorOptions().dtype(/*dtype=*/torch::kInt32);
  const torch::Tensor final_pages =
      torch::tensor({{120, 60}, {122, 124}, {126, 60}}, options);
  const torch::Tensor final_slots =
      torch::tensor(/*values=*/{15360, 15875, -1}, options);
  params.attention.device.block_tables =
      torch::tensor({{1, 0}, {2, 3}, {4, 0}}, options);
  params.attention.device.new_cache_slots =
      torch::tensor(/*values=*/{128, 259, 0}, options);
  params.attention.device.shared_full_block_table = final_pages;
  params.attention.device.shared_full_slot_mapping = final_slots;

  for (const auto forward_type : {BatchForwardType::PREFILL,
                                  BatchForwardType::CHUNKED_PREFILL,
                                  BatchForwardType::DECODE}) {
    params.meta.batch_forward_type = forward_type;
    const AttentionMetadata metadata = AttentionMetadataBuilder::build(params);

    EXPECT_EQ(metadata.shared_full_block_table.data_ptr(),
              final_pages.data_ptr());
    EXPECT_EQ(metadata.shared_full_slot_mapping.data_ptr(),
              final_slots.data_ptr());
  }
}

TEST(AttentionMetadataBuilderTest, MaterializesCanonicalInitialStateMask) {
  ModelParams params = make_params();

  AttentionMetadata metadata = AttentionMetadataBuilder::build(params);

  ASSERT_TRUE(metadata.has_initial_states.defined());
  EXPECT_EQ(metadata.has_initial_states.scalar_type(), torch::kBool);
  EXPECT_EQ(metadata.has_initial_states.device(), torch::Device(torch::kCPU));
  EXPECT_TRUE(torch::equal(metadata.has_initial_states,
                           torch::tensor({false, true, false}, torch::kBool)));
}

TEST(AttentionMetadataBuilderTest, DecodeDoesNotMaterializeInitialStateMask) {
  ModelParams params = make_params();
  params.meta.batch_forward_type = BatchForwardType::DECODE;

  AttentionMetadata metadata = AttentionMetadataBuilder::build(params);

  EXPECT_FALSE(metadata.has_initial_states.defined());
}

TEST(AttentionMetadataBuilderTest, IgnoresTransportIdsWithoutLinearStateOps) {
  ModelParams params = make_params();
  params.embedding.linear_state_ids = {-1, -1, -1};
  params.embedding.linear_state_indices =
      torch::tensor({-1, -1, -1}, torch::kInt);
  params.linear_state_validity_mask.clear();

  AttentionMetadata metadata = AttentionMetadataBuilder::build(params);

  EXPECT_FALSE(metadata.has_initial_states.defined());
}

TEST(AttentionMetadataBuilderTest, MaterializesColdMaskForDummyShard) {
  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;

  AttentionMetadata metadata =
      AttentionMetadataBuilder::build(params,
                                      /*args=*/nullptr,
                                      torch::Device(torch::kCPU));

  ASSERT_FALSE(metadata.has_query_tokens());
  EXPECT_EQ(metadata.slot_mapping.item<int32_t>(), -1);
  EXPECT_TRUE(
      torch::equal(metadata.q_seq_lens, torch::tensor({1}, torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(metadata.kv_seq_lens, torch::tensor({1}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(metadata.q_cu_seq_lens,
                           torch::tensor({0, 1}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(metadata.kv_cu_seq_lens,
                           torch::tensor({0, 1}, torch::kInt32)));
  EXPECT_FALSE(metadata.has_initial_states.item<bool>());
}

TEST(AttentionMetadataBuilderTest, SpeculativePaddingHasNoEagerQueries) {
  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.meta.q_max_seq_len = 4;
  params.meta.kv_max_seq_len = 4;
  params.parallel.dp_global_sequence_nums = {1, 0};
  params.attention.host.q_seq_lens = {4};
  params.attention.host.q_cu_seq_lens = {0, 4};
  params.attention.host.kv_seq_lens = {4};
  params.attention.device.q_seq_lens = torch::tensor(
      params.attention.host.q_seq_lens, /*options=*/torch::kInt32);
  params.attention.device.q_cu_seq_lens = torch::tensor(
      params.attention.host.q_cu_seq_lens, /*options=*/torch::kInt32);
  params.attention.device.kv_seq_lens = torch::tensor(
      params.attention.host.kv_seq_lens, /*options=*/torch::kInt32);
  params.attention.device.new_cache_slots =
      torch::tensor(/*data=*/{-1, -1, -1, -1}, /*options=*/torch::kInt32);

  const auto eager = AttentionMetadataBuilder::build(params);
  EXPECT_FALSE(eager.has_query_tokens());

  params.enable_graph = true;
  const auto graph = AttentionMetadataBuilder::build(params);
  EXPECT_TRUE(graph.has_query_tokens());
}

#if defined(USE_MUSA)
TEST(AttentionMetadataBuilderTest, BuildsMusaMetadataWithCommonBuilder) {
  ModelParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 2;
  params.meta.q_max_seq_len = 1;
  params.meta.kv_max_seq_len = 7;
  params.attention.host.q_seq_lens = {1, 1};
  params.attention.host.kv_seq_lens = {3, 7};

  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
  params.attention.device.q_seq_lens = torch::tensor({1, 1}, options);
  params.attention.device.kv_seq_lens = torch::tensor({3, 7}, options);
  params.attention.device.q_cu_seq_lens = torch::arange(/*end=*/3, options);
  params.attention.device.block_tables =
      torch::tensor({{0, -1}, {1, 2}}, options);
  params.attention.device.paged_kv_indptr = torch::tensor({0, 1, 3}, options);
  params.attention.device.paged_kv_indices = torch::tensor({0, 1, 2}, options);
  params.attention.device.paged_kv_last_page_len =
      torch::tensor({3, 7}, options);

  params.attn_metadata = std::make_shared<AttentionMetadata>();
  params.attn_metadata->fa3_metadata.share_fa3_scheduler_metadata = true;
  params.attn_metadata->fa3_metadata.fa3_scheduler_metadata =
      torch::tensor({4, 3, 2, 1}, options);

  AttentionMetadata metadata = AttentionMetadataBuilder::build(params);

  EXPECT_TRUE(torch::equal(metadata.q_cu_seq_lens,
                           torch::tensor({0, 1, 2}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(metadata.kv_cu_seq_lens,
                           torch::tensor({0, 3, 10}, torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(metadata.q_seq_lens, torch::tensor({1, 1}, torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(metadata.kv_seq_lens, torch::tensor({3, 7}, torch::kInt32)));
  EXPECT_EQ(metadata.block_table.scalar_type(), torch::kInt32);
  EXPECT_EQ(metadata.fa3_metadata.paged_kv_indptr_host.device(),
            torch::Device(torch::kCPU));
  EXPECT_EQ(metadata.fa3_metadata.paged_kv_indptr_host.scalar_type(),
            torch::kInt32);
  EXPECT_EQ(metadata.fa3_metadata.paged_kv_indices_host.scalar_type(),
            torch::kInt32);
  EXPECT_EQ(metadata.fa3_metadata.paged_kv_last_page_len_host.scalar_type(),
            torch::kInt32);
  EXPECT_TRUE(metadata.fa3_metadata.share_fa3_scheduler_metadata);
  EXPECT_TRUE(
      torch::equal(metadata.fa3_metadata.fa3_scheduler_metadata,
                   params.attn_metadata->fa3_metadata.fa3_scheduler_metadata));
}
#endif

}  // namespace
}  // namespace xllm::layer
