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

#include "core/framework/batch/decode_input_builder.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_params.h"
#include "core/layers/common/attention_metadata.h"
#include "core/runtime/forward_params.h"
#include "core/util/scope_guard.h"
#include "core/util/tensor_helper.h"

namespace xllm {
namespace {

TEST(DecodeBuildBuffersTest, CollapsesOnlyIdenticalRotaryAxes) {
  DecodeBuildBuffers buf;
  buf.out_positions = {1, 2};
  buf.out_mrope_positions_ = {1, 2, 1, 2, 1, 2};
  EXPECT_FALSE(has_distinct_mrope_axes(buf));
  buf.out_mrope_positions_.back() = 3;
  EXPECT_TRUE(has_distinct_mrope_axes(buf));
}

ForwardInput make_forward_input(const torch::Tensor& token_ids,
                                const torch::Tensor& positions,
                                const torch::Tensor& block_tables,
                                const std::vector<int32_t>& kv_seq_lens) {
  ForwardInput input;
  input.input_params.meta.num_sequences =
      static_cast<int32_t>(kv_seq_lens.size());
  input.token_ids_host = token_ids;
  input.positions_host = positions;
  input.input_params.attention.host.block_tables = block_tables;
  input.input_params.attention.host.kv_seq_lens = kv_seq_lens;
  return input;
}

ForwardInput make_multiblock_forward_input(
    const torch::Tensor& token_ids,
    const torch::Tensor& positions,
    const std::vector<torch::Tensor>& multi_block_tables,
    const std::vector<int32_t>& kv_seq_lens) {
  ForwardInput input = make_forward_input(
      token_ids, positions, /*block_tables=*/torch::Tensor(), kv_seq_lens);
  input.input_params.multi_block_tables = multi_block_tables;
  return input;
}

struct TwoRequestDecodeTest : testing::Test {
  ForwardInput input = make_forward_input(
      torch::tensor(/*values=*/{10, 20}, /*options=*/torch::kInt),
      torch::tensor(/*values=*/{4, 8}, /*options=*/torch::kInt),
      torch::tensor(/*values=*/{{0, 1, 2}, {3, 4, 5}},
                    /*options=*/torch::kInt),
      /*kv_seq_lens=*/{5, 9});
};

ForwardInput make_shared_forward_input() {
  ForwardInput input =
      make_forward_input(torch::tensor({10, 20}, torch::kInt),
                         torch::tensor({3, 7}, torch::kInt),
                         torch::tensor({{1, 2, 3}, {4, 5, 6}}, torch::kInt),
                         {4, 8});
  input.input_params.attention.host.shared_full_block_table = torch::tensor(
      {{120, 122, 124}, {180, 182, 184}}, /*options=*/torch::kInt);
  return input;
}

TEST_F(TwoRequestDecodeTest, AppendDecodeRowBuildsSlotsAndKvGeometry) {
  input.positions_host = torch::tensor(
      /*values=*/{{4, 8, -1}, {2, 5, -1}, {3, 6, -1}}, /*options=*/torch::kInt);
  const auto ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  prepare_decode_buffers(buf,
                         ctx,
                         2,
                         /*emit_block_tables=*/true);
  append_decode_token(
      ctx, {.req_id = 0, .token_id = 10, .position_offset = 1}, 4, buf);
  append_decode_request(ctx, /*request_id=*/0, /*block_size=*/4, buf);
  append_decode_token(
      ctx, {.req_id = 1, .token_id = -2, .position_offset = 2}, 4, buf);
  append_decode_request(ctx, /*request_id=*/1, /*block_size=*/4, buf);

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({10, -2}));
  EXPECT_EQ(buf.out_mrope_positions_,
            (std::vector<int32_t>{5, 10, 3, 7, 4, 8}));
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({5, 22}));
  EXPECT_EQ(buf.out_kv_seq_lens, std::vector<int32_t>({6, 11}));
  EXPECT_EQ(buf.out_paged_kv_indptr, std::vector<int32_t>({0, 2, 5}));
  EXPECT_EQ(buf.out_paged_kv_indices, std::vector<int32_t>({0, 1, 3, 4, 5}));
  EXPECT_EQ(buf.out_paged_kv_last_page_len, std::vector<int32_t>({2, 3}));

  ModelParams params;
  build_decode_metadata(params, buf);
  EXPECT_TRUE(params.meta.batch_forward_type.is_decode());
  EXPECT_EQ(params.attention.host.q_cu_seq_lens,
            (std::vector<int32_t>{0, 1, 2}));
}

TEST_F(TwoRequestDecodeTest, PreservesRequestGroupsAndAbsoluteHistory) {
  ModelConfig& model_config = ModelConfig::get_instance();
  const std::string model_impl = model_config.model_impl();
  ScopeGuard restore_model_impl([&] { model_config.model_impl(model_impl); });
  model_config.model_impl("cpp");
  input.token_ids_host.reset();
  input.positions_host =
      torch::tensor(/*values=*/{40, 80}, /*options=*/torch::kInt);
  input.input_params.meta.is_prefilling_.emplace(std::vector<uint8_t>{0, 0});
  const DecodeBatchContext context = make_decode_batch_context(input);

  DecodeBuildBuffers buffers;
  prepare_decode_buffers(buffers,
                         context,
                         3,
                         /*emit_block_tables=*/true,
                         /*emit_token=*/false);
  append_decode_token(context, {.req_id = 0}, /*block_size=*/4, buffers);
  append_decode_request(context, /*request_id=*/0, /*block_size=*/4, buffers);
  append_decode_token(context, {.req_id = 1}, /*block_size=*/4, buffers);
  append_decode_token(context,
                      {.req_id = 1, .position_offset = 1},
                      /*block_size=*/4,
                      buffers);
  append_decode_request(context, /*request_id=*/1, /*block_size=*/4, buffers);
  ModelParams params;
  params.meta.actual_num_sequences = 2;
  build_decode_metadata(params, buffers);
  const std::vector<int32_t> kv_lengths{5, 10};
  const std::vector<int32_t> query_offsets{0, 1, 3};
  EXPECT_EQ(params.attention.host.q_cu_seq_lens, query_offsets);
  EXPECT_EQ(params.attention.host.kv_seq_lens, kv_lengths);
  EXPECT_EQ(params.attention.host.block_tables.size(/*dim=*/0),
            kv_lengths.size());
  ASSERT_TRUE(params.meta.is_prefilling_);
}

TEST_F(TwoRequestDecodeTest,
       NativeInputOmitsExecutionBatchDespitePythonGlobal) {
  ModelConfig& model_config = ModelConfig::get_instance();
  const std::string previous_model_impl = model_config.model_impl();
  ScopeGuard restore_model_impl(
      [&] { model_config.model_impl(previous_model_impl); });
  model_config.model_impl("python");
  DecodeBuildBuffers buffers = expand_decode_inputs(
      input, /*num_decode_tokens_per_req=*/2, /*block_size=*/4);
  ModelParams params;
  build_decode_metadata(params, buffers);
  EXPECT_EQ(params.meta.num_sequences, 2);
  EXPECT_FALSE(params.meta.is_prefilling_);
}

TEST(DecodeInputBuilderTest,
     VerifyRowsPreserveFinalTargetAndLogicalDraftPages) {
  ForwardInput input = make_shared_forward_input();
  DecodeBuildBuffers buffers =
      expand_decode_inputs(input,
                           /*num_decode_tokens_per_req=*/2,
                           /*block_size=*/4);
  EXPECT_EQ(buffers.out_new_cache_slots, (std::vector<int32_t>{7, 8, 23, 24}));

  build_decode_metadata(input.input_params, buffers);
  const torch::Tensor expected_pages = torch::tensor(
      {{120, 122, 124}, {180, 182, 184}}, /*options=*/torch::kInt);
  EXPECT_TRUE(
      torch::equal(input.input_params.attention.host.shared_full_block_table,
                   expected_pages));
  EXPECT_EQ(tensor_to_vector<int32_t>(
                input.input_params.attention.host.shared_full_slot_mapping),
            (std::vector<int32_t>{483, 488, 731, 736}));
}

TEST(DecodeInputBuilderTest, VerifyPaddingNeverWritesFiniteReadPage) {
  ForwardInput input = make_forward_input(torch::tensor({0}, torch::kInt),
                                          torch::tensor({0}, torch::kInt),
                                          torch::tensor({{0, 0}}, torch::kInt),
                                          {1});
  input.input_params.attention.host.shared_full_block_table =
      torch::tensor({{60, 60}}, torch::kInt);
  input.input_params.attention.host.shared_full_slot_mapping =
      torch::tensor({kPadSlotId}, torch::kInt);
  DecodeBuildBuffers buffers = expand_decode_inputs(
      input, /*num_decode_tokens_per_req=*/1, /*block_size=*/4);
  build_decode_metadata(input.input_params, buffers);

  EXPECT_TRUE(
      torch::equal(input.input_params.attention.host.shared_full_block_table,
                   torch::tensor({{60, 60}}, torch::kInt)));
  EXPECT_EQ(tensor_to_vector<int32_t>(
                input.input_params.attention.host.shared_full_slot_mapping),
            std::vector<int32_t>({kPadSlotId}));
}

TEST(DecodeInputBuilderTest, PaddingOverridesSuppressFinalWrites) {
  for (const int32_t padding_slot : {kPaddingBlockId, kPadSlotId}) {
    SCOPED_TRACE(padding_slot);
    ForwardInput input = make_shared_forward_input();
    const DecodeBatchContext context = make_decode_batch_context(input);
    DecodeBuildBuffers buffers;
    prepare_decode_buffers(buffers,
                           context,
                           /*num_tokens=*/1,
                           /*emit_block_tables=*/true);
    append_decode_token(context,
                        {.req_id = 0,
                         .position_offset = -1,
                         .cache_slot_override = padding_slot},
                        /*block_size=*/4,
                        buffers);
    append_decode_request(context, /*request_id=*/0, /*block_size=*/4, buffers);
    build_decode_metadata(input.input_params, buffers);

    EXPECT_EQ(input.input_params.attention.host.new_cache_slots,
              std::vector<int32_t>({padding_slot}));
    EXPECT_EQ(tensor_to_vector<int32_t>(
                  input.input_params.attention.host.shared_full_slot_mapping),
              std::vector<int32_t>({kPadSlotId}));
  }
}

TEST(DecodeInputBuilderTest, DraftSlotsUpdateWithoutRebuildingPageTables) {
  const ForwardInput target = make_shared_forward_input();
  ForwardInput input = make_llm_draft_input(target, /*shared_full_cache=*/true);
  const torch::Tensor original_pages =
      input.input_params.attention.host.shared_full_block_table;
  input.input_params.attention.host.shared_full_slot_mapping =
      torch::tensor({483, 731}, torch::kInt);
  const DecodeBatchContext context = make_decode_batch_context(input);
  DecodeBuildBuffers buffers;
  prepare_decode_buffers(buffers,
                         context,
                         /*num_tokens=*/2,
                         /*emit_block_tables=*/false,
                         /*emit_token=*/false);
  for (int32_t request = 0; request < 2; ++request) {
    append_decode_token(context,
                        {.req_id = request, .position_offset = 1},
                        /*block_size=*/4,
                        buffers);
    append_decode_request(context, request, /*block_size=*/4, buffers);
  }
  update_kv_lengths_and_slots(input.input_params, buffers);

  EXPECT_EQ(input.input_params.attention.host.new_cache_slots,
            std::vector<int32_t>({8, 24}));
  EXPECT_EQ(tensor_to_vector<int32_t>(
                input.input_params.attention.host.shared_full_slot_mapping),
            std::vector<int32_t>({488, 736}));
  EXPECT_EQ(
      input.input_params.attention.host.shared_full_block_table.data_ptr(),
      original_pages.data_ptr());
  EXPECT_TRUE(buffers.out_shared_full_block_tables.empty());
}

TEST(DecodeInputBuilderTest, VlmVerifyRowsPreserveVisionState) {
  ForwardInput input(/*is_multimodal=*/true);
  input.input_params.meta.num_sequences = 2;
  input.token_ids_host = torch::tensor({10, 20}, torch::kInt);
  input.positions_host = torch::tensor({4, 8}, torch::kInt);
  input.input_params.attention.host.block_tables =
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt);
  input.input_params.attention.host.kv_seq_lens = {5, 9};
  const torch::Tensor pixels = torch::tensor({{1.0f, 2.0f}});
  input.input_params.multimodal->mm_data.batch(
      {MMData(MMType::IMAGE, MMDict{{"pixel_values", pixels}})});
  const torch::Tensor deep_stack = torch::tensor({{3.0f, 4.0f}});
  input.input_params.multimodal->deep_stacks = {deep_stack};

  DecodeBuildBuffers buf = expand_decode_inputs(
      input, /*num_decode_tokens_per_req=*/1, /*block_size=*/4);
  build_decode_metadata(input.input_params, buf);

  EXPECT_EQ(input.input_params.attention.host.q_cu_seq_lens,
            (std::vector<int32_t>{0, 1, 2}));
  const auto retained_pixels =
      input.input_params.multimodal->mm_data.get<torch::Tensor>("pixel_values");
  ASSERT_TRUE(retained_pixels.has_value());
  EXPECT_TRUE(torch::equal(*retained_pixels, pixels));
  ASSERT_EQ(input.input_params.multimodal->deep_stacks.size(), 1u);
  EXPECT_EQ(input.input_params.multimodal->deep_stacks.front().data_ptr(),
            deep_stack.data_ptr());
}

TEST(DecodeInputBuilderTest, ReordersAndRepeatsSparseTablesByRequest) {
  const std::vector<torch::Tensor> tables = {
      torch::tensor({{-1, -1}, {11, -1}, {13, 14}}, torch::kInt32),
      torch::full({3, 1}, -1, torch::kInt32),
      torch::tensor({21, 22, 23}, torch::kInt32).view({3, 1}),
      torch::tensor({{30, -1}, {-1, -1}, {32, 33}}, torch::kInt32)};
  const ForwardInput input =
      make_multiblock_forward_input(torch::tensor({10, 20, 30}, torch::kInt32),
                                    torch::tensor({0, 1, 7}, torch::kInt32),
                                    tables,
                                    /*kv_seq_lens=*/{1, 2, 8});
  const DecodeBatchContext context = make_decode_batch_context(input);
  DecodeBuildBuffers buffers;
  prepare_decode_buffers(buffers,
                         context,
                         /*num_tokens=*/4,
                         /*emit_block_tables=*/true);
  for (const int32_t request : {2, 0, 2, 1}) {
    append_decode_token(
        context, {.req_id = request}, /*block_size=*/4, buffers);
    append_decode_request(context, request, /*block_size=*/4, buffers);
  }

  ModelParams decoded;
  build_decode_metadata(decoded, buffers);
  EXPECT_EQ(decoded.attention.host.new_cache_slots,
            (std::vector<int32_t>{59, kPadSlotId, 59, 45}));
  EXPECT_EQ(decoded.attention.host.kv_seq_lens,
            (std::vector<int32_t>{8, 1, 8, 2}));
  ASSERT_EQ(decoded.multi_block_tables.size(), tables.size());
  const auto rows = torch::tensor({2, 0, 2, 1}, torch::kInt64);
  for (size_t slot = 0; slot < tables.size(); ++slot) {
    SCOPED_TRACE(slot);
    EXPECT_TRUE(torch::equal(decoded.multi_block_tables[slot],
                             tables[slot].index_select(/*dim=*/0, rows)));
  }
}

TEST(DecodeInputBuilderTest, VerifySkipsWritesForMissingWindowPages) {
  ForwardInput input = make_multiblock_forward_input(
      torch::tensor({10, 20}, torch::kInt32),
      torch::tensor({3, 7}, torch::kInt32),
      {torch::tensor({{-1, -1}, {13, 14}}, torch::kInt32),
       torch::tensor({21, 22}, torch::kInt32).view({2, 1})},
      /*kv_seq_lens=*/{4, 8});
  const auto original = input.input_params.multi_block_tables;
  DecodeBuildBuffers buffers = expand_decode_inputs(
      input, /*num_decode_tokens_per_req=*/2, /*block_size=*/4);
  build_decode_metadata(input.input_params, buffers);

  EXPECT_EQ(input.input_params.attention.host.new_cache_slots,
            (std::vector<int32_t>{kPadSlotId, kPadSlotId, 59, 52}));
  ASSERT_EQ(input.input_params.multi_block_tables.size(), original.size());
  for (size_t slot = 0; slot < original.size(); ++slot) {
    EXPECT_EQ(input.input_params.multi_block_tables[slot].data_ptr(),
              original[slot].data_ptr());
  }
}

TEST_F(TwoRequestDecodeTest, NonCausalTokensShareFullQueryKvLength) {
  input.input_params.multi_block_tables.emplace_back(
      std::move(input.input_params.attention.host.block_tables));
  input.input_params.attention.host.is_causal = false;
  DecodeBuildBuffers buf = expand_decode_inputs(
      input, /*num_decode_tokens_per_req=*/3, /*block_size=*/4);
  EXPECT_EQ(buf.out_kv_seq_lens, (std::vector<int32_t>{7, 11}));
  EXPECT_EQ(buf.out_positions, std::vector<int32_t>({4, 5, 6, 8, 9, 10}));
  build_decode_metadata(input.input_params, buf);
  EXPECT_EQ(input.input_params.meta.num_sequences, 2);
  EXPECT_TRUE(input.input_params.meta.batch_forward_type.is_decode());
  EXPECT_EQ(input.input_params.attention.host.q_cu_seq_lens,
            (std::vector<int32_t>{0, 3, 6}));
}

TEST(DecodeInputBuilderTest, ResolveTokenWithPositionOffset) {
  std::vector<int64_t> last_step_tokens = {11, -1, 13, -1, -1, -1};
  const Slice<int64_t> last_step_slice = {last_step_tokens.data(),
                                          last_step_tokens.size()};

  const auto [token_id, position_offset] = resolve_token_with_position_offset(
      /*input_token_id=*/-1, last_step_slice, /*last_step_decode_num=*/3);
  EXPECT_EQ(token_id, 13);
  EXPECT_EQ(position_offset, 1);

  const auto [no_accept_token_id, no_accept_position_offset] =
      resolve_token_with_position_offset(
          /*input_token_id=*/-2, last_step_slice, /*last_step_decode_num=*/3);
  EXPECT_EQ(no_accept_token_id, 0);
  EXPECT_EQ(no_accept_position_offset, -1);
}

}  // namespace

}  // namespace xllm
