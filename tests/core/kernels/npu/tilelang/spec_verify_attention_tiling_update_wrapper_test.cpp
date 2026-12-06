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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <vector>

#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

namespace xllm::kernel::npu::tilelang {
namespace {

PagedAttentionTilingLayout atb_v1_layout(int64_t buffer_words = 262144,
                                         uint32_t tiling_key = 0) {
  return {/*buffer_words=*/buffer_words,
          /*header_words=*/44,
          /*row_stride_words=*/17,
          /*max_kv_seq_len_offset=*/22,
          /*kv_split_length_offset=*/23,
          /*kv_split_core_count_offset=*/24,
          /*row_kv_seq_len_offset=*/45,
          /*tiling_key=*/tiling_key};
}

class TileLangSpecVerifyAttentionTilingUpdateTest : public ::testing::Test {
 protected:
  torch::Tensor run_update(
      const std::vector<int32_t>& kv_seq_lens,
      int32_t block_size,
      int32_t max_kv_seq_len,
      uint32_t kv_split_core_count,
      const PagedAttentionTilingLayout& layout = atb_v1_layout()) const {
    torch::Tensor tiling_data = torch::full({layout.buffer_words}, -1, i32_);
    tiling_data[layout.kv_split_core_count_offset] = kv_split_core_count;
    const torch::Tensor kv_seq_lens_tensor = torch::tensor(kv_seq_lens, i32_);
    spec_verify_attention_tiling_update(kv_seq_lens_tensor,
                                        tiling_data,
                                        layout,
                                        block_size,
                                        max_kv_seq_len,
                                        kv_split_core_count);
    return tiling_data.cpu();
  }

  void expect_rows(const torch::Tensor& result,
                   const std::vector<int32_t>& kv_seq_lens,
                   const PagedAttentionTilingLayout& layout) const {
    for (size_t row = 0; row < kv_seq_lens.size(); ++row) {
      const int64_t offset =
          layout.row_kv_seq_len_offset +
          static_cast<int64_t>(row) * layout.row_stride_words;
      EXPECT_EQ(result[offset].item<int32_t>(), kv_seq_lens[row]);
    }
  }

  const torch::Device device_{"npu:0"};
  const torch::TensorOptions i32_ =
      torch::TensorOptions().dtype(torch::kInt32).device(device_);
};

TEST(SpecVerifyGraphUpdateTest, RequiresTokenWidthAndBlockAlignment) {
  EXPECT_TRUE(supports_acl_graph_speculative_verify_replay(
      /*q_len=*/4, /*block_size=*/16));
  EXPECT_FALSE(supports_acl_graph_speculative_verify_replay(
      /*q_len=*/4, /*block_size=*/7));
  EXPECT_FALSE(supports_acl_graph_speculative_verify_replay(
      /*q_len=*/7, /*block_size=*/16));
}

TEST_F(TileLangSpecVerifyAttentionTilingUpdateTest, UpdatesDynamicKvLengths) {
  const std::vector<int32_t> kv_seq_lens = {125, 126, 127, 128, 129, 130, 190};
  const torch::Tensor result = run_update(kv_seq_lens,
                                          /*block_size=*/128,
                                          /*max_kv_seq_len=*/190,
                                          /*kv_split_core_count=*/2);

  EXPECT_EQ(result[22].item<int32_t>(), 190);
  EXPECT_EQ(result[23].item<int32_t>(), 128);
  expect_rows(result, kv_seq_lens, atb_v1_layout());
  EXPECT_EQ(result[21].item<int32_t>(), -1);
  EXPECT_EQ(result[24].item<int32_t>(), 2);
}

TEST_F(TileLangSpecVerifyAttentionTilingUpdateTest,
       SupportsRuntimeKvCacheBlockSizes) {
  struct BlockSizeCase {
    int32_t block_size;
    int32_t expected_split_length;
  };
  const std::vector<BlockSizeCase> test_cases = {
      {7, 98},
      {16, 96},
      {32, 96},
      {48, 96},
      {64, 128},
      {128, 128},
      {256, 256},
  };
  const std::vector<int32_t> kv_seq_lens = {125, 126, 127, 190};

  for (const BlockSizeCase& test_case : test_cases) {
    SCOPED_TRACE(::testing::Message() << "block_size=" << test_case.block_size);
    const torch::Tensor result = run_update(kv_seq_lens,
                                            test_case.block_size,
                                            /*max_kv_seq_len=*/190,
                                            /*kv_split_core_count=*/2);
    EXPECT_EQ(result[22].item<int32_t>(), 190);
    EXPECT_EQ(result[23].item<int32_t>(), test_case.expected_split_length);
  }
}

TEST_F(TileLangSpecVerifyAttentionTilingUpdateTest,
       PreservesTemplateKvCorePartitioning) {
  const torch::Tensor result = run_update({5022, 5023, 5024, 5025},
                                          /*block_size=*/128,
                                          /*max_kv_seq_len=*/5025,
                                          /*kv_split_core_count=*/6);

  EXPECT_EQ(result[22].item<int32_t>(), 5025);
  EXPECT_EQ(result[23].item<int32_t>(), 896);
  EXPECT_EQ(result[24].item<int32_t>(), 6);
}

TEST_F(TileLangSpecVerifyAttentionTilingUpdateTest,
       UpdatesMultipleSequenceRows) {
  const std::vector<int32_t> kv_seq_lens = {
      125, 126, 127, 128, 205, 206, 207, 208};
  const torch::Tensor result = run_update(kv_seq_lens,
                                          /*block_size=*/128,
                                          /*max_kv_seq_len=*/208,
                                          /*kv_split_core_count=*/2);

  EXPECT_EQ(result[22].item<int32_t>(), 208);
  EXPECT_EQ(result[23].item<int32_t>(), 128);
  expect_rows(result, kv_seq_lens, atb_v1_layout());
}

TEST_F(TileLangSpecVerifyAttentionTilingUpdateTest,
       UsesBackendProvidedOffsetsAndRowStride) {
  const PagedAttentionTilingLayout layout{/*buffer_words=*/512,
                                          /*header_words=*/50,
                                          /*row_stride_words=*/19,
                                          /*max_kv_seq_len_offset=*/30,
                                          /*kv_split_length_offset=*/31,
                                          /*kv_split_core_count_offset=*/32,
                                          /*row_kv_seq_len_offset=*/53,
                                          /*tiling_key=*/7};
  const std::vector<int32_t> kv_seq_lens = {301, 302, 303, 350};
  const torch::Tensor result = run_update(kv_seq_lens,
                                          /*block_size=*/48,
                                          /*max_kv_seq_len=*/350,
                                          /*kv_split_core_count=*/2,
                                          layout);

  EXPECT_EQ(result[30].item<int32_t>(), 350);
  EXPECT_EQ(result[31].item<int32_t>(), 192);
  expect_rows(result, kv_seq_lens, layout);
  EXPECT_EQ(result[22].item<int32_t>(), -1);
  EXPECT_EQ(result[45].item<int32_t>(), -1);
}

TEST(PagedAttentionTilingLayoutTest, RejectsUnknownOrTruncatedAtbLayouts) {
  EXPECT_FALSE(parse_custom_paged_attention_tiling_layout({}).has_value());
  EXPECT_FALSE(
      parse_custom_paged_attention_tiling_layout(std::vector<uint32_t>(18, 0))
          .has_value());

  std::vector<uint32_t> words(128, 0);
  words[16] = 9;
  words[17] = 44;
  words[18] = 17;
  const auto layout = parse_custom_paged_attention_tiling_layout(words);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(*layout, atb_v1_layout(/*buffer_words=*/128, /*tiling_key=*/9));
  EXPECT_TRUE(paged_attention_tiling_required_words(*layout, /*num_rows=*/4)
                  .has_value());
  EXPECT_FALSE(paged_attention_tiling_required_words(*layout, /*num_rows=*/6)
                   .has_value());

  words[17] = 50;
  EXPECT_FALSE(parse_custom_paged_attention_tiling_layout(words).has_value());
  words[17] = 44;
  words[18] = 19;
  EXPECT_FALSE(parse_custom_paged_attention_tiling_layout(words).has_value());
}

}  // namespace
}  // namespace xllm::kernel::npu::tilelang
