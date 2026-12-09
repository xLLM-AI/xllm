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

TEST(PagedAttentionTilingLayoutTest, RejectsUnrecognizedLayouts) {
  std::vector<uint32_t> words(128, 0);
  words[17] = 44;
  words[18] = 17;
  const auto layout = parse_custom_paged_attention_tiling_layout(words);
  ASSERT_TRUE(layout.has_value());
  EXPECT_TRUE(paged_attention_tiling_required_words(*layout, /*num_rows=*/4)
                  .has_value());
  EXPECT_FALSE(paged_attention_tiling_required_words(*layout, /*num_rows=*/6)
                   .has_value());

  words[18] = 19;
  EXPECT_FALSE(parse_custom_paged_attention_tiling_layout(words).has_value());
}

TEST(TileLangDecodePagedAttentionTilingUpdateTest, UpdatesRequestsForReplay) {
  const auto options = torch::TensorOptions()
                           .dtype(/*dtype=*/torch::kInt32)
                           .device(torch::Device(/*device_string=*/"npu:0"));
  std::vector<uint32_t> words(128, 0);
  words[17] = 44;
  words[18] = 17;
  const auto layout = parse_custom_paged_attention_tiling_layout(words);
  ASSERT_TRUE(layout.has_value());
  torch::Tensor tiling = torch::zeros({layout->buffer_words}, options);
  tiling[layout->mask_capacity_word_idx_].fill_(/*value=*/384);
  for (const std::vector<int32_t>& lengths :
       {std::vector<int32_t>{8, 12}, std::vector<int32_t>{129, 257}}) {
    decode_paged_attention_tiling_update(
        torch::tensor(lengths, options), tiling, *layout, lengths.back());
    const torch::Tensor result = tiling.cpu();
    EXPECT_EQ(result[layout->max_kv_seq_len_offset].item<int32_t>(),
              lengths.back());
    EXPECT_EQ(result[layout->row_kv_seq_len_offset].item<int32_t>(),
              lengths[0]);
    EXPECT_EQ(result[layout->row_kv_seq_len_offset + layout->row_stride_words]
                  .item<int32_t>(),
              lengths[1]);
    EXPECT_EQ(result[layout->request_mask_word_idx_].item<int32_t>(),
              384 - lengths[0]);
    EXPECT_EQ(result[layout->request_mask_word_idx_ + layout->row_stride_words]
                  .item<int32_t>(),
              384 - lengths[1]);
  }
}

}  // namespace
}  // namespace xllm::kernel::npu::tilelang
