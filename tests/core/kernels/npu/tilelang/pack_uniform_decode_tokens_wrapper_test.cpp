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

class TileLangPackUniformDecodeTokensTest : public ::testing::Test {
 protected:
  const torch::Device device_{"npu:0"};
  const torch::TensorOptions i32_ =
      torch::TensorOptions().dtype(torch::kInt32).device(device_);
  const torch::TensorOptions i64_ =
      torch::TensorOptions().dtype(torch::kInt64).device(device_);
};

TEST_F(TileLangPackUniformDecodeTokensTest, PacksSupportedWidthsAndZerosTail) {
  struct TokenPackingCase {
    std::vector<int32_t> base_tokens_;
    std::vector<int64_t> next_tokens_by_step_;
    std::vector<int32_t> expected_;
  };
  const std::vector<TokenPackingCase> test_cases = {
      {/*base_tokens=*/{42, -1, -1, -1},
       /*next_tokens_by_step=*/{1, 2, 3},
       /*expected=*/{42, 1, 2, 3, 0, 0, 0, 0}},
      {/*base_tokens=*/{42, -1, -1, -1, -1},
       /*next_tokens_by_step=*/{1, 2, 3, 4},
       /*expected=*/{42, 1, 2, 3, 4, 0, 0, 0}},
      {/*base_tokens=*/{42, -1, -1, -1, -1, -1},
       /*next_tokens_by_step=*/{1, 2, 3, 4, 5},
       /*expected=*/{42, 1, 2, 3, 4, 5, 0, 0}},
  };

  for (const TokenPackingCase& test_case : test_cases) {
    SCOPED_TRACE(::testing::Message()
                 << "query_width=" << test_case.base_tokens_.size());
    std::vector<torch::Tensor> next_tokens_by_step;
    next_tokens_by_step.reserve(test_case.next_tokens_by_step_.size());
    for (const int64_t token : test_case.next_tokens_by_step_) {
      next_tokens_by_step.emplace_back(torch::tensor({token}, i64_));
    }
    torch::Tensor persistent_tokens = torch::full({8}, -1, i32_);

    pack_uniform_decode_tokens(torch::tensor(test_case.base_tokens_, i32_),
                               next_tokens_by_step,
                               persistent_tokens);

    EXPECT_TRUE(torch::equal(persistent_tokens.cpu(),
                             torch::tensor(test_case.expected_)));
  }
}

TEST_F(TileLangPackUniformDecodeTokensTest, PacksMultipleSequencesRowMajor) {
  const torch::Tensor base_tokens =
      torch::tensor({42, -1, -2, -3, 84, -1, -2, -3}, i32_);
  std::vector<torch::Tensor> next_tokens_by_step = {
      torch::tensor({1, 11}, i64_),
      torch::tensor({2, 12}, i64_),
      torch::tensor({3, 13}, i64_),
  };
  torch::Tensor persistent_tokens = torch::full({8}, -1, i32_);

  pack_uniform_decode_tokens(
      base_tokens, next_tokens_by_step, persistent_tokens);

  EXPECT_TRUE(torch::equal(
      persistent_tokens.cpu(),
      torch::tensor({42, 1, 2, 3, 84, 11, 12, 13}, torch::kInt32)));
}

}  // namespace
}  // namespace xllm::kernel::npu::tilelang
