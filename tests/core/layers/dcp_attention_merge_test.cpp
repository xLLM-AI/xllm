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

#include "layers/common/dcp_attention_merge.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <limits>

namespace xllm::layer {
namespace {

TEST(DcpAttentionMergeTest, WeightsPartialOutputsByNaturalLogLse) {
  torch::Tensor partial_outputs =
      torch::tensor(/*data=*/{2.0f, 4.0f, 6.0f, 8.0f})
          .reshape(/*shape=*/{2, 1, 1, 2});
  torch::Tensor partial_lse =
      torch::tensor(/*data=*/{std::log(/*x=*/2.0f), std::log(/*x=*/6.0f)})
          .reshape(/*shape=*/{2, 1, 1, 1});

  const auto output = merge_dcp_attention_shards(partial_outputs, partial_lse);

  EXPECT_TRUE(torch::allclose(
      output,
      torch::tensor(/*data=*/{5.0f, 7.0f}).reshape(/*shape=*/{1, 1, 2})));
}

TEST(DcpAttentionMergeTest, IgnoresNonFiniteShards) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const auto partial_outputs =
      torch::tensor(/*data=*/{nan, nan, inf, -inf, nan, 0.0f, 3.0f, 9.0f})
          .reshape(/*shape=*/{4, 1, 1, 2});
  const auto partial_lse = torch::tensor(/*data=*/{nan, inf, -inf, 1000.0f})
                               .reshape(/*shape=*/{4, 1, 1, 1});

  const auto output = merge_dcp_attention_shards(partial_outputs, partial_lse);
  EXPECT_TRUE(torch::equal(
      output,
      torch::tensor(/*data=*/{3.0f, 9.0f}).reshape(/*shape=*/{1, 1, 2})));
}

TEST(DcpAttentionMergeTest, ReturnsZeroWhenAllShardsEmpty) {
  const float negative_infinity = -std::numeric_limits<float>::infinity();
  torch::Tensor partial_outputs = torch::ones(/*size=*/{2, 1, 2, 3});
  torch::Tensor partial_lse =
      torch::full(/*size=*/{2, 1, 2, 1}, negative_infinity);

  const auto output = merge_dcp_attention_shards(partial_outputs, partial_lse);

  EXPECT_TRUE(torch::equal(output, torch::zeros(/*size=*/{1, 2, 3})));
}

}  // namespace
}  // namespace xllm::layer
