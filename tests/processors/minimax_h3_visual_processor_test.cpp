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

#include "models/dit/processors/minimax_h3_visual_processor.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace xllm {
namespace {

TEST(MiniMaxH3VisualProcessorTest, TailMatchesResizeThenCenterCrop) {
  const ParallelArgs parallel(/*rank=*/0, /*world_size=*/1, nullptr);
  ModelArgs vae_args;
  vae_args.clip_length(17).token_drop(3).temporal_downsample_factors({1, 2, 2});
  const ModelContext context(parallel,
                             vae_args,
                             QuantArgs{},
                             torch::TensorOptions().device(torch::kCPU));
  MiniMaxH3VisualProcessor processor(context, /*canvas_multiple=*/1);
  constexpr int64_t kHeight = 18;
  constexpr int64_t kWidth = 24;
  for (const auto& [height, width] : std::array<std::array<int64_t, 2>, 4>{
           {{7, 85}, {65, 7}, {73, 97}, {1, 31}}}) {
    const torch::Tensor image = torch::arange(3 * height * width, torch::kLong)
                                    .remainder(251)
                                    .reshape({3, height, width})
                                    .to(torch::kUInt8);
    const double scale =
        std::max(static_cast<double>(kHeight) / static_cast<double>(height),
                 static_cast<double>(kWidth) / static_cast<double>(width));
    const int64_t scaled_height =
        static_cast<int64_t>(std::llround(static_cast<double>(height) * scale));
    const int64_t scaled_width =
        static_cast<int64_t>(std::llround(static_cast<double>(width) * scale));
    const int64_t top = (scaled_height - kHeight) / 2;
    const int64_t left = (scaled_width - kWidth) / 2;
    namespace F = torch::nn::functional;
    const torch::Tensor expected =
        F::interpolate(
            image.to(torch::kFloat32).unsqueeze(0),
            F::InterpolateFuncOptions()
                .size(std::vector<int64_t>{scaled_height, scaled_width})
                .mode(torch::kBilinear)
                .align_corners(false))
            .squeeze(0)
            .slice(1, top, top + kHeight)
            .slice(2, left, left + kWidth)
            .round();
    const torch::Tensor actual = processor->prepare_keyframe_image(
        image, kHeight, kWidth, /*is_follower=*/true);
    EXPECT_EQ(actual.scalar_type(), torch::kUInt8);
    EXPECT_TRUE(actual.is_cpu());
    ASSERT_EQ(actual.sizes(), expected.sizes());
    // The two interpolation kernels can round half-way pixels differently.
    EXPECT_LE((actual.to(torch::kFloat32) - expected).abs().max().item<float>(),
              1.0f)
        << height << " x " << width;
  }
}

}  // namespace
}  // namespace xllm
