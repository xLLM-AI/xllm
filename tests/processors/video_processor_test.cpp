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

#include "core/framework/multimodal/mm_codec.h"
#include "processors/glm4v_video_processor.h"
#include "processors/kimi25_image_processor.h"
#include "processors/qwen2_vl_video_processor.h"
#include "processors/qwen3_vl_video_processor.h"

namespace xllm {
namespace {

TEST(VideoFrameSamplerTest, QwenModelsKeepDistinctTemporalRounding) {
  ModelArgs args;
  args.mm_image_temporal_patch_size(2);
  VideoMetadata metadata;
  metadata.total_num_frames = 25;
  metadata.fps = 10.0;

  const Qwen2VLVideoProcessor qwen2(args);
  const Qwen3VLVideoProcessor qwen3(args);
  EXPECT_TRUE(qwen2.sample_frames(metadata).equal(
      torch::tensor({0, 6, 12, 18}, torch::kLong)));
  EXPECT_TRUE(qwen3.sample_frames(metadata).equal(
      torch::tensor({0, 6, 12, 18, 24}, torch::kLong)));
}

TEST(VideoFrameSamplerTest, EmptyGlmSelectionLeavesShortVideoIntact) {
  ModelArgs args;
  args.mm_video_temporal_patch_size(2);
  const Glm4VVideoProcessor processor(args);
  const auto frames = torch::zeros({1, 3, 64, 64}, torch::kUInt8);
  std::string video;
  ASSERT_TRUE(FFmpegVideoEncoder().encode(frames, /*fps=*/30, "avi", video));

  torch::Tensor decoded;
  VideoMetadata metadata;
  ASSERT_TRUE(FFmpegVideoDecoder(&processor).decode(video, decoded, metadata));
  ASSERT_TRUE(decoded.defined());
  EXPECT_EQ(decoded.size(0), 1);
  EXPECT_FALSE(metadata.frame_indices.defined());
}

template <typename Processor>
class VideoProcessorTest : public ::testing::Test {};

using VideoProcessors = ::testing::Types<Qwen2VLVideoProcessor,
                                         Qwen3VLVideoProcessor,
                                         Glm4VVideoProcessor,
                                         KimiK25VideoProcessor>;
TYPED_TEST_SUITE(VideoProcessorTest, VideoProcessors);

TYPED_TEST(VideoProcessorTest, SampledDecodeMatchesFullVideoProcessing) {
  ModelArgs args;
  args.mm_image_normalize_mean({0.5, 0.5, 0.5})
      .mm_image_normalize_std({0.5, 0.5, 0.5})
      .mm_image_patch_size(16)
      .mm_image_temporal_patch_size(2)
      .mm_image_merge_size(2)
      .mm_video_normalize_mean({0.5, 0.5, 0.5})
      .mm_video_normalize_std({0.5, 0.5, 0.5})
      .mm_video_patch_size(16)
      .mm_video_temporal_patch_size(2)
      .mm_video_merge_size(2)
      .mm_video_shortest_edge(3136)
      .mm_video_longest_edge(12845056);
  const TypeParam processor(args);
  // Kimi splits the six sampled frames into a full and a partial chunk.
  const auto frames = torch::arange(36, torch::kUInt8)
                          .reshape({36, 1, 1, 1})
                          .expand({36, 3, 64, 64}) *
                      7;
  std::string video;
  ASSERT_TRUE(FFmpegVideoEncoder().encode(frames, /*fps=*/12, "avi", video));

  torch::Tensor full, sampled;
  VideoMetadata source, metadata;
  ASSERT_TRUE(FFmpegVideoDecoder().decode(video, full, source));
  ASSERT_TRUE(FFmpegVideoDecoder(&processor).decode(video, sampled, metadata));
  ASSERT_TRUE(metadata.frame_indices.defined());
  EXPECT_LT(sampled.size(0), full.size(0));
  EXPECT_TRUE(
      sampled.equal(full.index_select(/*dim=*/0, metadata.frame_indices)));

  MMDataItem expected(MMType::VIDEO);
  MMDataItem actual(MMType::VIDEO);
  ASSERT_TRUE(processor.process(full, source, expected));
  ASSERT_TRUE(processor.process(sampled, metadata, actual));
  EXPECT_EQ(actual.data().size(), expected.data().size());
  for (const auto& [key, value] : expected.data()) {
    const auto tensor = actual.get<torch::Tensor>(key);
    ASSERT_TRUE(tensor.has_value()) << key;
    EXPECT_TRUE(tensor->equal(std::get<torch::Tensor>(value))) << key;
  }
  const auto reference = expected.get_metadata<VideoMetadata>();
  const auto result = actual.get_metadata<VideoMetadata>();
  ASSERT_TRUE(reference.has_value());
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->timestamps, reference->timestamps);
  EXPECT_DOUBLE_EQ(result->sampled_fps, reference->sampled_fps);
  ASSERT_EQ(result->frame_indices.defined(),
            reference->frame_indices.defined());
  if (reference->frame_indices.defined()) {
    EXPECT_TRUE(result->frame_indices.equal(reference->frame_indices));
  }
}

}  // namespace
}  // namespace xllm
