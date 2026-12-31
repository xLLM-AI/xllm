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

#pragma once

#include <glog/logging.h>
#include <torch/types.h>

#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"

namespace xllm {

class VideoProcessor : public VideoFrameSampler {
 public:
  torch::Tensor sample_frames(const VideoMetadata&) const override {
    return {};
  }

  virtual bool process(const torch::Tensor& origin_video,
                       const VideoMetadata& metadata,
                       MMDataItem& output_item) const = 0;

 protected:
  torch::Tensor select_frames(const torch::Tensor& origin_video,
                              VideoMetadata& metadata) const {
    const bool sampled = metadata.frame_indices.defined();
    if (!sampled) {
      metadata.frame_indices = sample_frames(metadata);
    }
    const int64_t sampled_total_frames = metadata.frame_indices.numel();
    metadata.timestamps.clear();
    metadata.timestamps.reserve(static_cast<size_t>(sampled_total_frames));
    const double fps_for_ts = (metadata.fps > 0.0) ? metadata.fps : 24.0;
    const auto* indices = metadata.frame_indices.data_ptr<int64_t>();
    for (int64_t i = 0; i < sampled_total_frames; ++i) {
      metadata.timestamps.push_back(static_cast<double>(indices[i]) /
                                    fps_for_ts);
    }

    if (metadata.total_num_frames > 0 && metadata.fps > 0.0) {
      metadata.sampled_fps = static_cast<double>(sampled_total_frames) /
                             metadata.total_num_frames * metadata.fps;
    } else {
      metadata.sampled_fps = fps_for_ts;
    }

    return sampled
               ? origin_video
               : origin_video.index_select(/*dim=*/0, metadata.frame_indices);
  }
};

class VideoNoneProcessor final : public VideoProcessor {
 public:
  VideoNoneProcessor() = default;
  explicit VideoNoneProcessor(const ModelArgs&) {}

  bool process(const torch::Tensor& origin_video,
               const VideoMetadata& metadata,
               MMDataItem& output_item) const override {
    LOG(ERROR) << "Video processor is not configured.";
    return false;
  }
};

}  // namespace xllm
