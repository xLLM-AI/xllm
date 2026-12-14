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

#include "processors/minimax_m3_processor.h"

#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <cstdio>
#include <string_view>
#include <utility>

#include "core/framework/config/model_config.h"
#include "processors/python_image_processor.h"
#include "processors/vision_token_scanner.h"

namespace py = pybind11;

namespace xllm {

std::optional<MiniMaxM3PromptProcessor::VisualGrid>
MiniMaxM3PromptProcessor::visual_grid(const MMDataItem& item) const {
  const bool video = item.type() == MMType::VIDEO;
  const auto grid =
      item.get<torch::Tensor>(video ? "video_grid_thw" : "image_grid_thw");
  if (!grid || grid->numel() != 3 ||
      !torch::isIntegralType(grid->scalar_type(), /*includeBool=*/false)) {
    return std::nullopt;
  }
  const auto thw = grid->reshape({3});
  const int64_t frames = thw[0].item<int64_t>();
  const int64_t height = thw[1].item<int64_t>();
  const int64_t width = thw[2].item<int64_t>();
  if (frames <= 0 || (!video && frames != 1) || height <= 0 || width <= 0 ||
      height % merge_size_ != 0 || width % merge_size_ != 0 ||
      height / merge_size_ > max_positions_ / frames / (width / merge_size_)) {
    return std::nullopt;
  }
  return VisualGrid{frames, (height / merge_size_) * (width / merge_size_)};
}

bool MiniMaxM3PromptProcessor::process(std::string& prompt,
                                       const MMData& mm_data) {
  if (mm_data.empty()) {
    return true;
  }
  if (!mm_data.hold<MMItemVec>() || merge_size_ <= 0) {
    return false;
  }
  constexpr std::string_view kImage = "]<]image[>[";
  constexpr std::string_view kVideo = "]<]video[>[";
  VisionTokenScanner scanner(prompt, kImage, kVideo);
  using TokenType = VisionTokenScanner::TokenType;
  std::string expanded;
  size_t begin = 0;
  for (const auto& item : mm_data.items<MMItemVec>()) {
    const auto [type, pos] = scanner.find_next(begin);
    const bool video = type == TokenType::VIDEO;
    if (pos == std::string::npos ||
        item.type() != (video ? MMType::VIDEO : MMType::IMAGE)) {
      return false;
    }
    const auto grid = visual_grid(item);
    if (!grid) {
      return false;
    }
    const auto [frames, tokens] = *grid;
    const auto metadata = item.get_metadata<VideoMetadata>();
    if (video && (!metadata ||
                  metadata->timestamps.size() != static_cast<size_t>(frames))) {
      return false;
    }
    const auto token = video ? kVideo : kImage;
    expanded.append(prompt, begin, pos - begin);
    for (int64_t frame = 0; frame < frames; ++frame) {
      if (video) {
        char stamp[64];
        std::snprintf(stamp,
                      sizeof(stamp),
                      "]<]%.1f seconds[>[",
                      metadata->timestamps[frame]);
        expanded.append(stamp);
      }
      expanded.append("]<]start of image[>[");
      for (int64_t i = 0; i < tokens; ++i) {
        expanded.append(token);
      }
      expanded.append("]<]end of image[>[");
    }
    begin = pos + token.size();
  }
  if (scanner.find_next(begin).first != TokenType::INVALID) {
    return false;
  }
  expanded.append(prompt, begin);
  prompt = std::move(expanded);
  return true;
}

bool MiniMaxM3PromptProcessor::find_mm_spans(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) {
  if (mm_data.empty()) {
    return true;
  }
  // Pretokenized requests bypass process(). Both models use one delimited
  // span per image or temporal patch.
  if (merge_size_ <= 0 || !mm_data.hold<MMItemVec>()) {
    return false;
  }
  for (const auto& item : mm_data.items<MMItemVec>()) {
    const auto embedding =
        item.get<torch::Tensor>(get_embedding_key(item.type()));
    if (!embedding) {
      continue;
    }
    const auto grid = visual_grid(item);
    if (!grid || embedding->dim() != 2 ||
        embedding->size(0) != grid->frames * grid->tokens_per_frame ||
        embedding->size(1) != hidden_size_) {
      return false;
    }
  }
  return spans_.find_mm_spans(token_ids, mm_data);
}

MiniMaxM3ImageProcessor::MiniMaxM3ImageProcessor(const ModelArgs& args)
    : MiniMaxM3ImageProcessor(args, ModelConfig::get_instance().model()) {}

MiniMaxM3ImageProcessor::MiniMaxM3ImageProcessor(const ModelArgs&,
                                                 std::string model_path)
    : model_path_(std::move(model_path)) {
  initialize_python_image_processor(model_path_);
}

bool MiniMaxM3ImageProcessor::process(
    const std::vector<torch::Tensor>& images,
    std::vector<MMDataItem>& output_items) const {
  // A different resize policy would change the number of visual tokens.
  return process_python_images(model_path_, images, output_items);
}

bool MiniMaxM3VideoProcessor::process(const torch::Tensor& video,
                                      const VideoMetadata& metadata,
                                      MMDataItem& output_item) const {
  if (video.dim() != 4 || video.size(0) == 0 || metadata.fps <= 0.0) {
    return false;
  }
  py::gil_scoped_acquire gil;
  try {
    auto mm = py::module_::import("xllm.python.models.minimax_m3_vl");
    py::tuple result =
        mm.attr("preprocess_minimax_m3_video")(video, metadata.fps);
    VideoMetadata sampled = metadata;
    sampled.timestamps = result[2].cast<std::vector<double>>();
    output_item = MMDataItem(
        MMType::VIDEO,
        MMDict{{"pixel_values_videos", result[0].cast<torch::Tensor>()},
               {"video_grid_thw", result[1].cast<torch::Tensor>()}},
        std::move(sampled));
    return true;
  } catch (const py::error_already_set& e) {
    LOG(ERROR) << "MiniMax-M3 video preprocessing failed: " << e.what();
    return false;
  }
}

}  // namespace xllm
