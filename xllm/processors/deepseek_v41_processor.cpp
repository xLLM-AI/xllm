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

#include "processors/deepseek_v41_processor.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/framework/chat_template/deepseek_v41_chat_template.h"
#include "processors/transforms.h"

namespace xllm {
namespace {

struct PatchGrid {
  int64_t height;
  int64_t width;
};

int64_t span_length(PatchGrid grid, int64_t merge) {
  const int64_t rows = (grid.height + merge - 1) / merge;
  const int64_t cols = (grid.width + merge - 1) / merge;
  // The aligner inserts one newline after every row plus start and end.
  return rows * (cols + 1) + 2;
}

PatchGrid image_grid(int64_t height,
                     int64_t width,
                     int64_t patch,
                     int64_t merge,
                     int64_t min_pixels,
                     int64_t max_tokens) {
  if (height * width < min_pixels) {
    const double scale =
        std::sqrt(static_cast<double>(min_pixels) / (height * width));
    height = static_cast<int64_t>(height * scale);
    width = static_cast<int64_t>(width * scale);
  }
  const PatchGrid grid{(height + patch - 1) / patch,
                       (width + patch - 1) / patch};
  if (span_length(grid, merge) <= max_tokens) {
    return grid;
  }

  // Solve rows * (cols + 1) = budget - 2 at the original aspect ratio,
  // then round down to a whole patch grid that fits both axes.
  const double ratio = static_cast<double>(height) / width;
  const double cols = std::sqrt((max_tokens - 2) / ratio + 0.25) - 0.5;
  const double rows = cols * ratio;
  if (cols < 1) {
    return {(max_tokens - 2) / 2 * merge, merge};
  }
  if (rows < 1) {
    return {merge, (max_tokens - 3) * merge};
  }
  const int64_t cell = patch * merge;
  const double scale = std::min(std::floor(cols) * cell / width,
                                std::floor(rows) * cell / height);
  return {static_cast<int64_t>(std::floor(height * scale / patch)),
          static_cast<int64_t>(std::floor(width * scale / patch))};
}

torch::Tensor resize_and_pad(const torch::Tensor& image,
                             int64_t height,
                             int64_t width) {
  const int64_t src_h = image.size(1);
  const int64_t src_w = image.size(2);
  if (src_h == height && src_w == width) {
    return image;
  }

  // Match ImageOps.pad's nearest-even rounding of both size and centering.
  int64_t h = height;
  int64_t w = width;
  if (src_w * height > src_h * width) {
    h = static_cast<int64_t>(
        std::nearbyint(static_cast<double>(src_h) / src_w * width));
  } else {
    w = static_cast<int64_t>(
        std::nearbyint(static_cast<double>(src_w) / src_h * height));
  }
  if (h == 0 || w == 0) {
    return torch::full({3, height, width}, 127, image.options());
  }
  const torch::Tensor resized =
      transforms::resize(image, {h, w}, /*resample=*/3, /*antialias=*/true);
  if (h == height && w == width) {
    return resized;
  }
  const int64_t top = static_cast<int64_t>(std::nearbyint((height - h) * 0.5));
  const int64_t left = static_cast<int64_t>(std::nearbyint((width - w) * 0.5));
  torch::Tensor padded = torch::full({3, height, width}, 127, image.options());
  padded.narrow(1, top, h).narrow(2, left, w).copy_(resized);
  return padded;
}

}  // namespace

DeepseekV41ImageProcessor::DeepseekV41ImageProcessor(const ModelArgs& args)
    : patch_size_(args.mm_image_patch_size()),
      merge_size_(args.mm_image_merge_size()),
      min_pixels_(args.mm_image_min_pixels()),
      max_tokens_(args.mm_image_max_tokens()) {
  CHECK_GT(patch_size_, 0);
  CHECK_GT(merge_size_, 0);
  CHECK_GE(max_tokens_, 4);
}

bool DeepseekV41ImageProcessor::process(
    const std::vector<torch::Tensor>& images,
    std::vector<MMDataItem>& output_items) const {
  output_items.clear();
  output_items.reserve(images.size());
  for (const torch::Tensor& image : images) {
    const PatchGrid grid = image_grid(image.size(1),
                                      image.size(2),
                                      patch_size_,
                                      merge_size_,
                                      min_pixels_,
                                      max_tokens_);
    const int64_t length = span_length(grid, merge_size_);
    if (grid.height <= 0 || grid.width <= 0 || length > max_tokens_) {
      LOG(ERROR) << "Invalid DeepSeek-V4.1 patch grid " << grid.height << "x"
                 << grid.width;
      return false;
    }
    const torch::Tensor resized = resize_and_pad(
        image, grid.height * patch_size_, grid.width * patch_size_);
    torch::Tensor patches =
        resized.to(torch::kFloat32)
            .div_(255.0)
            .sub_(0.5)
            .div_(0.5)
            .to(torch::kBFloat16)
            .reshape({3, grid.height, patch_size_, grid.width, patch_size_})
            .permute({1, 3, 0, 2, 4})
            .contiguous()
            .view({grid.height * grid.width, 3, patch_size_, patch_size_});
    torch::Tensor thw =
        torch::tensor({int64_t{1}, grid.height, grid.width}, torch::kInt64)
            .unsqueeze(0);
    auto& item = output_items.emplace_back(
        MMType::IMAGE,
        MMDict{{"pixel_values", patches}, {"image_grid_thw", thw}});
    item.mutable_state().mutable_mm_token_num() = static_cast<int32_t>(length);
  }
  return true;
}

DeepseekV41PromptProcessor::DeepseekV41PromptProcessor(const ModelArgs& args)
    : image_token_id_(args.image_token_id()) {
  CHECK_GT(image_token_id_, 0);
}

bool DeepseekV41PromptProcessor::process(std::string& prompt,
                                         const MMData& mm_data) {
  if (mm_data.empty()) {
    return prompt.find(kDeepseekImagePlaceholder) == std::string::npos;
  }
  const auto& items = mm_data.items<MMItemVec>();
  size_t size = prompt.size();
  for (const auto& item : items) {
    const int32_t length = item.state().mm_token_num();
    if (item.type() != MMType::IMAGE || length <= 0) {
      return false;
    }
    size += (length - 1) * kDeepseekImagePlaceholder.size();
  }
  std::string expanded;
  expanded.reserve(size);
  size_t begin = 0;
  for (const auto& item : items) {
    const size_t pos = prompt.find(kDeepseekImagePlaceholder, begin);
    if (pos == std::string::npos) {
      return false;
    }
    expanded.append(prompt, begin, pos - begin);
    for (int32_t i = 0; i < item.state().mm_token_num(); ++i) {
      expanded.append(kDeepseekImagePlaceholder);
    }
    begin = pos + kDeepseekImagePlaceholder.size();
  }
  if (prompt.find(kDeepseekImagePlaceholder, begin) != std::string::npos) {
    return false;
  }
  expanded.append(prompt, begin);
  prompt = std::move(expanded);
  return true;
}

bool DeepseekV41PromptProcessor::find_mm_spans(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) {
  auto begin = token_ids.begin();
  for (auto& item : mm_data.items<MMItemVec>()) {
    auto& state = item.mutable_state();
    const int32_t length = state.mm_token_num();
    const auto pos = std::find(begin, token_ids.end(), image_token_id_);
    // Adjacent images may have no intervening text. Partition the run by
    // per-item grid length so each span keeps its own image cache key.
    if (token_ids.end() - pos < length ||
        !std::all_of(
            pos,
            pos + length,
            [this](int32_t id) { return id == image_token_id_; })) {
      return false;
    }
    state.mutable_token_pos() = {static_cast<int32_t>(pos - token_ids.begin()),
                                 length};
    state.mutable_mm_token_mask() = torch::ones({length}, torch::kBool);
    begin = pos + length;
  }
  return std::find(begin, token_ids.end(), image_token_id_) == token_ids.end();
}

}  // namespace xllm
