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

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "processors/image_processor.h"
#include "processors/qwen3_vl_prompt_processor.h"
#include "processors/video_processor.h"

namespace xllm {

class MiniMaxM3PromptProcessor final : public PromptProcessor {
 public:
  explicit MiniMaxM3PromptProcessor(const ModelArgs& args)
      : spans_(args), merge_size_(args.mm_image_merge_size()) {}

  bool process(std::string& prompt, const MMData& mm_data) override;

  bool find_mm_spans(const std::vector<int32_t>& token_ids,
                     MMData& mm_data) override {
    // Both models use one delimited span per image or temporal patch.
    return spans_.find_mm_spans(token_ids, mm_data);
  }

 private:
  Qwen3VLPromptProcessor spans_;
  int32_t merge_size_;
};

class MiniMaxM3ImageProcessor final : public ImageProcessor {
 public:
  explicit MiniMaxM3ImageProcessor(const ModelArgs& args);
  MiniMaxM3ImageProcessor(const ModelArgs&, std::string model_path);
  bool process(const std::vector<torch::Tensor>& images,
               std::vector<MMDataItem>& output_items) const override;

 private:
  std::string model_path_;
};

class MiniMaxM3VideoProcessor final : public VideoProcessor {
 public:
  explicit MiniMaxM3VideoProcessor(const ModelArgs&) {}
  bool process(const torch::Tensor& video,
               const VideoMetadata& metadata,
               MMDataItem& output_item) const override;
};

}  // namespace xllm
