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
#include "processors/multimodal_processor_pipeline.h"
#include "processors/prompt_processor.h"

namespace xllm {

class DeepseekV41ImageProcessor final : public ImageProcessor {
 public:
  explicit DeepseekV41ImageProcessor(const ModelArgs& args);

  bool process(const std::vector<torch::Tensor>& images,
               std::vector<MMDataItem>& output_items) const override;

 private:
  int64_t patch_size_;
  int64_t merge_size_;
  int64_t min_pixels_;
  int64_t max_tokens_;
};

class DeepseekV41PromptProcessor final : public PromptProcessor {
 public:
  explicit DeepseekV41PromptProcessor(const ModelArgs& args);

  bool process(std::string& prompt, const MMData& mm_data) override;
  bool find_mm_spans(const std::vector<int32_t>& token_ids,
                     MMData& mm_data) override;

 private:
  int32_t image_token_id_;
};

using DeepseekV41MultimodalProcessor =
    MultimodalProcessor<DeepseekV41PromptProcessor, DeepseekV41ImageProcessor>;

}  // namespace xllm
