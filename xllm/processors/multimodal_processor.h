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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/framework/tokenizer/tokenizer_args.h"

namespace xllm {
class ModelArgs;
class Tokenizer;
class MMInput;
class MMData;
class VideoFrameSampler;

class MultimodalProcessorBase {
 public:
  virtual ~MultimodalProcessorBase() = default;

  // Text-only models also use this pipeline when served by LLMMaster.
  virtual bool supports_multimodal() const { return true; }
  virtual const VideoFrameSampler* video_frame_sampler() const {
    return nullptr;
  }
  virtual bool process_prompt(std::string& prompt,
                              MMData& mm_data,
                              std::vector<int32_t>& token_ids,
                              bool add_special_tokens = true) = 0;
  // Results retain input indices; a rejected prompt does not discard or retry
  // the other inputs. Each item follows the same processing as process_prompt.
  virtual std::vector<bool> process_prompts(
      std::vector<std::string>& prompts,
      std::vector<MMData>& mm_data,
      std::vector<std::vector<int32_t>>& token_ids,
      bool add_special_tokens = true);
  // Supplied tokens are authoritative; only model padding and multimodal
  // span preparation are applied, without running the tokenizer again.
  virtual bool process_prompt_tokens(MMData& mm_data,
                                     std::vector<int32_t>& token_ids) = 0;
  virtual bool process_multimodal(const MMInput& inputs,
                                  MMData& data) const = 0;
};

std::unique_ptr<MultimodalProcessorBase> create_multimodal_processor(
    const std::string& model_path,
    const ModelArgs& model_args,
    std::shared_ptr<Tokenizer> tokenizer,
    int64_t max_cache_items,
    const TokenizerArgs& tokenizer_args,
    // Nonpositive lengths disable left padding.
    int32_t max_sequence_length = 0,
    const std::string& extension_impl = {},
    const std::string& model_impl = {});

}  // namespace xllm
