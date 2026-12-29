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
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include "xllm-omni/core/framework/request/dit_request_state.h"
#include "xllm/core/common/options.h"
#include "xllm/core/common/types.h"

namespace xllm_omni {

class DiTRequestParams;
struct DiTModelContext;

struct VideoRequestPolicy {
  const char* module;
  std::string task;
  int32_t fps;
  const char* (*validate)(const DiTGenerationParams&);
  const char* (*validate_references)(size_t, size_t, size_t) = nullptr;
};

using DiTRequestValidator = std::function<const char*(const DiTRequestParams&)>;

class DiTRequestPolicy final {
 public:
  std::optional<int32_t> encoder_tp;
  DiTRequestValidator validator = nullptr;
  std::optional<int32_t> required_batch_size;
  std::optional<VideoRequestPolicy> video_request_policy;
  DiTGenerationParams image_defaults;
  int64_t image_cache_blocks_ = 0;

  const char* validate(const DiTRequestParams& params) const;
};

DiTTensorSources prepare_encoder_input(DiTInputParams& inputs,
                                       const std::string& request_id,
                                       int32_t encoder_root_rank,
                                       bool broadcast);

using DiTModelValidator = void (*)(const DiTModelContext&);

struct DiTModelPolicy {
  bool cache_dit = false;
  bool online_quantization = false;
  bool sparse_attention = false;
  bool sp_communication_overlap = false;
  bool dual_transformer = false;
  bool minimax_h3 = false;
  bool minimax_h3_image = false;
  bool image_vae_options = false;
  bool wan_vae = false;
  int64_t (*image_cache_blocks)(const xllm::Options&) = nullptr;
  DiTModelValidator validate = nullptr;
  const char* (*validate_request)(const DiTRequestParams&) = nullptr;
};

xllm::Status validate_dit_checkpoint(const std::filesystem::path& root,
                                     const std::string& model_id);

// Null when no Python pipeline serves this model type.
const DiTModelPolicy* find_dit_model_policy(const std::string& model_type);

const DiTModelPolicy& resolve_dit_model_policy(const DiTModelContext& context);

void validate_dit_vae_decode_dtype(const DiTModelPolicy* policy,
                                   const std::string& dtype,
                                   bool is_npu);

std::string resolve_dit_model_type(const std::string& checkpoint_model_type,
                                   const std::string& model_id);

DiTRequestPolicy resolve_dit_request_policy(const xllm::Options& options);

}  // namespace xllm_omni
