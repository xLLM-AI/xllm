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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "xllm-omni/core/framework/request/dit_request_state.h"

namespace xllm_omni {

class DiTRequestParams;

struct VideoRequestPolicy {
  const char* module;
  std::string task;
  int32_t fps;
  const char* (*validate)(const DiTGenerationParams&);
  const char* (*validate_references)(size_t, size_t, size_t) = nullptr;
};

class DiTRequestPolicy final {
 public:
  using Validator = std::function<const char*(const DiTRequestParams&)>;

  DiTRequestPolicy() = default;
  // Python pipelines serve one request per batch.
  explicit DiTRequestPolicy(Validator validator, int64_t image_cache_blocks = 0)
      : required_batch_size(1),
        validator_(std::move(validator)),
        image_cache_blocks_(image_cache_blocks) {}

  const char* validate(const DiTRequestParams& params) const;

  std::optional<int32_t> encoder_tp;
  std::optional<int32_t> required_batch_size;
  std::optional<VideoRequestPolicy> video_request_policy;
  DiTGenerationParams image_defaults;

 private:
  Validator validator_;
  int64_t image_cache_blocks_ = 0;
};

}  // namespace xllm_omni
