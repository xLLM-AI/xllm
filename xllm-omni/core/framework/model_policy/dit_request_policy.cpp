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

#include "xllm-omni/core/framework/model_policy/dit_request_policy.h"

#include "xllm-omni/core/framework/request/dit_request_params.h"

namespace xllm_omni {

const char* DiTRequestPolicy::validate(const DiTRequestParams& params) const {
  const auto& generation = params.generation_params;
  if (params.request_kind == DiTRequestKind::kImage &&
      generation.enable_cache_dit) {
    if (image_cache_blocks_ == 0) {
      return "Image Cache-DiT requires a supported service with "
             "--enable_cache_dit=true";
    }
    const auto& cache = generation.cache_dit_params;
    if (static_cast<int64_t>(cache.fn_compute_blocks) +
            cache.bn_compute_blocks >
        image_cache_blocks_) {
      return "Cache-DiT Fn + Bn exceeds the transformer block count";
    }
  }
  return validator_ ? validator_(params) : nullptr;
}

}  // namespace xllm_omni
