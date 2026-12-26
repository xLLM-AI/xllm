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

#include "core/kv_cache/layout/kv_cache_layout_policy.h"

#include "core/framework/config/model_config.h"
#include "core/framework/model/model_type.h"
#include "core/platform/platform.h"

namespace xllm {

bool use_flashinfer_head_padding(std::string_view model_impl) {
  return Platform::is_cuda() && ModelConfig::is_python_model_impl(model_impl);
}

bool use_npu_nz_kv_cache_layout(const std::string& model_type,
                                bool enable_prefix_cache) {
  return is_deepseek_v3_family(model_type) && enable_prefix_cache;
}

}  // namespace xllm
