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
#include <nlohmann/json_fwd.hpp>
#include <string>

#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"

namespace xllm {
class JsonReader;
}  // namespace xllm

namespace xllm_omni {

class DiTKernelConfig final {
 public:
  static DiTKernelConfig& get_instance();

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT KERNEL OPTIONS",
            {"dit_laser_attention_enabled",
             "dit_sparse_attention_enabled",
             "dit_sparse_attention_sparsity",
             "dit_sparse_attention_pool_size",
             "dit_sparse_attention_sparse_start_step",
             "dit_sparse_attention_version",
             "dit_sparse_attention_mask_refresh_steps"}};
  }

  PROPERTY(bool, dit_laser_attention_enabled) = false;
  PROPERTY(bool, dit_sparse_attention_enabled) = false;
  PROPERTY(double, dit_sparse_attention_sparsity) = 0.5;
  PROPERTY(int64_t, dit_sparse_attention_pool_size) = 128;
  PROPERTY(int64_t, dit_sparse_attention_sparse_start_step) = 0;
  PROPERTY(std::string, dit_sparse_attention_version) = "rain_fusion";
  PROPERTY(int64_t, dit_sparse_attention_mask_refresh_steps) = 1;
};

}  // namespace xllm_omni
