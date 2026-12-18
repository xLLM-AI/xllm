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

#include "core/framework/config/load_config.h"

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_bool(enable_vmm_weights,
            false,
            "Whether to enable virtual memory for model weights "
            "with the physical page pool. NPU only.");

DEFINE_bool(enable_rolling_load,
            false,
            "Budget NPU weight memory for a limited number of decoder layers. "
            "Python DiT requires this option to be disabled.");

DEFINE_int32(rolling_load_num_cached_layers,
             2,
             "Number of decoder layer weight slots to keep in HBM when "
             "enable_rolling_load=true.");

namespace xllm {

void LoadConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_vmm_weights);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_rolling_load);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(rolling_load_num_cached_layers);
}

void LoadConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_vmm_weights);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_rolling_load);
  XLLM_CONFIG_ASSIGN_FROM_JSON(rolling_load_num_cached_layers);
}

void LoadConfig::append_config_json(nlohmann::ordered_json& config_json) const {
  const LoadConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_vmm_weights);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_rolling_load);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, rolling_load_num_cached_layers);
}

LoadConfig& LoadConfig::get_instance() {
  static LoadConfig config;
  return config;
}

void LoadConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
}

}  // namespace xllm
