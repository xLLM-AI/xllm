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

#include <nlohmann/json_fwd.hpp>
#include <string>

#include "xllm-omni/core/framework/config/cache_dit_config.h"
#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"

namespace xllm {
class JsonReader;
}  // namespace xllm

namespace xllm_omni {

class CacheDiTOptions final {
 public:
  static CacheDiTOptions& get_instance();

  void load_params();

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT CACHE OPTIONS", {"enable_cache_dit", "cache_dit_config"}};
  }

  PROPERTY(bool, enable_cache_dit) = false;
  PROPERTY(std::string, cache_dit_config);
  PROPERTY(CacheDiTConfig, cache_dit_params);
};

}  // namespace xllm_omni
