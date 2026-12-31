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

class DiTVaeConfig final {
 public:
  static DiTVaeConfig& get_instance();

  void validate() const;

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT VAE OPTIONS",
            {"dit_vae_decode_dtype",
             "dit_vae_image_size",
             "dit_enable_vae_tiling"}};
  }

  PROPERTY(std::string, dit_vae_decode_dtype) = "fp32";
  PROPERTY(int64_t, dit_vae_image_size) = 1048576;
  PROPERTY(bool, dit_enable_vae_tiling) = false;
};

}  // namespace xllm_omni
