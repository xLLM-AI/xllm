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

#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"

namespace xllm {
class JsonReader;
}  // namespace xllm

namespace xllm_omni {

class MiniMaxH3Config final {
 public:
  void validate() const;
  [[nodiscard]] bool is_ref2va() const { return task_type() == "ref2va"; }

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT MINIMAX-H3 OPTIONS",
            {"dit_h3_task_type",
             "dit_minimax_h3_rainfusion_enabled",
             "dit_minimax_h3_rainfusion_wide",
             "dit_minimax_h3_vae_decoder_partition"}};
  }

  PROPERTY(std::string, task_type) = "fl2va";
  PROPERTY(bool, enable_rainfusion) = false;
  PROPERTY(bool, rainfusion_wide) = false;
  PROPERTY(bool, vae_decoder_partition) = false;
};

}  // namespace xllm_omni
