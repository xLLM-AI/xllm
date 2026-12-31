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

#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"

namespace xllm {
class JsonReader;
}  // namespace xllm

namespace xllm_omni {

class DiTParallelConfig final {
 public:
  static DiTParallelConfig& get_instance();

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT PARALLEL OPTIONS",
            {"tp_size",
             "sp_size",
             "cfg_size",
             "vae_size",
             "text_encoder_tp_size",
             "dit_sp_communication_overlap"}};
  }

  PROPERTY(int64_t, tp_size) = 1;
  PROPERTY(int32_t, sp_size) = 1;
  PROPERTY(int32_t, cfg_size) = 1;
  PROPERTY(int32_t, vae_size) = 1;
  PROPERTY(int32_t, text_encoder_tp_size) = 1;
  PROPERTY(bool, dit_sp_communication_overlap) = true;
};

}  // namespace xllm_omni
