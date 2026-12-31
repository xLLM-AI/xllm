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

#include "xllm-omni/core/framework/config/dit_model_config.h"

namespace xllm_omni {

class MiniMaxH3Config final : public DiTModelConfig {
 public:
  static MiniMaxH3Config& get_instance();

  [[nodiscard]] bool is_ref2va() const {
    return dit_h3_task_type() == "ref2va";
  }

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT MINIMAX-H3 OPTIONS",
            {"dit_h3_task_type",
             "dit_minimax_h3_rainfusion_enabled",
             "dit_minimax_h3_rainfusion_wide",
             "dit_minimax_h3_vae_decoder_partition"}};
  }

  PROPERTY(std::string, dit_h3_task_type) = "fl2va";
  PROPERTY(bool, dit_minimax_h3_rainfusion_enabled) = false;
  PROPERTY(bool, dit_minimax_h3_rainfusion_wide) = false;
  PROPERTY(bool, dit_minimax_h3_vae_decoder_partition) = false;

 private:
  void load_model_flags() override;
  void load_model_json(const xllm::JsonReader& json) override;
  void append_model_json(nlohmann::ordered_json& config_json) const override;
  void validate_model_options() const override;
};

}  // namespace xllm_omni
