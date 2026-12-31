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

#pragma once

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <string>

#include "xllm-omni/core/framework/config/cache_dit_options.h"
#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"

namespace xllm {
class JsonReader;
}  // namespace xllm

namespace xllm_omni {

class DiTModelConfig {
 public:
  virtual ~DiTModelConfig() = default;

  static DiTModelConfig& get_instance();
  static void initialize_instance(DiTModelConfig* model_config);
  [[nodiscard]] static std::span<const xllm::OptionCategory>
  option_categories();
  void initialize();
  [[nodiscard]] bool w8a8_dynamic_enabled() const;

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT MODEL OPTIONS",
            {"max_requests_per_batch",
             "dit_generation_image_area_max",
             "dit_online_quantization"}};
  }

  PROPERTY(int32_t, max_requests_per_batch) = 1;
  PROPERTY(int64_t, dit_generation_image_area_max) = 0;
  PROPERTY(std::string, dit_online_quantization) = "none";

  DiTParallelConfig parallel;
  DiTVideoConfig video;
  DiTKernelConfig kernel;
  DiTVaeConfig vae;
  CacheDiTOptions cache;

 private:
  virtual void load_model_flags() {}
  virtual void load_model_json(const xllm::JsonReader& /*json*/) {}
  virtual void append_model_json(
      nlohmann::ordered_json& /*config_json*/) const {}
  virtual void validate_model_options() const {}
};

}  // namespace xllm_omni
