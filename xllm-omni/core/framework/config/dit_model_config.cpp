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

#include "xllm-omni/core/framework/config/dit_model_config.h"

#include <gflags/gflags.h>
#include <glog/logging.h>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_int32(max_requests_per_batch, 1, "Max number of request per batch.");

DEFINE_int64(dit_generation_image_area_max,
             0,
             "Maximum allowed image area (width * height) for image generation "
             "requests. If set to 0, there is no limit.");

DEFINE_string(dit_online_quantization,
              "none",
              "Online quantization for DiT weights: none or w8a8_dynamic. "
              "w8a8_dynamic loads a floating-point checkpoint for Python "
              "MiniMax-H3 or Wan2.1 I2V on Ascend NPU.");

namespace xllm_omni {

DiTModelConfig& DiTModelConfig::get_instance() {
  static DiTModelConfig config;
  return config;
}

std::span<const xllm::OptionCategory> DiTModelConfig::option_categories() {
  static const xllm::OptionCategory kCategories[] = {
      option_category(),
      DiTParallelConfig::option_category(),
      DiTVideoConfig::option_category(),
      DiTKernelConfig::option_category(),
      DiTVaeConfig::option_category(),
      MiniMaxH3Config::option_category(),
      CacheDiTOptions::option_category(),
  };
  return kCategories;
}

void DiTModelConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_requests_per_batch);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_generation_image_area_max);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_online_quantization);
  parallel.from_flags();
  video.from_flags();
  kernel.from_flags();
  vae.from_flags();
  minimax_h3_config.from_flags();
  cache.from_flags();
}

void DiTModelConfig::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_requests_per_batch);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_generation_image_area_max);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_online_quantization);
  parallel.from_json(json);
  video.from_json(json);
  kernel.from_json(json);
  vae.from_json(json);
  minimax_h3_config.from_json(json);
  cache.from_json(json);
}

void DiTModelConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DiTModelConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_requests_per_batch);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_generation_image_area_max);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_online_quantization);
  parallel.append_config_json(config_json);
  video.append_config_json(config_json);
  kernel.append_config_json(config_json);
  vae.append_config_json(config_json);
  minimax_h3_config.append_config_json(config_json);
  cache.append_config_json(config_json);
}

bool DiTModelConfig::w8a8_dynamic_enabled() const {
  return dit_online_quantization() == "w8a8_dynamic";
}

void DiTModelConfig::initialize() {
  from_flags();
  if (const auto& json_config = xllm::config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  video.validate();
  CHECK(dit_online_quantization() == "none" || w8a8_dynamic_enabled())
      << "Invalid dit_online_quantization: " << dit_online_quantization()
      << ". Expected none or w8a8_dynamic.";
  vae.validate();
  CHECK(vae.dit_vae_decode_dtype() != "fp16" ||
        !minimax_h3_config.vae_decoder_partition())
      << "dit_vae_decode_dtype=fp16 is incompatible with "
         "dit_minimax_h3_vae_decoder_partition";
  minimax_h3_config.validate();
  cache.load_params();
}

}  // namespace xllm_omni
