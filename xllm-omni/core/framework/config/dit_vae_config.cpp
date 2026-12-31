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

#include "xllm-omni/core/framework/config/dit_vae_config.h"

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <optional>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_string(dit_vae_decode_dtype,
              "fp32",
              "Video VAE decode precision: fp32 (default), bf16 for Python "
              "Wan I2V, or fp16 for Python MiniMax-H3 on NPU without decoder "
              "partitioning. Wan encoding stays fp32.");

DEFINE_int64(dit_vae_image_size,
             1048576,
             "Target pixel area per VAE reference image for Qwen Image Edit "
             "and Edit Plus.");

DEFINE_bool(dit_enable_vae_tiling,
            false,
            "Enable VAE tiling for Qwen Image Edit and Edit Plus.");

namespace xllm_omni {
namespace {

constexpr char kVaeDecodeDtype[] = "dit_vae_decode_dtype";

std::optional<std::string> parse_vae_decode_dtype(
    const xllm::JsonReader& json) {
  if (const auto* value = json.resolve(kVaeDecodeDtype)) {
    CHECK(value->is_string()) << kVaeDecodeDtype << " must be a JSON string";
    return value->get<std::string>();
  }
  return std::nullopt;
}

}  // namespace

DiTVaeConfig& DiTVaeConfig::get_instance() {
  static DiTVaeConfig config;
  return config;
}

void DiTVaeConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_vae_decode_dtype);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_vae_image_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_enable_vae_tiling);
}

void DiTVaeConfig::from_json(const xllm::JsonReader& json) {
  // Apply JSON only when the canonical command-line flag was not specified.
  // Writing JSON back to gflags would make it look like explicit CLI input.
  const auto dtype = parse_vae_decode_dtype(json);
  if (dtype && !xllm::config::is_flag_specified(kVaeDecodeDtype)) {
    dit_vae_decode_dtype(*dtype);
  }
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_vae_image_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_enable_vae_tiling);
}

void DiTVaeConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DiTVaeConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_vae_decode_dtype);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_vae_image_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_enable_vae_tiling);
}

void DiTVaeConfig::validate() const {
  const std::string& dtype = dit_vae_decode_dtype();
  CHECK(dtype == "fp32" || dtype == "bf16" || dtype == "fp16")
      << "Invalid dit_vae_decode_dtype: " << dtype
      << ". Expected fp32, bf16 or fp16.";
}

}  // namespace xllm_omni
