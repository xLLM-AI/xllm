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

#include "core/framework/config/multimodal_config.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_int64(image_decode_max_pixels,
             16777216,
             "Maximum original pixels per image, checked before CPU decoding. "
             "Must be positive; independent of processor resize budgets.");

DEFINE_int32(image_decode_max_dimension,
             32768,
             "Maximum original image width or height before CPU decoding. "
             "Must be positive.");

DEFINE_int32(image_decode_request_mib,
             512,
             "Per-request retained decoded image data budget in MiB across "
             "all messages. Charges 3 bytes per pixel for RGB and 4 for RGBA. "
             "Must be positive.");

DEFINE_int32(image_decode_total_mib,
             1024,
             "Process-wide in-flight image decode admission budget in MiB, "
             "estimated at 16 bytes per pixel. Must be positive.");

DEFINE_int32(
    image_decode_worker_mib,
    768,
    "Hard virtual address space limit per image decoder process in MiB.");

DEFINE_int32(image_decode_timeout_ms,
             5000,
             "Image decoder wall-clock timeout in milliseconds.");

DEFINE_int32(image_preprocess_request_mib,
             1024,
             "Estimated per-request image preprocessing budget in MiB for "
             "supported processors.");

namespace xllm {

void MultimodalConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_max_pixels);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_max_dimension);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_request_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_total_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_worker_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_decode_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(image_preprocess_request_mib);
}

void MultimodalConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_max_pixels);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_max_dimension);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_request_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_total_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_worker_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_decode_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(image_preprocess_request_mib);
}

void MultimodalConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const MultimodalConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_max_pixels);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_max_dimension);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_request_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_total_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_worker_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_preprocess_request_mib);
}

MultimodalConfig& MultimodalConfig::get_instance() {
  static MultimodalConfig config;
  return config;
}

void MultimodalConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  CHECK_GT(image_decode_max_pixels(), 0);
  CHECK_GT(image_decode_max_dimension(), 0);
  CHECK_GT(image_decode_request_mib(), 0);
  CHECK_GT(image_decode_total_mib(), 0);
  CHECK_GT(image_decode_worker_mib(), 0);
  CHECK_GT(image_decode_timeout_ms(), 0);
  CHECK_GT(image_preprocess_request_mib(), 0);
}

}  // namespace xllm
