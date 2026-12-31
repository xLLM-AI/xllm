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

#include "xllm-omni/core/framework/config/dit_video_config.h"

#include <gflags/gflags.h>
#include <glog/logging.h>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_int32(dit_video_max_jobs, 64, "Maximum video jobs retained per server");

DEFINE_int32(dit_video_inputs_mib,
             1024,
             "Per-server video input budget in MiB");

DEFINE_int32(dit_video_results_mib, 1024, "Per-server MP4 budget in MiB");

DEFINE_int32(dit_video_ttl_s,
             3600,
             "Retention of finished video jobs in seconds");

DEFINE_string(dit_video_encoder_device,
              "",
              "Video prompt encoder device: cpu, npu:N or shared (empty "
              "disables raw prompts)");

DEFINE_string(dit_video_encoder_parallel,
              "auto",
              "Shared encoder strategy: auto, fold, tp, replicate or dp");

DEFINE_string(dit_video_encoder_offload,
              "auto",
              "Shared encoder CPU offload: auto, always or never");

DEFINE_uint64(dit_video_conditioning_cache_mib,
              256,
              "Video conditioning cache in MiB per shared worker or host "
              "encoder (0 disables reuse)");

namespace xllm_omni {

DiTVideoConfig& DiTVideoConfig::get_instance() {
  static DiTVideoConfig config;
  return config;
}

void DiTVideoConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_max_jobs);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_inputs_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_results_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_ttl_s);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_device);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_parallel);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_encoder_offload);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_video_conditioning_cache_mib);
}

void DiTVideoConfig::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_max_jobs);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_inputs_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_results_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_ttl_s);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_device);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_parallel);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_encoder_offload);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_video_conditioning_cache_mib);
}

void DiTVideoConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DiTVideoConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_max_jobs);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_inputs_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_results_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_ttl_s);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_device);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_parallel);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_encoder_offload);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_video_conditioning_cache_mib);
}

int32_t DiTVideoConfig::encoder_group_size(int32_t world,
                                           int32_t text_tp) const {
  const std::string& mode = dit_video_encoder_parallel();
  if (mode == "fold") {
    return world;
  }
  return text_tp;
}

void DiTVideoConfig::validate() const {
  CHECK_GT(dit_video_max_jobs(), 0);
  CHECK_GT(dit_video_inputs_mib(), 0);
  CHECK_GT(dit_video_results_mib(), 0);
  CHECK_GT(dit_video_ttl_s(), 0);
  const std::string& offload = dit_video_encoder_offload();
  CHECK(offload == "auto" ||
        (uses_shared_encoder() && (offload == "always" || offload == "never")))
      << "Expected auto or a shared encoder offload policy (always, never)";
  const std::string& mode = dit_video_encoder_parallel();
  CHECK(mode == "auto" ||
        (uses_shared_encoder() && (mode == "fold" || mode == "tp" ||
                                   mode == "replicate" || mode == "dp")))
      << "Expected auto or a shared encoder strategy (fold, tp, replicate, dp)";
}

}  // namespace xllm_omni
