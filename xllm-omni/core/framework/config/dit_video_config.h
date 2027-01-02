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

class DiTVideoConfig final {
 public:
  static DiTVideoConfig& get_instance();

  void validate() const;
  [[nodiscard]] bool uses_shared_encoder() const {
    return dit_video_encoder_device() == "shared";
  }
  [[nodiscard]] int32_t encoder_group_size(int32_t world,
                                           int32_t text_tp) const;

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;

  [[nodiscard]] static xllm::OptionCategory option_category() {
    return {"DiT VIDEO OPTIONS",
            {"dit_video_max_jobs",
             "dit_video_inputs_mib",
             "dit_video_results_mib",
             "dit_video_ttl_s",
             "dit_video_encoder_device",
             "dit_video_encoder_parallel",
             "dit_video_encoder_offload",
             "dit_video_conditioning_cache_mib"}};
  }

  PROPERTY(int32_t, dit_video_max_jobs) = 64;
  PROPERTY(int32_t, dit_video_inputs_mib) = 1024;
  PROPERTY(int32_t, dit_video_results_mib) = 1024;
  PROPERTY(int32_t, dit_video_ttl_s) = 3600;
  PROPERTY(std::string, dit_video_encoder_device) = "";
  PROPERTY(std::string, dit_video_encoder_parallel) = "auto";
  PROPERTY(std::string, dit_video_encoder_offload) = "auto";
  PROPERTY(uint64_t, dit_video_conditioning_cache_mib) = 256;
};

}  // namespace xllm_omni
