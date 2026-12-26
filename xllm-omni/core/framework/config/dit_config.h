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
#include <string>

#include "xllm-omni/core/framework/config/cache_dit_config.h"
#include "xllm/core/common/macros.h"
#include "xllm/core/framework/config/option_category.h"
#include "xllm/core/util/json_reader.h"

namespace xllm_omni {

class DiTConfig final {
 public:
  DiTConfig() = default;
  ~DiTConfig() = default;

  static DiTConfig& get_instance();

  void from_flags();
  void from_json(const xllm::JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();
  [[nodiscard]] bool w8a8_dynamic_enabled() const;
  [[nodiscard]] int32_t encoder_group_size(int32_t world,
                                           int32_t text_tp) const;

  [[nodiscard]] static const xllm::OptionCategory& option_category() {
    static const xllm::OptionCategory kOptionCategory = {
        "DiT MODEL OPTIONS",
        {"sp_size",
         "cfg_size",
         "vae_size",
         "text_encoder_tp_size",
         "max_requests_per_batch",
         "enable_cache_dit",
         "cache_dit_config",
         "dit_sp_communication_overlap",
         "dit_debug_print",
         "dit_laser_attention_enabled",
         "dit_h3_task_type",
         "dit_video_max_jobs",
         "dit_video_inputs_mib",
         "dit_video_results_mib",
         "dit_video_ttl_s",
         "dit_video_encoder_device",
         "dit_video_encoder_parallel",
         "dit_video_encoder_offload",
         "dit_video_conditioning_cache_mib",
         "dit_online_quantization",
         "dit_vae_decode_dtype",
         "dit_minimax_h3_rainfusion_enabled",
         "dit_minimax_h3_rainfusion_wide",
         "dit_minimax_h3_vae_decoder_partition",
         "dit_generation_image_area_max",
         "dit_vae_image_size",
         "dit_enable_vae_tiling",
         "dit_sparse_attention_enabled",
         "dit_sparse_attention_sparsity",
         "dit_sparse_attention_pool_size",
         "dit_sparse_attention_sparse_start_step",
         "dit_sparse_attention_version",
         "dit_sparse_attention_mask_refresh_steps"}};
    return kOptionCategory;
  }

  PROPERTY(int32_t, sp_size) = 1;

  PROPERTY(int32_t, cfg_size) = 1;

  PROPERTY(int32_t, vae_size) = 1;

  PROPERTY(int32_t, text_encoder_tp_size) = 1;

  PROPERTY(int32_t, max_requests_per_batch) = 1;

  PROPERTY(bool, enable_cache_dit) = false;
  PROPERTY(std::string, cache_dit_config);
  PROPERTY(CacheDiTConfig, cache_dit_params);

  PROPERTY(bool, dit_sp_communication_overlap) = true;

  PROPERTY(bool, dit_debug_print) = false;

  PROPERTY(bool, dit_laser_attention_enabled) = false;

  PROPERTY(std::string, dit_h3_task_type) = "fl2va";
  PROPERTY(int32_t, dit_video_max_jobs) = 64;
  PROPERTY(int32_t, dit_video_inputs_mib) = 1024;
  PROPERTY(int32_t, dit_video_results_mib) = 1024;
  PROPERTY(int32_t, dit_video_ttl_s) = 3600;
  PROPERTY(std::string, dit_video_encoder_device) = "";
  PROPERTY(std::string, dit_video_encoder_parallel) = "auto";
  PROPERTY(std::string, dit_video_encoder_offload) = "auto";
  PROPERTY(uint64_t, dit_video_conditioning_cache_mib) = 256;

  PROPERTY(std::string, dit_online_quantization) = "none";
  PROPERTY(std::string, dit_vae_decode_dtype) = "fp32";

  PROPERTY(bool, dit_minimax_h3_rainfusion_enabled) = false;
  PROPERTY(bool, dit_minimax_h3_rainfusion_wide) = false;

  PROPERTY(bool, dit_minimax_h3_vae_decoder_partition) = false;

  PROPERTY(int64_t, dit_generation_image_area_max) = 0;

  PROPERTY(int64_t, dit_vae_image_size) = 1048576;

  PROPERTY(bool, dit_enable_vae_tiling) = false;

  PROPERTY(bool, dit_sparse_attention_enabled) = false;

  PROPERTY(double, dit_sparse_attention_sparsity) = 0.5;

  PROPERTY(int64_t, dit_sparse_attention_pool_size) = 128;

  PROPERTY(int64_t, dit_sparse_attention_sparse_start_step) = 0;

  PROPERTY(std::string, dit_sparse_attention_version) = "rain_fusion";

  PROPERTY(int64_t, dit_sparse_attention_mask_refresh_steps) = 1;
};

}  // namespace xllm_omni
