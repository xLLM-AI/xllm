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

#include "xllm-omni/core/framework/config/dit_kernel_config.h"

#include <gflags/gflags.h>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_bool(dit_laser_attention_enabled,
            false,
            "whether to use the laser attention kernel (MindIE-SD, tuned for "
            "Wan2.2) in place of npu_fusion_attention for DiT attention.");

DEFINE_bool(dit_sparse_attention_enabled,
            false,
            "Enable MindIE-SD RainFusion for Python Wan2.1 I2V.");

DEFINE_double(dit_sparse_attention_sparsity,
              0.5,
              "Sparse attention sparsity ratio in [0.0, 1.0). 0.0 = dense "
              "attention, 0.5 = drop 50 percent blocks.");

DEFINE_int64(dit_sparse_attention_pool_size,
             128,
             "Wan2.1 RainFusion requires 128-token blocks.");

DEFINE_int64(dit_sparse_attention_sparse_start_step,
             0,
             "Sparse attention step index to start sparse attention. "
             "Steps before this use dense attention.");

DEFINE_string(dit_sparse_attention_version,
              "rain_fusion",
              "Wan2.1 MindIE-SD backend. 'rain_fusion' selects rf_v2 and "
              "'sparse_attention' selects rf_v3.");

DEFINE_int64(dit_sparse_attention_mask_refresh_steps,
             1,
             "Wan2.1 RainFusion recomputes the mask on every call. Must be 1.");

namespace xllm_omni {

DiTKernelConfig& DiTKernelConfig::get_instance() {
  static DiTKernelConfig config;
  return config;
}

void DiTKernelConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_sparsity);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_sparse_start_step);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_version);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sparse_attention_mask_refresh_steps);
}

void DiTKernelConfig::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_laser_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_sparsity);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_sparse_start_step);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_version);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sparse_attention_mask_refresh_steps);
}

void DiTKernelConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DiTKernelConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_laser_attention_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_enabled);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_sparsity);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_sparse_start_step);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_version);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sparse_attention_mask_refresh_steps);
}

}  // namespace xllm_omni
