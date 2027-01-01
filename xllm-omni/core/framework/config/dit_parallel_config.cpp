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

#include "xllm-omni/core/framework/config/dit_parallel_config.h"

#include <gflags/gflags.h>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_int64(tp_size, 1, "Tensor parallelism size.");

DEFINE_int32(sp_size, 1, "Sequence parallelism size.");

DEFINE_int32(cfg_size, 1, "Classifier-free guidance parallelism size.");

DEFINE_int32(vae_size, 1, "VAE patch parallelism size.");

DEFINE_int32(text_encoder_tp_size, 1, "Text encoder tensor parallelism size.");

DEFINE_bool(dit_sp_communication_overlap,
            true,
            "Communication & Computation overlap for sequence parallel");

namespace xllm_omni {

DiTParallelConfig& DiTParallelConfig::get_instance() {
  static DiTParallelConfig config;
  return config;
}

void DiTParallelConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(tp_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(sp_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(cfg_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(vae_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(text_encoder_tp_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(dit_sp_communication_overlap);
}

void DiTParallelConfig::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(tp_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(sp_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(cfg_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(vae_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(text_encoder_tp_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(dit_sp_communication_overlap);
}

void DiTParallelConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const DiTParallelConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, tp_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, sp_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, cfg_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, vae_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, text_encoder_tp_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, dit_sp_communication_overlap);
}

}  // namespace xllm_omni
