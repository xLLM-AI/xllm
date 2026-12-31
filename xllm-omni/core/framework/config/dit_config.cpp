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

#include "xllm-omni/core/framework/config/dit_config.h"

#include <gflags/gflags.h>
#include <glog/logging.h>

#include "xllm/core/framework/config/config_utils.h"

DEFINE_string(dit_h3_task_type,
              "fl2va",
              "MiniMax-H3 task type: fl2va or ref2va.");

DEFINE_bool(dit_minimax_h3_rainfusion_enabled,
            false,
            "Enable Python MiniMax-H3 RainFusion with TileLang. T2VA uses "
            "the FL2VA topology on Ascend A2 or A3 without keyframes. "
            "Ref2VA requires TP2/SP8/VAE16 on A3 or "
            "TP2/SP2/VAE4, TP2/SP4/VAE8, TP4/SP2/VAE8 or TP8/SP1/VAE8 "
            "on Ascend 910B2; an "
            "unmet topology fails model creation. Defaults to the "
            "sparse-middle-steps policy on zero-based steps [8, 36) of an "
            "eligible 50-step request; unsupported geometries or step counts "
            "use dense attention.");

DEFINE_bool(dit_minimax_h3_rainfusion_wide,
            false,
            "Extend enabled T2VA RainFusion to steps [4, 46) instead of "
            "[8, 36). This can reduce generation quality.");

DEFINE_bool(dit_minimax_h3_vae_decoder_partition,
            false,
            "Partition MiniMax-H3 video VAE decoder blocks between TP2 peers "
            "on A3 Ref2VA with TP2, SP8 and VAE16.");

namespace xllm_omni {

void MiniMaxH3Config::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG_AS(dit_h3_task_type, task_type);
  XLLM_CONFIG_ASSIGN_FROM_FLAG_AS(dit_minimax_h3_rainfusion_enabled,
                                  enable_rainfusion);
  XLLM_CONFIG_ASSIGN_FROM_FLAG_AS(dit_minimax_h3_rainfusion_wide,
                                  rainfusion_wide);
  XLLM_CONFIG_ASSIGN_FROM_FLAG_AS(dit_minimax_h3_vae_decoder_partition,
                                  vae_decoder_partition);
}

void MiniMaxH3Config::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON_AS(dit_h3_task_type, task_type);
  XLLM_CONFIG_ASSIGN_FROM_JSON_AS(dit_minimax_h3_rainfusion_enabled,
                                  enable_rainfusion);
  XLLM_CONFIG_ASSIGN_FROM_JSON_AS(dit_minimax_h3_rainfusion_wide,
                                  rainfusion_wide);
  XLLM_CONFIG_ASSIGN_FROM_JSON_AS(dit_minimax_h3_vae_decoder_partition,
                                  vae_decoder_partition);
}

void MiniMaxH3Config::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const MiniMaxH3Config default_config;
  APPEND_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, "dit_h3_task_type", task_type(), default_config.task_type());
  APPEND_JSON_VALUE_IF_NOT_DEFAULT(config_json,
                                   "dit_minimax_h3_rainfusion_enabled",
                                   enable_rainfusion(),
                                   default_config.enable_rainfusion());
  APPEND_JSON_VALUE_IF_NOT_DEFAULT(config_json,
                                   "dit_minimax_h3_rainfusion_wide",
                                   rainfusion_wide(),
                                   default_config.rainfusion_wide());
  APPEND_JSON_VALUE_IF_NOT_DEFAULT(config_json,
                                   "dit_minimax_h3_vae_decoder_partition",
                                   vae_decoder_partition(),
                                   default_config.vae_decoder_partition());
}

void MiniMaxH3Config::validate() const {
  if (rainfusion_wide()) {
    CHECK(enable_rainfusion() && task_type() == "fl2va")
        << "dit_minimax_h3_rainfusion_wide requires enabled T2VA RainFusion";
  }
}

}  // namespace xllm_omni
