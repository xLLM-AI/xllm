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

#include "xllm-omni/core/framework/config/config_utils.h"

#include <glog/logging.h>

#include "xllm-omni/core/framework/config/cache_dit_options.h"
#include "xllm-omni/core/framework/config/dit_kernel_config.h"
#include "xllm-omni/core/framework/config/dit_model_config.h"
#include "xllm-omni/core/framework/config/dit_parallel_config.h"
#include "xllm-omni/core/framework/config/dit_vae_config.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"

namespace xllm_omni::config {
namespace {

void visit_configs(const auto& visit) {
  visit(DiTModelConfig::get_instance());
  visit(DiTParallelConfig::get_instance());
  visit(DiTVideoConfig::get_instance());
  visit(DiTKernelConfig::get_instance());
  visit(DiTVaeConfig::get_instance());
  visit(CacheDiTOptions::get_instance());
}

}  // namespace

std::span<const xllm::OptionCategory> option_categories() {
  static const xllm::OptionCategory kCategories[] = {
      DiTModelConfig::option_category(),
      DiTParallelConfig::option_category(),
      DiTVideoConfig::option_category(),
      DiTKernelConfig::option_category(),
      DiTVaeConfig::option_category(),
      DiTModelConfig::MiniMaxH3Config::option_category(),
      CacheDiTOptions::option_category(),
  };
  return kCategories;
}

void initialize(const std::optional<xllm::JsonReader>& json) {
  visit_configs([](auto& config) { config.from_flags(); });
  if (json) {
    visit_configs([&](auto& config) { config.from_json(*json); });
  }

  const auto& model = DiTModelConfig::get_instance();
  const auto& vae = DiTVaeConfig::get_instance();
  model.validate();
  DiTVideoConfig::get_instance().validate();
  vae.validate();
  CHECK(vae.dit_vae_decode_dtype() != "fp16" ||
        !model.minimax_h3_config.vae_decoder_partition())
      << "dit_vae_decode_dtype=fp16 is incompatible with "
         "dit_minimax_h3_vae_decoder_partition";
  CacheDiTOptions::get_instance().load_params();
}

void append_config_json(nlohmann::ordered_json& config_json) {
  visit_configs(
      [&](const auto& config) { config.append_config_json(config_json); });
}

}  // namespace xllm_omni::config
