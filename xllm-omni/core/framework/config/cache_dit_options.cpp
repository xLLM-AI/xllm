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

#include "xllm-omni/core/framework/config/cache_dit_options.h"

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <google/protobuf/util/json_util.h>

#include <fstream>
#include <iterator>

#include "xllm-omni/proto/cache_dit.pb.h"
#include "xllm/core/framework/config/config_utils.h"

DEFINE_bool(
    enable_cache_dit,
    false,
    "Enable optional Cache-DiT for Python FLUX.1, MiniMax-H3 and Wan I2V eager "
    "execution.");

DEFINE_string(cache_dit_config,
              "",
              "JSON file containing Cache-DiT parameter overrides.");

namespace xllm_omni {

CacheDiTOptions& CacheDiTOptions::get_instance() {
  static CacheDiTOptions config;
  return config;
}

void CacheDiTOptions::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(cache_dit_config);
}

void CacheDiTOptions::from_json(const xllm::JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_cache_dit);
  XLLM_CONFIG_ASSIGN_FROM_JSON(cache_dit_config);
}

void CacheDiTOptions::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const CacheDiTOptions default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_cache_dit);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, cache_dit_config);
}

void CacheDiTOptions::load_params() {
  if (!cache_dit_config().empty()) {
    std::ifstream file(cache_dit_config());
    CHECK(file.is_open()) << "Cannot open Cache-DiT config: "
                          << cache_dit_config();
    const std::string contents((std::istreambuf_iterator<char>(file)), {});
    xllm::proto::CacheDiTParams overrides;
    const auto status =
        google::protobuf::util::JsonStringToMessage(contents, &overrides);
    CHECK(status.ok()) << "Invalid Cache-DiT config: " << status.ToString();
    cache_dit_params_.merge_from_proto(overrides);
  }
  if (enable_cache_dit()) {
    CHECK_GT(cache_dit_params_.fn_compute_blocks, 0)
        << "Cache-DiT 1.5.1 requires Fn_compute_blocks >= 1";
  }
  CHECK(cache_dit_params_.validation_error().empty())
      << cache_dit_params_.validation_error();
}

}  // namespace xllm_omni
