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

#include "core/framework/config/speculative_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <filesystem>
#include <vector>

#include "core/common/global_flags.h"
#include "core/common/options.h"
#include "core/framework/config/config_utils.h"
#include "core/runtime/options.h"

DEFINE_string(draft_model, "", "draft hf model path to the model file.");

DEFINE_int32(num_speculative_tokens, 0, "Number of speculative tokens.");

DEFINE_string(speculative_algorithm,
              "MTP",
              "Speculative decoding algorithm. Supported options: MTP, Eagle3, "
              "Suffix, DFlash, DFlash2 (NPU only), DSpark. Default is MTP.");

DEFINE_int32(speculative_suffix_cache_max_depth,
             64,
             "Maximum suffix tree depth for suffix speculative decoding.");

DEFINE_int32(speculative_suffix_max_cached_requests,
             -1,
             "Maximum globally cached requests for suffix speculation (-1 "
             "unlimited, 0 disabled).");

DEFINE_bool(enable_probabilistic_draft,
            false,
            "Drafts sample from their distribution (emitting q for rejection "
            "sampling); the default is greedy argmax.");

DEFINE_bool(enable_mtp_draft_body_tp1,
            false,
            "Whether to run the MTP draft body with tensor-parallel size 1 "
            "while keeping the draft LMHead on the target TP group.");

namespace xllm {

bool SpeculativeConfig::is_dflash_family(std::string_view algorithm) {
  return is_dflash_algorithm(algorithm) || is_dflash2_algorithm(algorithm);
}

bool SpeculativeConfig::is_block_diffusion_algorithm(
    std::string_view algorithm) {
  return is_dflash_family(algorithm) || is_dspark_algorithm(algorithm);
}

int32_t SpeculativeConfig::num_decode_tokens_per_req(
    int32_t num_speculative_tokens,
    std::string_view algorithm,
    bool is_draft_engine) {
  if (is_draft_engine) {
    if (is_dspark_algorithm(algorithm)) {
      return num_speculative_tokens;
    }
    if (is_eagle_family(algorithm)) {
      return 1;
    }
  }
  return num_speculative_tokens + 1;
}

std::size_t SpeculativeConfig::num_lookahead_tokens(
    int32_t num_speculative_tokens,
    std::string_view algorithm,
    bool is_draft_engine) {
  if (!is_draft_engine && num_speculative_tokens > 0 &&
      is_eagle_family(algorithm)) {
    return 1;
  }
  return 0;
}

bool SpeculativeConfig::supports_host_kv_cache(std::string_view algorithm) {
  return is_eagle_family(algorithm) || is_block_diffusion_algorithm(algorithm);
}

template <typename OptionsT>
bool SpeculativeConfig::loads_draft_model(const OptionsT& options) {
  const auto& draft_path = options.draft_model_path();
  return draft_path && !draft_path->empty() &&
         !is_suffix_algorithm(options.speculative_algorithm());
}

template <typename OptionsT>
bool SpeculativeConfig::uses_speculative_pipeline(const OptionsT& options) {
  const auto& draft_path = options.draft_model_path();
  return (draft_path && !draft_path->empty()) ||
         (is_suffix_algorithm(options.speculative_algorithm()) &&
          options.num_speculative_tokens() > 0);
}

template <typename FromOptions, typename ToOptions>
void SpeculativeConfig::apply_speculative_options(const FromOptions& from,
                                                  ToOptions& to) {
  to.draft_model_path(from.draft_model_path())
      .num_speculative_tokens(from.num_speculative_tokens())
      .speculative_algorithm(from.speculative_algorithm())
      .enable_probabilistic_draft(from.enable_probabilistic_draft())
      .enable_mtp_draft_body_tp1(from.enable_mtp_draft_body_tp1())
      .speculative_suffix_cache_max_depth(
          from.speculative_suffix_cache_max_depth())
      .speculative_suffix_max_cached_requests(
          from.speculative_suffix_max_cached_requests());
}

template bool SpeculativeConfig::loads_draft_model(const Options&);
template bool SpeculativeConfig::loads_draft_model(const runtime::Options&);
template bool SpeculativeConfig::uses_speculative_pipeline(const Options&);
template bool SpeculativeConfig::uses_speculative_pipeline(
    const runtime::Options&);
template void SpeculativeConfig::apply_speculative_options(const Options&,
                                                           runtime::Options&);

void SpeculativeConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(draft_model);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(num_speculative_tokens);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_algorithm);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_suffix_cache_max_depth);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_suffix_max_cached_requests);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_probabilistic_draft);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_mtp_draft_body_tp1);
}

void SpeculativeConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(draft_model);
  if (num_speculative_tokens() == 0) {
    num_speculative_tokens(json.value_or<int32_t>(
        /*key=*/"num_speculative_tokens", /*default_value=*/0));
  }
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_algorithm);
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_suffix_cache_max_depth);
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_suffix_max_cached_requests);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_probabilistic_draft);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_mtp_draft_body_tp1);
}

void SpeculativeConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const SpeculativeConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, draft_model);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, num_speculative_tokens);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_algorithm);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_suffix_cache_max_depth);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_suffix_max_cached_requests);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_probabilistic_draft);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_mtp_draft_body_tp1);
}

SpeculativeConfig& SpeculativeConfig::get_instance() {
  static SpeculativeConfig config;
  return config;
}

void SpeculativeConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  num_speculative_tokens(std::max<int32_t>(/*a=*/0, num_speculative_tokens()));
  if (num_speculative_tokens() == 0 && !draft_model().empty() &&
      is_block_diffusion_algorithm(speculative_algorithm())) {
    const auto checkpoint = config::load_json_file(
        (std::filesystem::path(draft_model()) / "config.json").string());
    const int32_t block_size = checkpoint.value_or<int32_t>(
        std::vector<std::string>{
            "dflash_config.block_size",
            "block_size",
            "dflash2_block_size",
            "dspark_block_size",
            "transformer_layer_config.dflash_config.block_size",
            "transformer_layer_config.block_size",
            "transformer_layer_config.dflash2_block_size",
            "transformer_layer_config.dspark_block_size"},
        /*default_value=*/0);
    num_speculative_tokens(std::max<int32_t>(/*a=*/0, block_size));
  }
  validate();
}

void SpeculativeConfig::validate() const {
  if (num_speculative_tokens() > 0 && enable_probabilistic_draft()) {
    const std::string& algorithm = speculative_algorithm();
    CHECK(is_eagle_family(algorithm) || is_dspark_algorithm(algorithm) ||
          is_dflash2_algorithm(algorithm))
        << algorithm
        << " does not support enable_probabilistic_draft. Supported: MTP, "
           "DSpark, DFlash2, Eagle3.";
  }
  if (!draft_model().empty()) {
    CHECK_GT(num_speculative_tokens(), 0)
        << "speculative tokens should not be zero";
  }
}

}  // namespace xllm
