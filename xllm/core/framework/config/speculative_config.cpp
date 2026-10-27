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

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <filesystem>
#include <limits>

#include "core/common/options.h"
#include "core/framework/config/config_input.h"
#include "core/framework/config/config_utils.h"
#include "core/runtime/options.h"

DEFINE_string(draft_model, "", "draft hf model path to the model file.");

DEFINE_int32(num_speculative_tokens,
             -1,
             "Number of speculative tokens. -1 leaves the setting unset. "
             "Block diffusion can infer the count from the draft checkpoint.");

DEFINE_string(speculative_algorithm,
              "MTP",
              "Speculative decoding algorithm. Supported options: MTP, Eagle3, "
              "Suffix, DFlash, DFlash2, DSpark. Default is MTP.");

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
namespace {

constexpr char kDraftModel[] = "draft_model";
constexpr char kNumSpeculativeTokens[] = "num_speculative_tokens";
constexpr char kSpeculativeAlgorithm[] = "speculative_algorithm";
constexpr char kSuffixCacheMaxDepth[] = "speculative_suffix_cache_max_depth";
constexpr char kSuffixMaxCachedRequests[] =
    "speculative_suffix_max_cached_requests";
constexpr char kEnableProbabilisticDraft[] = "enable_probabilistic_draft";
constexpr char kEnableMtpDraftBodyTp1[] = "enable_mtp_draft_body_tp1";

}  // namespace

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
  return options.num_speculative_tokens() > 0 &&
         !is_suffix_algorithm(options.speculative_algorithm());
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
template void SpeculativeConfig::apply_speculative_options(const Options&,
                                                           runtime::Options&);

SpeculativeConfig& SpeculativeConfig::get_instance() {
  static SpeculativeConfig config;
  return config;
}

void SpeculativeConfig::validate() const {
  CHECK_LT(num_speculative_tokens(), std::numeric_limits<int32_t>::max())
      << "num_speculative_tokens must leave room for the target token";
  if (num_speculative_tokens() == 0) {
    return;
  }
  const std::string& algorithm = speculative_algorithm();
  const bool is_eagle_family_algorithm = is_eagle_family(algorithm);
  CHECK(is_eagle_family_algorithm || is_block_diffusion_algorithm(algorithm) ||
        is_suffix_algorithm(algorithm))
      << "Unsupported speculative decoding algorithm: " << algorithm;
  if (enable_probabilistic_draft()) {
    CHECK(is_eagle_family_algorithm || is_dspark_algorithm(algorithm) ||
          is_dflash2_algorithm(algorithm))
        << algorithm
        << " does not support enable_probabilistic_draft. Supported: MTP, "
           "DSpark, DFlash2, Eagle3.";
  }
}

void SpeculativeConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const SpeculativeConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, draft_model);
  if (num_speculative_tokens() != 0 ||
      (!draft_model().empty() &&
       is_block_diffusion_algorithm(speculative_algorithm()))) {
    config_json[kNumSpeculativeTokens] = num_speculative_tokens();
  }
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

namespace config {
namespace {

void from_cli(SpeculativeConfig& config) {
  config.draft_model(FLAGS_draft_model)
      .num_speculative_tokens(FLAGS_num_speculative_tokens)
      .speculative_algorithm(FLAGS_speculative_algorithm)
      .speculative_suffix_cache_max_depth(
          FLAGS_speculative_suffix_cache_max_depth)
      .speculative_suffix_max_cached_requests(
          FLAGS_speculative_suffix_max_cached_requests)
      .enable_probabilistic_draft(FLAGS_enable_probabilistic_draft)
      .enable_mtp_draft_body_tp1(FLAGS_enable_mtp_draft_body_tp1);
}

void from_json(SpeculativeConfig& config,
               const JsonReader& json,
               const FlagInputSnapshot& flags) {
  const auto read = [&]<typename T>(const char* name, const T& current) {
    return flags.is_specified(name) ? current : json.value_or<T>(name, current);
  };
  config.draft_model(read(kDraftModel, config.draft_model()))
      .speculative_algorithm(
          read(kSpeculativeAlgorithm, config.speculative_algorithm()))
      .speculative_suffix_cache_max_depth(read(
          kSuffixCacheMaxDepth, config.speculative_suffix_cache_max_depth()))
      .speculative_suffix_max_cached_requests(
          read(kSuffixMaxCachedRequests,
               config.speculative_suffix_max_cached_requests()))
      .enable_probabilistic_draft(
          read(kEnableProbabilisticDraft, config.enable_probabilistic_draft()))
      .enable_mtp_draft_body_tp1(
          read(kEnableMtpDraftBodyTp1, config.enable_mtp_draft_body_tp1()));
  if (config.num_speculative_tokens() == -1) {
    config.num_speculative_tokens(
        json.value_or<int32_t>(kNumSpeculativeTokens, /*default_value=*/-1));
  }
}

void from_draft_config(SpeculativeConfig& config) {
  const std::string& algorithm = config.speculative_algorithm();
  if (config.num_speculative_tokens() != -1 || config.draft_model().empty() ||
      !SpeculativeConfig::is_block_diffusion_algorithm(algorithm)) {
    return;
  }
  const auto checkpoint = load_json_file(
      (std::filesystem::path(config.draft_model()) / "config.json").string());
  const bool is_dspark = SpeculativeConfig::is_dspark_algorithm(algorithm);
  static const std::string kDsparkBlockSizeKeys[] = {
      "dspark_block_size",
      "dspark_config.block_size",
      "transformer_layer_config.dspark_block_size",
      "transformer_layer_config.dspark_config.block_size",
      "block_size",
      "transformer_layer_config.block_size"};
  static const std::string kDflashBlockSizeKeys[] = {
      "dflash_config.block_size",
      "dflash2_block_size",
      "block_size",
      "transformer_layer_config.dflash_config.block_size",
      "transformer_layer_config.dflash2_block_size",
      "transformer_layer_config.block_size"};
  const auto& block_size_keys =
      is_dspark ? kDsparkBlockSizeKeys : kDflashBlockSizeKeys;
  for (const auto& key : block_size_keys) {
    if (const auto block_size = checkpoint.value<int32_t>(key)) {
      CHECK_GT(*block_size, 0) << key << " must be positive";
      config.num_speculative_tokens(is_dspark ? *block_size : *block_size - 1);
      return;
    }
  }
}

}  // namespace

SpeculativeConfig build_speculative_config(
    const FlagInputSnapshot& flags,
    const std::optional<JsonReader>& json) {
  SpeculativeConfig config;
  from_cli(config);
  if (json) {
    from_json(config, *json, flags);
  }
#if !defined(USE_NPU)
  CHECK(!config.enable_mtp_draft_body_tp1())
      << "enable_mtp_draft_body_tp1 is only supported on the NPU backend";
#endif
  from_draft_config(config);
  config.num_speculative_tokens(
      std::max(/*a=*/0, config.num_speculative_tokens()));
  config.validate();
  return config;
}

}  // namespace config
}  // namespace xllm
