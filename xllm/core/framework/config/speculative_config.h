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

#include <boost/algorithm/string/predicate.hpp>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>
#include <string_view>

#include "core/common/macros.h"

namespace xllm {

class SpeculativeConfig final {
 public:
  SpeculativeConfig() = default;

  static SpeculativeConfig& get_instance();

  static bool is_eagle3_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "Eagle3");
  }

  static bool is_dflash_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "DFlash");
  }

  static bool is_dflash2_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "DFlash2");
  }

  static bool is_dflash_family(std::string_view algorithm);

  static bool is_dspark_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "DSpark");
  }

  static bool is_suffix_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "Suffix");
  }

  static bool is_mtp_algorithm(std::string_view algorithm) {
    return boost::iequals(algorithm, "MTP");
  }

  static constexpr auto is_eagle_family = [](std::string_view algorithm) {
    return is_mtp_algorithm(algorithm) || is_eagle3_algorithm(algorithm);
  };

  // Drafts that generate a block of speculative tokens in one forward.
  static bool is_block_diffusion_algorithm(std::string_view algorithm);

  static int32_t num_decode_tokens_per_req(int32_t num_speculative_tokens,
                                           std::string_view algorithm = {},
                                           bool is_draft_engine = false);

  static std::size_t num_lookahead_tokens(int32_t num_speculative_tokens,
                                          std::string_view algorithm,
                                          bool is_draft_engine);

  static bool requires_aux_hidden_capture(std::string_view algorithm) {
    return is_eagle3_algorithm(algorithm) ||
           is_block_diffusion_algorithm(algorithm);
  }

  // Aux-capture drafts share the target's KV layout, so they are included.
  static bool supports_host_kv_cache(std::string_view algorithm);

  static bool is_valid_draft_prelaunch_mode(std::string_view mode) {
    return mode == "off" || mode == "first_draft" || mode == "continuous";
  }

  static bool is_draft_prelaunch_off(std::string_view mode) {
    return mode == "off";
  }

  static bool is_draft_prelaunch_enabled(std::string_view mode) {
    return mode == "first_draft" || mode == "continuous";
  }

  static bool is_continuous_draft_prelaunch(std::string_view mode) {
    return mode == "continuous";
  }

  void validate() const;

  void append_config_json(nlohmann::ordered_json& config_json) const;

  PROPERTY(std::string, draft_model);

  PROPERTY(int32_t, num_speculative_tokens) = 0;

  PROPERTY(std::string, speculative_algorithm) = "MTP";

  PROPERTY(int32_t, speculative_suffix_cache_max_depth) = 64;

  PROPERTY(int32_t, speculative_suffix_max_cached_requests) = -1;

  PROPERTY(bool, enable_probabilistic_draft) = false;

  PROPERTY(bool, enable_mtp_draft_body_tp1) = false;

  // Controls decode draft prelaunch behavior:
  // - "off": disable decode draft prelaunch.
  // - "first_draft": default; prelaunch only the first draft step where
  //   supported.
  // - "continuous": enable full/continuous draft prelaunch across decode steps.
  PROPERTY(std::string, speculative_draft_prelaunch_mode) = "first_draft";
};

class JsonReader;

namespace config {
class FlagInputSnapshot;

[[nodiscard]] SpeculativeConfig build_speculative_config(
    const FlagInputSnapshot& flags,
    const std::optional<JsonReader>& json);
}  // namespace config

}  // namespace xllm
