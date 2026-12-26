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

#include "xllm-omni/core/framework/config/cache_dit_config.h"

#include <cmath>
#include <tuple>

namespace xllm_omni {
void CacheDiTConfig::merge_from_proto(
    const xllm::proto::CacheDiTParams& overrides) {
  if (overrides.has_fn_compute_blocks()) {
    fn_compute_blocks = overrides.fn_compute_blocks();
  }
  if (overrides.has_bn_compute_blocks()) {
    bn_compute_blocks = overrides.bn_compute_blocks();
  }
  if (overrides.has_max_warmup_steps()) {
    max_warmup_steps = overrides.max_warmup_steps();
  }
  if (overrides.has_residual_diff_threshold()) {
    residual_diff_threshold = overrides.residual_diff_threshold();
  }
  if (overrides.has_max_continuous_cached_steps()) {
    max_continuous_cached_steps = overrides.max_continuous_cached_steps();
  }
  if (overrides.has_enable_taylorseer()) {
    enable_taylorseer = overrides.enable_taylorseer();
  }
  if (overrides.has_taylorseer_order()) {
    taylorseer_order = overrides.taylorseer_order();
  }
  if (overrides.has_static_step_mask()) {
    static_step_mask = overrides.static_step_mask();
  }
}

void CacheDiTConfig::to_proto(xllm::proto::CacheDiTParams* output) const {
  output->set_fn_compute_blocks(fn_compute_blocks);
  output->set_bn_compute_blocks(bn_compute_blocks);
  output->set_max_warmup_steps(max_warmup_steps);
  output->set_residual_diff_threshold(residual_diff_threshold);
  output->set_max_continuous_cached_steps(max_continuous_cached_steps);
  output->set_enable_taylorseer(enable_taylorseer);
  output->set_taylorseer_order(taylorseer_order);
  output->set_static_step_mask(static_step_mask);
}

std::string CacheDiTConfig::validation_error() const {
  if (fn_compute_blocks < 0 || bn_compute_blocks < 0 || max_warmup_steps < 0) {
    return "Cache-DiT block counts and warmup steps must be nonnegative";
  }
  if (!std::isfinite(residual_diff_threshold)) {
    return "Cache-DiT residual_diff_threshold must be finite";
  }
  if (max_continuous_cached_steps < -1 || taylorseer_order < 1) {
    return "Cache-DiT requires max_continuous_cached_steps >= -1 and "
           "taylorseer_order >= 1";
  }
  // The first step must populate the residual before it can be reused.
  if (!static_step_mask.empty() &&
      (static_step_mask.front() != '1' ||
       static_step_mask.find_first_not_of("01") != std::string::npos)) {
    return "Cache-DiT static_step_mask must start with 1 and contain only 0 or "
           "1";
  }
  return {};
}

bool CacheDiTConfig::operator==(const CacheDiTConfig& other) const {
  return std::tie(fn_compute_blocks,
                  bn_compute_blocks,
                  max_warmup_steps,
                  residual_diff_threshold,
                  max_continuous_cached_steps,
                  enable_taylorseer,
                  taylorseer_order,
                  static_step_mask) ==
         std::tie(other.fn_compute_blocks,
                  other.bn_compute_blocks,
                  other.max_warmup_steps,
                  other.residual_diff_threshold,
                  other.max_continuous_cached_steps,
                  other.enable_taylorseer,
                  other.taylorseer_order,
                  other.static_step_mask);
}
}  // namespace xllm_omni
