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

#pragma once

#include <cstdint>
#include <string>

#include "xllm-omni/proto/cache_dit.pb.h"

namespace xllm_omni {
// Resolved values, shared by service configuration and worker requests.
class CacheDiTConfig final {
 public:
  void merge_from_proto(const xllm::proto::CacheDiTParams& overrides);
  void to_proto(xllm::proto::CacheDiTParams* output) const;
  std::string validation_error() const;
  bool operator==(const CacheDiTConfig& other) const;

  int32_t fn_compute_blocks = 1;
  int32_t bn_compute_blocks = 0;
  int32_t max_warmup_steps = 4;
  double residual_diff_threshold = 0.24;
  int32_t max_continuous_cached_steps = 3;
  bool enable_taylorseer = false;
  int32_t taylorseer_order = 1;
  std::string static_step_mask;
};

}  // namespace xllm_omni
