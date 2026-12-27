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

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/framework/model/model_args.h"

namespace xllm::test {

inline ModelArgs deepseek_v41_flash_args() {
  std::vector<int32_t> ratios(40, 1);
  ratios[0] = ratios[1] = 0;
  std::fill(ratios.begin() + 2, ratios.begin() + 20, 2);
  ModelArgs args;
  args.model_type("deepseek_v41")
      .n_layers(40)
      .head_dim(512)
      .index_head_dim(128)
      .index_n_heads(32)
      .sliding_window(128)
      .compress_ratios(std::move(ratios))
      .kv_source_layer_ids({2, 8, 14, 20})
      .index_source_layer_ids({2, 8, 14, 20, 24, 28, 32, 36})
      .candidate_source_layer_id(20)
      .enable_swa_bounded_replay(true);
  return args;
}

}  // namespace xllm::test
