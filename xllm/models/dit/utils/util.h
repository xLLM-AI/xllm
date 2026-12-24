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
#include <glog/logging.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace xllm::dit {

// Product of a VAE downsample-factor list (e.g. temporal_downsample_factors).
inline int64_t product_checked(const std::vector<int64_t>& factors) {
  int64_t product = 1;
  for (int64_t factor : factors) {
    CHECK_GT(factor, 0);
    CHECK_LE(product, std::numeric_limits<int64_t>::max() / factor)
        << "factor product overflows int64_t";
    product *= factor;
  }
  return product;
}

}  // namespace xllm::dit
