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

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <string>

#include "core/framework/model/model_args.h"
#include "core/kv_cache/layout/cache_layout_types.h"

namespace xllm {

// This is a cache-layout policy, not a model configuration property. Keep the
// platform/model rollout gate beside the cache layout consumers so Python
// model setup, capacity estimation and KV transfer use one decision.
inline bool uses_compressed_kpool_tail_cache(const ModelArgs& args) {
#if defined(USE_NPU)
  return args.index_kpool() > 1 && args.index_kpool_compress() &&
         args.index_kpool_always_select_tail() &&
         is_glm5_next_target_model_type(args.model_type());
#else
  (void)args;
  return false;
#endif
}

inline std::optional<std::string> validate_kpool_layout(const ModelArgs& args,
                                                        KPoolCacheLayout layout,
                                                        int64_t block_size,
                                                        torch::ScalarType dtype,
                                                        bool quantized_index) {
  const bool compressed = layout == KPoolCacheLayout::COMPRESSED_WITH_TAIL;
  if (!args.index_kpool_compress() ||
      (!compressed && args.index_n_heads() <= 0)) {
    return std::nullopt;
  }
  if (quantized_index) {
    return "KPool cache layouts do not support indexer_cache_dtype=\"int8\".";
  }
  if (args.index_kpool() <= 0) {
    return "KPool requires index_kpool > 0.";
  }
  if (compressed && block_size % args.index_kpool() != 0) {
    return "Index cache block size must hold whole KPool pools.";
  }
  if (compressed && dtype != torch::kBFloat16) {
    return "Compressed KPool requires BF16 storage.";
  }
  return std::nullopt;
}

}  // namespace xllm
