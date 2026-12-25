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
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/storage/kv_cache_mapping_plan.h"

namespace xllm {

// Executes synchronous KV page mappings for the selected model and DP group.
// Offsets are bytes within each layer's KV regions. Calls do not change the
// capacity reservation; the caller reserves physical pages before mapping.
class KVCachePageMapper {
 public:
  virtual ~KVCachePageMapper() = default;

  // Block transactions contain only newly acquired IDs. A zero page count
  // still requires a mapping to acquire references to shared pages. Offset-only
  // backends reject block requests before any capacity is reserved.
  virtual std::optional<std::vector<size_t>>
  count_missing_pages(const std::string&, int32_t, const VmmKVBlocks&) {
    return std::nullopt;
  }
  virtual bool map_blocks(const std::string&,
                          int32_t,
                          const VmmKVBlockMapping&) {
    return false;
  }
  // Report pages actually freed on each worker, including shared-page tails.
  virtual std::optional<std::vector<size_t>> unmap_blocks(const std::string&,
                                                          int32_t,
                                                          const VmmKVBlocks&) {
    return std::nullopt;
  }

  // Success confirms every target is mapped. Failure confirms any new mappings
  // were rolled back on every participating worker before returning false.
  virtual bool map_pages(const std::string& model_id,
                         int32_t dp_rank,
                         const std::vector<int64_t>& byte_offsets) = 0;
  // Success confirms every target is unmapped. Failure may leave only some
  // targets unmapped; callers must terminate before recycling virtual pages or
  // releasing their capacity reservation. There is no unmap rollback.
  virtual bool unmap_pages(const std::string& model_id,
                           int32_t dp_rank,
                           const std::vector<int64_t>& byte_offsets) = 0;
};

}  // namespace xllm
