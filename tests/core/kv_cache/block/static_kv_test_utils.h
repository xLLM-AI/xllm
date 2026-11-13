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
#include <vector>

#include "core/kv_cache/block/static_kv_block_pool.h"

namespace xllm {
inline int32_t final_full_page(const StaticKVBlockPool& pool, int32_t id) {
  std::vector<int32_t> full_page_indices;
  pool.append_full_block_rows(id, &full_page_indices);
  return full_page_indices.front();
}

}  // namespace xllm
