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

#include <mutex>
#include <vector>

#include "core/kv_cache/block/block_manager_impl.h"

namespace xllm {

class EmbeddingBlockManager final : public BlockManagerImpl {
 public:
  explicit EmbeddingBlockManager(uint32_t num_blocks,
                                 bool track_releases = true);
  void free(int32_t block_id) override;
  std::vector<int32_t> take_released_ids();

 private:
  std::mutex mutex_;
  std::vector<char> pending_release_;
  std::vector<int32_t> released_ids_;
};

}  // namespace xllm
