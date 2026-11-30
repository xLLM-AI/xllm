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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "util/hash_util.h"
#include "util/slice.h"

namespace xllm {

// Number of complete blocks whose token dependencies are available.
size_t num_hash_blocks(size_t num_lookahead_tokens,
                       size_t num_tokens,
                       size_t block_size);

class BlockHasher final {
 public:
  BlockHasher(const Slice<int32_t>& token_ids,
              const MMData& mm_data,
              size_t block_size,
              size_t num_lookahead_tokens);

  void compute(size_t block_idx, XXH3Key& chain_hash);

 private:
  Slice<int32_t> token_ids_;
  Slice<MMDataItem> mm_items_;
  size_t block_size_;
  size_t hash_window_size_;
  std::unique_ptr<uint8_t[]> hash_input_;
  size_t next_item_idx_ = 0;
};

void extend_prefix_hashes(const MMData& mm_data,
                          const Slice<int32_t>& token_ids,
                          size_t block_size,
                          std::vector<XXH3Key>& hashes,
                          size_t num_lookahead_tokens = 0);

}  // namespace xllm
