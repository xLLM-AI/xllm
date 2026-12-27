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

#include <cstddef>
#include <span>
#include <vector>

#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/layout/cache_restore.h"

namespace xllm {

class KVCacheState;

// Borrow the actual partitions owned by one composite. Equal strides and
// retention policies never make two histories interchangeable.
class PrefixCacheDependencies final {
 public:
  PrefixCacheDependencies() = default;
  explicit PrefixCacheDependencies(std::span<BlockManager* const> partitions);

  bool empty() const { return partitions_.empty(); }
  std::span<BlockManager* const> partitions() const { return partitions_; }
  size_t history_stride() const { return history_stride_; }
  const BlockManager* recurrent() const { return recurrent_; }
  bool has_window() const { return has_window_; }

  // Progress is bounded by the least advanced history, in complete units.
  size_t published_units(const KVCacheState& state) const;

  size_t select_tokens(size_t limit,
                       size_t resident,
                       const KVCacheState& source) const;

  // Every history contributes a contiguous extent. Sparse dependencies must
  // be present at the same boundary, even if an earlier window has holes.
  // A resident prefix does not require another copy of its source state.
  template <typename BlocksFor>
  size_t select_tokens(size_t limit,
                       size_t resident,
                       BlocksFor blocks_for) const {
    size_t tokens = limit / history_stride_ * history_stride_;
    if (empty() || tokens <= resident) {
      return resident;
    }
    size_t previous;
    do {
      previous = tokens;
      for (const size_t slot : sparse_) {
        const auto* leaf = partitions_[slot];
        const auto blocks = blocks_for(slot);
        const auto available = [&](size_t index) {
          return blocks[index].is_valid();
        };
        if (leaf->cache_retention() == CacheRetention::RECURRENT) {
          tokens = RecurrentCacheRestore(leaf->block_size(), history_stride_)
                       .select_tokens(tokens, blocks.size(), available);
        } else {
          tokens =
              GroupedCacheRestore(history_stride_,
                                  leaf->block_size(),
                                  leaf->options().swa_blocks_per_seq())
                  .select_tokens(tokens, blocks.size(), available, resident);
        }
        if (tokens <= resident) {
          return resident;
        }
      }
    } while (sparse_.size() > 1 && tokens < previous);
    return tokens;
  }

 private:
  std::vector<BlockManager*> partitions_;
  std::vector<size_t> sparse_;
  size_t history_stride_ = 1;
  const BlockManager* recurrent_ = nullptr;
  bool has_window_ = false;
};

}  // namespace xllm
