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

#include "core/kv_cache/block/prefix_cache_dependencies.h"

#include <limits>
#include <numeric>

#include "core/framework/request/sequence_kv_state.h"

namespace xllm {

PrefixCacheDependencies::PrefixCacheDependencies(
    std::span<BlockManager* const> partitions) {
  partitions_.reserve(partitions.size());
  bool has_history = false;
  for (BlockManager* leaf : partitions) {
    const auto retention = leaf->cache_retention();
    if (retention == CacheRetention::SEQUENCE) {
      continue;
    }
    if (retention == CacheRetention::WINDOW) {
      // Decode retains the grouped publication boundary without probing SWA.
      has_window_ = true;
    }
    if (!leaf->options().enable_prefix_cache()) {
      if (retention == CacheRetention::HISTORY) {
        // A missing history cannot be reconstructed from its siblings.
        partitions_.clear();
        return;
      }
      continue;
    }
    partitions_.emplace_back(leaf);
    if (retention == CacheRetention::RECURRENT) {
      recurrent_ = leaf;
      sparse_.emplace_back(partitions_.size() - 1);
      continue;
    }
    history_stride_ = std::lcm(history_stride_, leaf->block_size());
    if (retention == CacheRetention::WINDOW) {
      sparse_.emplace_back(partitions_.size() - 1);
    } else {
      has_history = true;
    }
  }
  if (!has_history) {
    partitions_.clear();
  }
}

CheckpointBlockRange PrefixCacheDependencies::required_blocks(
    const BlockManager& leaf,
    size_t tokens) {
  const size_t stride = leaf.block_size();
  switch (leaf.cache_retention()) {
    case CacheRetention::HISTORY:
      return CheckpointBlockRange::history(tokens, stride);
    case CacheRetention::WINDOW:
      return CheckpointBlockRange::window(
          tokens, stride, leaf.options().swa_blocks_per_seq());
    case CacheRetention::RECURRENT:
      return CheckpointBlockRange::recurrent(tokens, stride);
    case CacheRetention::SEQUENCE:
      return {};
  }
  return {};
}

size_t PrefixCacheDependencies::published_units(
    const KVCacheState& state) const {
  const size_t tokens =
      history_tokens(std::numeric_limits<size_t>::max(), [&](size_t slot) {
        return state.num_cached_blocks(partitions_[slot]->partition_id());
      });
  return tokens / history_stride_;
}

size_t PrefixCacheDependencies::select_tokens(
    size_t limit,
    size_t resident,
    const KVCacheState& source) const {
  return select_tokens(limit, resident, [&](size_t index) {
    return source.blocks(partitions_[index]->partition_id());
  });
}

}  // namespace xllm
