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

#include "core/kv_cache/storage/host_cache_layout.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/util/utils.h"

namespace xllm {

int64_t scale_host_block_count(int64_t block_count, double host_blocks_factor) {
  CHECK_GT(block_count, 0) << "block_count must be positive.";
  CHECK(std::isfinite(host_blocks_factor))
      << "host_blocks_factor must be finite.";
  CHECK_GE(host_blocks_factor, 0.0)
      << "host_blocks_factor must be non-negative.";
  const double factor = std::max(host_blocks_factor, 1.0);
  const long double scaled_block_count =
      static_cast<long double>(block_count) * static_cast<long double>(factor);
  CHECK_LE(scaled_block_count,
           static_cast<long double>(std::numeric_limits<int64_t>::max()))
      << "scaled host block count exceeds the int64 limit.";
  return std::max<int64_t>(block_count,
                           static_cast<int64_t>(scaled_block_count));
}

int64_t host_window_blocks_per_checkpoint(const ModelCacheLayout& layout) {
  const auto histories = layout.cache_tables().history();
  if (histories.empty() || layout.grouped_partitions().empty()) {
    return 1;
  }
  // Overlapping snapshots share their immutable window pages. Only the
  // pages added since the preceding history boundary need new Host slots.
  const auto& window = layout.grouped_partitions().front();
  const int64_t window_blocks =
      util::ceil_div<int64_t>(window.sliding_window(), layout.block_size());
  return std::min<int64_t>(window_blocks, histories.back().compression_ratio);
}

uint32_t host_window_block_count(std::span<const int64_t> pool_counts,
                                 int64_t blocks_per_checkpoint,
                                 double host_blocks_factor) {
  // The coarsest active history sets the common boundary. A standalone
  // window without history retains its own capacity.
  const auto source = std::find_if(pool_counts.rbegin(),
                                   pool_counts.rend(),
                                   [](int64_t count) { return count > 0; });
  CHECK(source != pool_counts.rend());
  const int64_t checkpoints =
      scale_host_block_count(*source, host_blocks_factor);
  CHECK_LE(checkpoints,
           std::numeric_limits<uint32_t>::max() / blocks_per_checkpoint);
  return static_cast<uint32_t>(checkpoints * blocks_per_checkpoint);
}

std::map<BlockType, uint32_t> build_host_cache_block_counts(
    const KVCacheCapacity& capacity,
    double host_blocks_factor) {
  std::map<BlockType, uint32_t> counts;
  auto add_capacity = [&](BlockType type, int64_t blocks) {
    if (blocks > 0) {
      const int64_t host_blocks =
          scale_host_block_count(blocks, host_blocks_factor);
      CHECK_LE(host_blocks, std::numeric_limits<uint32_t>::max());
      counts.emplace(type, static_cast<uint32_t>(host_blocks));
    }
  };
  add_capacity(BlockType::LINEAR, capacity.num_linear_state_blocks());
  add_capacity(BlockType::C1, capacity.c1_count());
  add_capacity(BlockType::C2, capacity.c2_count());
  add_capacity(BlockType::C4, capacity.c4_count());
  add_capacity(BlockType::C128, capacity.c128_count());
  if (capacity.swa_count() > 0) {
    const auto& layout = capacity.model_layout();
    const std::array pools{capacity.swa_count(),
                           capacity.c1_count(),
                           capacity.c2_count(),
                           capacity.c4_count(),
                           capacity.c128_count()};
    counts.emplace(BlockType::SWA,
                   host_window_block_count(
                       pools,
                       layout ? host_window_blocks_per_checkpoint(*layout) : 1,
                       host_blocks_factor));
  } else {
    add_capacity(BlockType::KV, capacity.n_blocks());
  }
  return counts;
}

std::vector<int64_t> build_host_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor) {
  CHECK(!base_shape.empty()) << "base_shape must not be empty.";
  std::vector<int64_t> host_shape = base_shape;
  host_shape[0] = scale_host_block_count(host_shape[0], host_blocks_factor);
  return host_shape;
}

std::vector<int64_t> build_host_group_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor,
    int64_t layer_count) {
  CHECK_GT(layer_count, 0) << "layer_count must be positive.";
  std::vector<int64_t> host_shape =
      build_host_tensor_shape(base_shape, host_blocks_factor);
  host_shape.insert(host_shape.begin() + 1, layer_count);
  return host_shape;
}

std::vector<int64_t> fold_shape_for_host_transfer(
    const std::vector<int64_t>& shape,
    int64_t logical_blocks) {
  CHECK_GE(shape.size(), 2);
  CHECK_GT(logical_blocks, 0);
  CHECK_EQ(shape[0] % logical_blocks, 0)
      << "indexer pages must form complete logical KV blocks";
  std::vector<int64_t> folded = shape;
  folded[0] = logical_blocks;
  folded[1] *= shape[0] / logical_blocks;
  return folded;
}

}  // namespace xllm
