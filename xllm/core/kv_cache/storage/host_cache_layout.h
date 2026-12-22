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
#include <map>
#include <span>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

class KVCacheCapacity;
class ModelCacheLayout;

int64_t host_window_blocks_per_checkpoint(const ModelCacheLayout& layout);

// Pool counts start with the window, followed by source histories in
// increasing stride order. Zero entries denote unused history pools.
uint32_t host_window_block_count(std::span<const int64_t> pool_counts,
                                 int64_t blocks_per_checkpoint,
                                 double host_blocks_factor);

std::map<BlockType, uint32_t> build_host_cache_block_counts(
    const KVCacheCapacity& capacity,
    double host_blocks_factor);

// Scale a device block count to the host block count using host_blocks_factor
// (clamped to >= 1.0 so the host pool is never smaller than the device pool).
int64_t scale_host_block_count(int64_t block_count, double host_blocks_factor);

// Build a host tensor shape from a per-layer device shape by scaling dim 0
// (block count) by host_blocks_factor.
std::vector<int64_t> build_host_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor);

// Build a grouped host tensor shape: scales dim 0 then inserts a layer
// dimension at index 1, yielding [host_blocks, layer_count, ...per_block_dims].
std::vector<int64_t> build_host_group_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor,
    int64_t layer_count);

// Group physical indexer pages into one transfer row per logical KV block.
std::vector<int64_t> fold_shape_for_host_transfer(
    const std::vector<int64_t>& shape,
    int64_t logical_blocks);

}  // namespace xllm
