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
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/paged_cache_partition.h"

namespace xllm {

struct ModelArgs;

// The vector index is the kernel table slot. Two windows can address the
// same physical SWA pool with independent logical block tables.
struct CacheTableSlot {
  CachePartitionId partition_id;
  BlockType pool;
  int32_t compression_ratio;

  bool operator==(const CacheTableSlot&) const = default;
};

// Only grouped attention uses multi_block_tables. Dense attention, recurrent
// states and embedding IDs each have a dedicated input on the worker.
class CacheTableLayout final {
 public:
  CacheTableLayout() = default;
  explicit CacheTableLayout(const ModelArgs& args);
  static CacheTableLayout deepseek_v4(std::span<const int32_t> layer_ratios);

  const std::vector<CacheTableSlot>& slots() const { return slots_; }
  std::span<const CacheTableSlot> history() const;
  int32_t history_slot(int32_t ratio) const;
  std::vector<int32_t> history_ratios() const;
  const CacheTableSlot* decoder_window() const;
  std::optional<int32_t> decoder_swa_start_layer() const {
    return decoder_swa_start_layer_;
  }

  // Bind model-scoped IDs once, before constructing any allocation leaves.
  std::shared_ptr<const CacheTableLayout> bind(
      const std::string& model_id,
      std::span<const PagedCachePartition> partitions) const;
  BlockType pool(const CachePartitionId& id) const;
  static std::optional<BlockType> grouped_pool(
      const PagedCachePartition& partition);

 private:
  void append(BlockType pool, int32_t ratio);
  std::span<const CacheTableSlot> physical_slots() const;

  std::vector<CacheTableSlot> slots_;
  std::optional<int32_t> decoder_swa_start_layer_;
};

}  // namespace xllm
