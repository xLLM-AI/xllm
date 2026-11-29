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
#include <optional>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

struct RecurrentCheckpointCommit {
  size_t index;
  XXH3Key hash;
  bool publish;
};

// Own physical growth resources until all partitions can commit. Abandoning a
// reservation returns new blocks and drops borrowed recyclable aliases without
// changing the sequence's block vectors or publication cursors.
class CacheGrowthReservation final {
 public:
  explicit CacheGrowthReservation(
      std::vector<Block> blocks = {},
      std::optional<RecurrentCheckpointCommit> checkpoint = std::nullopt,
      std::vector<size_t> recycled_positions = {})
      : blocks_(std::move(blocks)),
        checkpoint_(std::move(checkpoint)),
        recycled_positions_(std::move(recycled_positions)) {}
  ~CacheGrowthReservation() { Block::release(std::move(blocks_)); }

  CacheGrowthReservation(const CacheGrowthReservation&) = delete;
  CacheGrowthReservation& operator=(const CacheGrowthReservation&) = delete;
  CacheGrowthReservation(CacheGrowthReservation&&) noexcept = default;
  CacheGrowthReservation& operator=(CacheGrowthReservation&& other) noexcept {
    if (this != &other) {
      Block::release(std::move(blocks_));
      blocks_ = std::move(other.blocks_);
      checkpoint_ = std::move(other.checkpoint_);
      recycled_positions_ = std::move(other.recycled_positions_);
    }
    return *this;
  }

  size_t size() const { return blocks_.size(); }
  const std::optional<RecurrentCheckpointCommit>& checkpoint() const {
    return checkpoint_;
  }
  const std::vector<size_t>& recycled_positions() const {
    return recycled_positions_;
  }
  void set_block_manager(BlockManager* manager) {
    for (Block& block : blocks_) {
      if (block.is_valid()) {
        block.set_manager(manager);
      }
    }
  }
  std::vector<Block> take_blocks() && { return std::move(blocks_); }

 private:
  std::vector<Block> blocks_;
  std::optional<RecurrentCheckpointCommit> checkpoint_;
  std::vector<size_t> recycled_positions_;
};

}  // namespace xllm
