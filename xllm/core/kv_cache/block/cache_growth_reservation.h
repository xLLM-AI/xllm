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
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

// Own physical growth resources until all partitions can commit. Abandoning a
// reservation returns new blocks and drops borrowed recyclable aliases without
// changing the sequence's block vectors or publication cursors.
class CacheGrowthReservation final {
 public:
  // A leaf keeps newly mapped pages private until the last partition has
  // succeeded. After commit the returned Block aliases own their lifetime.
  class PageReservation {
   public:
    PageReservation(BlockManager* manager, size_t count)
        : manager_(manager), count_(count) {}
    virtual ~PageReservation() = default;
    size_t size() const { return count_; }
    void set_block_manager(BlockManager* manager) { manager_ = manager; }
    virtual void commit(std::vector<Block>& blocks) = 0;

   protected:
    BlockManager* manager_;
    const size_t count_;
  };

  explicit CacheGrowthReservation(
      std::vector<Block> blocks = {},
      std::vector<size_t> recycled_positions = {},
      std::unique_ptr<PageReservation> pages = nullptr)
      : blocks_(std::move(blocks)),
        recycled_positions_(std::move(recycled_positions)),
        pages_(std::move(pages)) {}
  ~CacheGrowthReservation() { Block::release(std::move(blocks_)); }

  CacheGrowthReservation(const CacheGrowthReservation&) = delete;
  CacheGrowthReservation& operator=(const CacheGrowthReservation&) = delete;
  CacheGrowthReservation(CacheGrowthReservation&&) noexcept = default;
  CacheGrowthReservation& operator=(CacheGrowthReservation&& other) noexcept {
    if (this != &other) {
      Block::release(std::move(blocks_));
      blocks_ = std::move(other.blocks_);
      recycled_positions_ = std::move(other.recycled_positions_);
      pages_ = std::move(other.pages_);
    }
    return *this;
  }

  size_t size() const { return blocks_.size() + (pages_ ? pages_->size() : 0); }
  // Partitioned histories acquire logical handles before mapping their pages.
  std::span<const Block> blocks() const { return blocks_; }
  const std::vector<size_t>& recycled_positions() const {
    return recycled_positions_;
  }
  void set_block_manager(BlockManager* manager) {
    if (pages_) {
      pages_->set_block_manager(manager);
    }
    for (Block& block : blocks_) {
      if (block.is_valid()) {
        block.set_manager(manager);
      }
    }
  }
  std::vector<Block> take_blocks() && {
    if (pages_) {
      pages_->commit(blocks_);
      pages_.reset();
    }
    return std::move(blocks_);
  }

 private:
  std::vector<Block> blocks_;
  std::vector<size_t> recycled_positions_;
  std::unique_ptr<PageReservation> pages_;
};

}  // namespace xllm
