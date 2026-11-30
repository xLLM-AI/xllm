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

#include "core/kv_cache/block/static_kv_block_pool.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "core/kv_cache/block/shared_slab_allocator.h"
#include "core/kv_cache/layout/static_kv_layout.h"

namespace xllm {
StaticKVBlockPool::StaticKVBlockPool(uint32_t num_slots,
                                     uint32_t linear_state_slots)
    : owners_(num_slots, -1),
      active_(num_slots, 0),
      slots_per_linear_state_(linear_state_slots) {
  CHECK_GT(linear_state_slots, 0u);
  CHECK_GT(num_slots, 1u);
  CHECK_LE(num_slots,
           static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
  CHECK_LE(static_cast<size_t>(num_slots),
           std::numeric_limits<size_t>::max() / linear_state_slots);
  linear_state_slots_.assign(
      static_cast<size_t>(num_slots) * slots_per_linear_state_, 0);
  free_slots_.reserve(num_slots - 1);
  // Pop smaller slot ids first.
  for (uint32_t slot = num_slots - 1; slot > 0; --slot) {
    free_slots_.emplace_back(static_cast<int32_t>(slot));
  }
}

StaticKVBlockPool::StaticKVBlockPool(uint32_t logical_capacity,
                                     const StaticKVLayout& layout)
    : slots_per_linear_state_(0),
      logical_capacity_(logical_capacity),
      full_read_padding_page_(
          static_cast<int32_t>(layout.full_read_padding_page())),
      slab_allocator_(std::make_unique<SharedSlabAllocator>(layout)) {
  CHECK_GT(logical_capacity_, 1u);
  CHECK_LE(logical_capacity_,
           static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
  full_block_lease_epochs_.assign(logical_capacity_, 0);
  linear_state_lease_epochs_.assign(logical_capacity_, 0);
  for (const BlockType type : {BlockType::KV, BlockType::LINEAR}) {
    const size_t index = block_type_index(type);
    const size_t row_width = slab_allocator_->rows_per_block(type);
    CHECK_LE(logical_capacity_, std::numeric_limits<size_t>::max() / row_width);
    logical_states_[index].assign(logical_capacity_, 0);
    placement_hints_[index].assign(logical_capacity_, /*value=*/nullptr);
    physical_rows_[index].assign(logical_capacity_ * row_width, 0);
    free_ids_[index].reserve(logical_capacity_ - 1);
    for (uint32_t id = logical_capacity_ - 1; id > 0; --id) {
      free_ids_[index].emplace_back(static_cast<int32_t>(id));
    }
  }
}

StaticKVBlockPool::~StaticKVBlockPool() = default;

size_t StaticKVBlockPool::block_type_index(BlockType type) const {
  CHECK(type == BlockType::KV || type == BlockType::LINEAR);
  return type == BlockType::KV ? 0 : 1;
}

std::vector<int32_t> StaticKVBlockPool::allocate_slab_blocks(
    size_t num_blocks,
    BlockType type,
    const void* placement_hint) {
  const size_t index = block_type_index(type);
  if (num_blocks > free_ids_[index].size()) {
    return {};
  }
  const auto rows = slab_allocator_->allocate(num_blocks, type, placement_hint);
  if (rows.empty()) {
    return {};
  }
  const size_t width = slab_allocator_->objects_per_block(type);
  const size_t stored_width = slab_allocator_->rows_per_block(type);
  std::vector<int32_t> blocks;
  blocks.reserve(num_blocks);
  for (size_t block = 0; block < num_blocks; ++block) {
    const int32_t id = free_ids_[index].back();
    free_ids_[index].pop_back();
    logical_states_[index][id] = 2;
    placement_hints_[index][id] = placement_hint;
    auto& epochs = type == BlockType::KV ? full_block_lease_epochs_
                                         : linear_state_lease_epochs_;
    CHECK_LT(epochs[id], std::numeric_limits<uint64_t>::max());
    ++epochs[id];
    blocks.emplace_back(id);
    slab_allocator_->write_block_rows(
        type,
        rows.data() + block * width,
        physical_rows_[index].data() + id * stored_width);
  }
  num_used_slots_ += num_blocks * slots_per_block(type);
  return blocks;
}

size_t StaticKVBlockPool::slots_per_block(BlockType type) const {
  if (uses_slabs()) {
    return slab_allocator_->bytes_per_block(type);
  }
  switch (type) {
    case BlockType::KV:
      return 1;
    case BlockType::LINEAR:
      return slots_per_linear_state_;
    default:
      LOG(FATAL) << "Unsupported shared static cache block type: "
                 << static_cast<int32_t>(type);
      return 0;
  }
}

std::vector<int32_t> StaticKVBlockPool::allocate(size_t num_blocks,
                                                 BlockType type,
                                                 const void* placement_hint) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (uses_slabs()) {
    return allocate_slab_blocks(num_blocks, type, placement_hint);
  }
  const size_t cost = slots_per_block(type);
  if (num_blocks > free_slots_.size() / cost) {
    return {};
  }
  std::vector<int32_t> blocks;
  blocks.reserve(num_blocks);
  for (size_t block = 0; block < num_blocks; ++block) {
    const int32_t block_id = free_slots_.back();
    for (size_t group = 0; group < cost; ++group) {
      const int32_t slot = free_slots_.back();
      free_slots_.pop_back();
      owners_[slot] = static_cast<int32_t>(type);
      if (type == BlockType::LINEAR) {
        linear_state_slots_[static_cast<size_t>(block_id) * cost + group] =
            slot;
      }
    }
    active_[block_id] = 1;
    blocks.emplace_back(block_id);
  }
  num_used_slots_ += num_blocks * cost;
  return blocks;
}

void StaticKVBlockPool::release_slot(int32_t slot) {
  owners_[slot] = -1;
  free_slots_.emplace_back(slot);
}

void StaticKVBlockPool::release(int32_t block_id, BlockType type) {
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK_GT(block_id, 0);
  if (uses_slabs()) {
    CHECK_LT(static_cast<uint32_t>(block_id), logical_capacity_);
    const size_t index = block_type_index(type);
    CHECK_NE(logical_states_[index][block_id], 0u);
    const size_t cost = slots_per_block(type);
    num_used_slots_ -= logical_states_[index][block_id] == 2 ? cost : 0;
    const size_t width = slab_allocator_->rows_per_block(type);
    const size_t begin = static_cast<size_t>(block_id) * width;
    slab_allocator_->release(type,
                             physical_rows_[index].data() + begin,
                             placement_hints_[index][block_id]);
    std::fill_n(physical_rows_[index].begin() + begin, width, 0);
    logical_states_[index][block_id] = 0;
    placement_hints_[index][block_id] = nullptr;
    free_ids_[index].emplace_back(block_id);
    return;
  }
  CHECK_LT(static_cast<size_t>(block_id), owners_.size());
  CHECK_EQ(owners_[block_id], static_cast<int32_t>(type));
  const size_t cost = slots_per_block(type);
  num_used_slots_ -= active_[block_id] * cost;
  active_[block_id] = 0;
  if (type != BlockType::LINEAR) {
    release_slot(block_id);
    return;
  }
  const size_t row = static_cast<size_t>(block_id) * cost;
  for (size_t group = 0; group < cost; ++group) {
    const int32_t slot = linear_state_slots_[row + group];
    CHECK_EQ(owners_[slot], static_cast<int32_t>(type));
    release_slot(slot);
    linear_state_slots_[row + group] = 0;
  }
}

void StaticKVBlockPool::mark_active(int32_t block_id, BlockType type) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (uses_slabs()) {
    CHECK_GT(block_id, 0);
    CHECK_LT(static_cast<uint32_t>(block_id), logical_capacity_);
    const size_t index = block_type_index(type);
    CHECK_NE(logical_states_[index][block_id], 0u);
    num_used_slots_ +=
        logical_states_[index][block_id] == 1 ? slots_per_block(type) : 0;
    logical_states_[index][block_id] = 2;
    return;
  }
  CHECK_EQ(owners_[block_id], static_cast<int32_t>(type));
  num_used_slots_ += active_[block_id] == 0 ? slots_per_block(type) : 0;
  active_[block_id] = 1;
}

void StaticKVBlockPool::mark_inactive(int32_t block_id, BlockType type) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (uses_slabs()) {
    CHECK_GT(block_id, 0);
    CHECK_LT(static_cast<uint32_t>(block_id), logical_capacity_);
    const size_t index = block_type_index(type);
    CHECK_NE(logical_states_[index][block_id], 0u);
    num_used_slots_ -=
        logical_states_[index][block_id] == 2 ? slots_per_block(type) : 0;
    logical_states_[index][block_id] = 1;
    return;
  }
  CHECK_EQ(owners_[block_id], static_cast<int32_t>(type));
  num_used_slots_ -= active_[block_id] * slots_per_block(type);
  active_[block_id] = 0;
}

void StaticKVBlockPool::append_linear_state_slots(
    int32_t state_id,
    std::vector<int32_t>* slots) const {
  CHECK(slots != nullptr);
  if (uses_slabs()) {
    append_linear_state_rows(state_id, slots);
    return;
  }
  if (state_id < 0) {
    slots->insert(slots->end(), slots_per_linear_state_, state_id);
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK_LT(static_cast<size_t>(state_id), owners_.size());
  const auto row = linear_state_slots_.begin() +
                   static_cast<size_t>(state_id) * slots_per_linear_state_;
  CHECK_EQ(*row, state_id) << "Slot " << state_id
                           << " does not identify a recurrent state";
  slots->insert(slots->end(), row, row + slots_per_linear_state_);
}

void StaticKVBlockPool::append_rows(int32_t block_id,
                                    BlockType type,
                                    std::vector<int32_t>* rows,
                                    std::vector<uint64_t>* lease_epochs) const {
  CHECK(rows != nullptr);
  CHECK(uses_slabs());
  const size_t width = slab_allocator_->rows_per_block(type);
  if (block_id < 0) {
    rows->insert(rows->end(), width, block_id);
    if (lease_epochs != nullptr) {
      lease_epochs->emplace_back(0);
    }
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK_LT(static_cast<uint32_t>(block_id), logical_capacity_);
  const size_t index = block_type_index(type);
  CHECK(block_id == 0 || logical_states_[index][block_id] != 0);
  const auto begin = physical_rows_[index].begin() + block_id * width;
  rows->insert(rows->end(), begin, begin + width);
  if (lease_epochs != nullptr) {
    lease_epochs->emplace_back(full_block_lease_epochs_[block_id]);
  }
}

void StaticKVBlockPool::append_full_block_rows(
    int32_t block_id,
    std::vector<int32_t>* rows,
    std::vector<uint64_t>* lease_epochs) const {
  append_rows(block_id, BlockType::KV, rows, lease_epochs);
}

void StaticKVBlockPool::append_linear_state_rows(
    int32_t state_id,
    std::vector<int32_t>* rows) const {
  append_rows(state_id, BlockType::LINEAR, rows);
}

void StaticKVBlockPool::append_changed_rows(
    BlockType type,
    Slice<Block> blocks,
    const std::vector<uint64_t>& known_epochs,
    std::vector<int32_t>* rows,
    std::vector<uint64_t>* epochs) const {
  CHECK(uses_slabs());
  CHECK(rows != nullptr);
  CHECK(epochs != nullptr);
  CHECK_EQ(known_epochs.size(), logical_capacity_);
  const size_t index = block_type_index(type);
  const size_t width = slab_allocator_->rows_per_block(type);
  std::lock_guard<std::mutex> lock(mutex_);
  const auto& allocation_epochs = type == BlockType::KV
                                      ? full_block_lease_epochs_
                                      : linear_state_lease_epochs_;
  for (const Block& block : blocks) {
    if (!block.is_valid()) {
      continue;
    }
    const int32_t id = block.id();
    CHECK_GE(id, 0);
    CHECK_LT(static_cast<uint32_t>(id), logical_capacity_);
    CHECK(id == 0 || logical_states_[index][id] != 0);
    if (known_epochs[id] == allocation_epochs[id]) {
      continue;
    }
    rows->emplace_back(id);
    const auto begin = physical_rows_[index].begin() + id * width;
    rows->insert(rows->end(), begin, begin + width);
    epochs->emplace_back(allocation_epochs[id]);
  }
}

int32_t StaticKVBlockPool::final_full_page(int32_t logical_id) const {
  CHECK(uses_slabs());
  if (logical_id <= 0) {
    return logical_id;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK_LT(static_cast<uint32_t>(logical_id), logical_capacity_);
  CHECK_NE(logical_states_[0][logical_id], 0u);
  return physical_rows_[0][static_cast<size_t>(logical_id) *
                           slab_allocator_->rows_per_block(BlockType::KV)];
}

void StaticKVBlockPool::append_final_full_pages(
    Slice<Block> blocks,
    std::vector<int32_t>* pages) const {
  CHECK(uses_slabs());
  CHECK(pages != nullptr);
  std::lock_guard<std::mutex> lock(mutex_);
  pages->reserve(pages->size() + blocks.size());
  for (const Block& block : blocks) {
    const int32_t id = block.id();
    if (id <= 0) {
      pages->emplace_back(id);
      continue;
    }
    CHECK_LT(static_cast<uint32_t>(id), logical_capacity_);
    CHECK_NE(logical_states_[0][id], 0u);
    pages->emplace_back(
        physical_rows_[0][static_cast<size_t>(id) *
                          slab_allocator_->rows_per_block(BlockType::KV)]);
  }
}

int32_t StaticKVBlockPool::full_read_padding_page() const {
  CHECK(uses_slabs());
  return full_read_padding_page_;
}

size_t StaticKVBlockPool::num_slots() const {
  return uses_slabs() ? logical_capacity_ : owners_.size();
}

size_t StaticKVBlockPool::num_total_slots() const {
  return uses_slabs() ? slab_allocator_->num_total_bytes() : owners_.size() - 1;
}

size_t StaticKVBlockPool::num_free_slots() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (uses_slabs()) {
    return slab_allocator_->num_free_bytes();
  }
  return free_slots_.size();
}

size_t StaticKVBlockPool::num_used_slots() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return num_used_slots_;
}

size_t StaticKVBlockPool::reclaimable_slab_count(
    BlockType type,
    const std::vector<int32_t>& block_ids) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!uses_slabs()) {
    return 0;
  }
  const size_t index = block_type_index(type);
  const size_t width = slab_allocator_->rows_per_block(type);
  std::vector<const int32_t*> cached_rows;
  cached_rows.reserve(block_ids.size());
  for (const int32_t id : block_ids) {
    if (id <= 0 || static_cast<uint32_t>(id) >= logical_capacity_ ||
        logical_states_[index][id] != 1) {
      continue;
    }
    cached_rows.emplace_back(physical_rows_[index].data() + id * width);
  }
  return slab_allocator_->reclaimable_slab_count(type, cached_rows);
}

size_t StaticKVBlockPool::num_free_blocks(BlockType type) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!uses_slabs()) {
    return free_slots_.size() / slots_per_block(type);
  }
  const size_t index = block_type_index(type);
  return slab_allocator_->num_free_blocks(type, free_ids_[index].size());
}

}  // namespace xllm
