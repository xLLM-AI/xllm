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

#include "core/kv_cache/block/shared_slab_allocator.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "core/kv_cache/layout/static_kv_layout.h"

namespace xllm {
namespace {

constexpr size_t kUnavailableSlab = std::numeric_limits<size_t>::max();

size_t divide_up(size_t count, size_t divisor) {
  return count / divisor + static_cast<size_t>(count % divisor != 0);
}

}  // namespace

SharedSlabAllocator::SharedSlabAllocator(const StaticKVLayout& layout)
    : slab_bytes_(layout.slab_bytes()),
      slice_bytes_(layout.slice_bytes()),
      bank_bytes_(layout.bank_bytes()),
      bank_count_(layout.bank_count()),
      full_layers_per_bank_(layout.full_layers_per_bank()),
      linear_layers_per_bank_(layout.linear_layers_per_bank()),
      linear_objects_per_state_(layout.linear_objects_per_state()),
      independent_linear_objects_(layout.draft_layer_count() > 0),
      object_capacities_{layout.objects_per_slab(KVCacheTensorRole::KEY),
                         layout.objects_per_slab(KVCacheTensorRole::CONV),
                         layout.objects_per_slab(KVCacheTensorRole::SSM)},
      num_reserved_slabs_(layout.num_reserved_slabs()),
      full_row_bytes_(layout.row_bytes(KVCacheTensorRole::KEY)),
      conv_row_bytes_(layout.row_bytes(KVCacheTensorRole::CONV)),
      ssm_row_bytes_(layout.row_bytes(KVCacheTensorRole::SSM)),
      checkpoint_stride_(layout.checkpoint_stride()),
      full_layers_(layout.full_layer_count()),
      linear_layers_(layout.linear_layer_count()),
      slabs_(layout.num_slabs()) {
  CHECK_GT(slabs_.size(), num_reserved_slabs_);
  CHECK_GT(full_layers_, 0u);
  CHECK_GT(linear_layers_, 0u);
  CHECK_GT(checkpoint_stride_, 0u);
  CHECK_LE(slabs_.size(),
           static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  // The layout already validates object geometry and arena byte arithmetic.
  CHECK_LE(full_layers_,
           std::numeric_limits<size_t>::max() / layout.full_pair_bytes());
  CHECK_LE(layout.ssm_bundle_bytes(),
           std::numeric_limits<size_t>::max() - conv_row_bytes_);
  CHECK_LE(linear_layers_,
           std::numeric_limits<size_t>::max() /
               (conv_row_bytes_ + layout.ssm_bundle_bytes()));
  CHECK_LE(linear_layers_, std::numeric_limits<size_t>::max() / 2);
  for (const SlabType type : {SlabType::KV, SlabType::CONV, SlabType::SSM}) {
    CHECK_LE(object_capacity(type),
             static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
    const size_t view_bytes =
        type == SlabType::KV ? bank_bytes_ : layout.bytes_used();
    CHECK_LE((view_bytes - object_bytes(type)) / object_row_bytes(type),
             static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  }
  free_slabs_.reserve(slabs_.size() - num_reserved_slabs_);
  for (size_t slab = slabs_.size(); slab > num_reserved_slabs_;) {
    --slab;
    free_slabs_.emplace_back(static_cast<uint32_t>(slab));
  }
}

size_t SharedSlabAllocator::object_bytes(SlabType type) const {
  switch (type) {
    case SlabType::KV:
      return 2 * full_layers_per_bank_ * full_row_bytes_;
    case SlabType::CONV:
      return conv_row_bytes_;
    case SlabType::SSM:
      return checkpoint_stride_ * ssm_row_bytes_;
    case SlabType::FREE:
      LOG(FATAL) << "A free slab has no object geometry";
      return 0;
  }
  LOG(FATAL) << "Unknown static cache slab type";
  return 0;
}

size_t SharedSlabAllocator::object_row_bytes(SlabType type) const {
  return type == SlabType::SSM
             ? ssm_row_bytes_
             : (type == SlabType::KV ? full_row_bytes_ : conv_row_bytes_);
}

size_t SharedSlabAllocator::object_capacity(SlabType type) const {
  return object_capacities_[static_cast<size_t>(type)];
}

uint32_t SharedSlabAllocator::slab_for_row(int32_t row, SlabType type) const {
  return static_cast<uint32_t>(
      (static_cast<size_t>(row) * object_row_bytes(type) % bank_bytes_) /
      slice_bytes_);
}

int32_t SharedSlabAllocator::object_row(uint32_t slab_id,
                                        uint32_t object,
                                        SlabType type,
                                        size_t bank) const {
  const size_t row_bytes = object_row_bytes(type);
  if (independent_linear_objects_ && type != SlabType::KV) {
    const size_t capacity = object_capacity(type) / bank_count_;
    bank += object / capacity;
    object = static_cast<uint32_t>(object % capacity);
  }
  const size_t bytes = bank * bank_bytes_ + slab_id * slice_bytes_;
  // Conv alignment depends on the absolute bank base, which need not be a
  // multiple of a Conv row. Keep the leading gap inside this bank's slice.
  const size_t row =
      divide_up(bytes, row_bytes) + object * (object_bytes(type) / row_bytes);
  CHECK_LE(row, static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  return static_cast<int32_t>(row);
}

int32_t SharedSlabAllocator::mirrored_row(int32_t row,
                                          SlabType type,
                                          size_t bank) const {
  const uint32_t slab_id = slab_for_row(row, type);
  const size_t first_row = static_cast<size_t>(object_row(slab_id, 0, type));
  const size_t rows_per_object = object_bytes(type) / object_row_bytes(type);
  const uint32_t object = static_cast<uint32_t>(
      (static_cast<size_t>(row) - first_row) / rows_per_object);
  return object_row(slab_id, object, type, bank);
}

void SharedSlabAllocator::remove_available_slab(uint32_t slab_id) {
  Slab& slab = slabs_[slab_id];
  if (slab.available_index == kUnavailableSlab) {
    return;
  }
  std::vector<uint32_t>& available =
      available_slabs_[static_cast<size_t>(slab.type)];
  const uint32_t moved = available.back();
  available[slab.available_index] = moved;
  slabs_[moved].available_index = slab.available_index;
  available.pop_back();
  slab.available_index = kUnavailableSlab;
}

int32_t SharedSlabAllocator::allocate_object(SlabType type,
                                             RequestPlacement* placement) {
  const size_t index = static_cast<size_t>(type);
  if (available_slabs_[index].empty()) {
    if (free_slabs_.empty()) {
      return -1;
    }
    const uint32_t slab_id = free_slabs_.back();
    free_slabs_.pop_back();
    Slab& slab = slabs_[slab_id];
    CHECK_EQ(slab.live_objects, 0u);
    slab.type = type;
    ++slab.generation;
    const size_t capacity = object_capacity(type);
    slab.free_objects.clear();
    slab.free_objects.reserve(capacity);
    for (size_t object = capacity; object > 0; --object) {
      slab.free_objects.emplace_back(static_cast<uint32_t>(object - 1));
    }
    available_object_counts_[index] += capacity;
    slab.available_index = available_slabs_[index].size();
    available_slabs_[index].emplace_back(slab_id);
  }
  uint32_t slab_id = available_slabs_[index].back();
  if (placement != nullptr) {
    const SlabAffinity& affinity = placement->recent_slabs[index];
    const Slab& preferred = slabs_[affinity.slab_id];
    if (preferred.type == type && preferred.generation == affinity.generation &&
        !preferred.free_objects.empty()) {
      slab_id = affinity.slab_id;
    } else if (slab_id == affinity.slab_id &&
               available_slabs_[index].size() > 1) {
      // Do not immediately return to a slab whose generation invalidated this
      // request's affinity. The global choice should make progress on another
      // available slab when one exists; the stale slab remains eligible after
      // the alternatives are exhausted.
      slab_id = available_slabs_[index][available_slabs_[index].size() - 2];
    }
    placement->recent_slabs[index] = {slab_id, slabs_[slab_id].generation};
  }
  Slab& slab = slabs_[slab_id];
  const uint32_t object = slab.free_objects.back();
  slab.free_objects.pop_back();
  --available_object_counts_[index];
  ++slab.live_objects;
  if (slab.free_objects.empty()) {
    remove_available_slab(slab_id);
  }
  return object_row(slab_id, object, type);
}

void SharedSlabAllocator::release_object(int32_t row, SlabType type) {
  const uint32_t slab_id = slab_for_row(row, type);
  CHECK_GE(slab_id, num_reserved_slabs_);
  Slab& slab = slabs_[slab_id];
  CHECK(slab.type == type);
  CHECK_GT(slab.live_objects, 0u);
  const size_t bank =
      independent_linear_objects_ && type != SlabType::KV
          ? static_cast<size_t>(row) * object_row_bytes(type) / bank_bytes_
          : 0;
  const size_t first_row =
      static_cast<size_t>(object_row(slab_id, 0, type, bank));
  const size_t row_offset = static_cast<size_t>(row) - first_row;
  const size_t rows_per_object = object_bytes(type) / object_row_bytes(type);
  CHECK_EQ(row_offset % rows_per_object, 0u);
  const bool was_full = slab.free_objects.empty();
  const size_t bank_objects =
      independent_linear_objects_ && type != SlabType::KV
          ? bank * (object_capacity(type) / bank_count_)
          : 0;
  slab.free_objects.emplace_back(
      static_cast<uint32_t>(bank_objects + row_offset / rows_per_object));
  ++available_object_counts_[static_cast<size_t>(type)];
  --slab.live_objects;
  if (slab.live_objects == 0) {
    remove_available_slab(slab_id);
    available_object_counts_[static_cast<size_t>(type)] -=
        slab.free_objects.size();
    slab.type = SlabType::FREE;
    slab.free_objects.clear();
    free_slabs_.emplace_back(slab_id);
    return;
  }
  if (was_full) {
    std::vector<uint32_t>& available =
        available_slabs_[static_cast<size_t>(type)];
    slab.available_index = available.size();
    available.emplace_back(slab_id);
  }
}

size_t SharedSlabAllocator::available_objects(SlabType type) const {
  return available_object_counts_[static_cast<size_t>(type)];
}

std::vector<int32_t> SharedSlabAllocator::allocate(size_t num_blocks,
                                                   BlockType type,
                                                   const void* placement_hint) {
  const size_t width = objects_per_block(type);
  CHECK_LE(num_blocks, std::numeric_limits<size_t>::max() / width);
  RequestPlacement placement;
  if (placement_hint != nullptr) {
    const auto existing = request_placements_.find(placement_hint);
    if (existing != request_placements_.end()) {
      placement = existing->second;
    }
  }
  std::vector<int32_t> rows;
  rows.reserve(num_blocks * width);
  for (size_t object = 0; object < num_blocks * width; ++object) {
    const SlabType slab_type =
        type == BlockType::KV
            ? SlabType::KV
            : (object % 2 == 0 ? SlabType::CONV : SlabType::SSM);
    const int32_t row = allocate_object(
        slab_type, placement_hint == nullptr ? nullptr : &placement);
    if (row < 0) {
      for (size_t allocated = 0; allocated < rows.size(); ++allocated) {
        const SlabType allocated_type =
            type == BlockType::KV
                ? SlabType::KV
                : (allocated % 2 == 0 ? SlabType::CONV : SlabType::SSM);
        release_object(rows[allocated], allocated_type);
      }
      return {};
    }
    rows.emplace_back(row);
  }
  if (placement_hint != nullptr && num_blocks > 0) {
    placement.owned_blocks += num_blocks;
    request_placements_.insert_or_assign(placement_hint, placement);
  }
  owned_bytes_ += num_blocks * bytes_per_block(type);
  return rows;
}

void SharedSlabAllocator::release(BlockType type,
                                  const int32_t* block_rows,
                                  const void* placement_hint) {
  const size_t objects = objects_per_block(type);
  for (size_t object = 0; object < objects; ++object) {
    const SlabType slab_type =
        type == BlockType::KV
            ? SlabType::KV
            : (object % 2 == 0 ? SlabType::CONV : SlabType::SSM);
    release_object(block_rows[object], slab_type);
  }
  owned_bytes_ -= bytes_per_block(type);
  if (placement_hint == nullptr) {
    return;
  }
  auto placement = request_placements_.find(placement_hint);
  CHECK(placement != request_placements_.end());
  CHECK_GT(placement->second.owned_blocks, 0u);
  if (--placement->second.owned_blocks == 0) {
    request_placements_.erase(placement);
  }
}

void SharedSlabAllocator::write_block_rows(BlockType type,
                                           const int32_t* object_rows,
                                           int32_t* block_rows) const {
  if (type == BlockType::KV) {
    std::fill_n(block_rows, full_layers_, object_rows[0]);
    return;
  }
  if (independent_linear_objects_) {
    std::copy_n(object_rows, rows_per_block(type), block_rows);
    return;
  }
  for (size_t layer = 0; layer < linear_layers_; ++layer) {
    const size_t bank = layer / linear_layers_per_bank_;
    const size_t source = 2 * (layer % linear_layers_per_bank_);
    block_rows[2 * layer] =
        mirrored_row(object_rows[source], SlabType::CONV, bank);
    block_rows[2 * layer + 1] =
        mirrored_row(object_rows[source + 1], SlabType::SSM, bank);
  }
}

size_t SharedSlabAllocator::objects_per_block(BlockType type) const {
  CHECK(type == BlockType::KV || type == BlockType::LINEAR);
  return type == BlockType::KV ? 1 : 2 * linear_objects_per_state_;
}

size_t SharedSlabAllocator::rows_per_block(BlockType type) const {
  CHECK(type == BlockType::KV || type == BlockType::LINEAR);
  return type == BlockType::KV ? full_layers_ : 2 * linear_layers_;
}

size_t SharedSlabAllocator::bytes_per_block(BlockType type) const {
  CHECK(type == BlockType::KV || type == BlockType::LINEAR);
  return type == BlockType::KV
             ? bank_count_ * object_bytes(SlabType::KV)
             : linear_layers_ * (conv_row_bytes_ + object_bytes(SlabType::SSM));
}

size_t SharedSlabAllocator::num_total_bytes() const {
  return (slabs_.size() - num_reserved_slabs_) * slab_bytes_;
}

size_t SharedSlabAllocator::num_free_bytes() const {
  return num_total_bytes() - owned_bytes_;
}

size_t SharedSlabAllocator::num_free_blocks(BlockType type,
                                            size_t limit) const {
  if (type == BlockType::KV) {
    const size_t objects = available_objects(SlabType::KV) +
                           free_slabs_.size() * object_capacity(SlabType::KV);
    return std::min(limit, objects);
  }
  CHECK(type == BlockType::LINEAR);
  const size_t conv_available = available_objects(SlabType::CONV);
  const size_t ssm_available = available_objects(SlabType::SSM);
  size_t lower = 0;
  size_t upper = limit;
  while (lower < upper) {
    const size_t count = lower + (upper - lower + 1) / 2;
    const size_t objects = count * linear_objects_per_state_;
    const size_t conv_needed =
        objects > conv_available ? objects - conv_available : 0;
    const size_t ssm_needed =
        objects > ssm_available ? objects - ssm_available : 0;
    const size_t slabs_needed =
        divide_up(conv_needed, object_capacity(SlabType::CONV)) +
        divide_up(ssm_needed, object_capacity(SlabType::SSM));
    if (slabs_needed <= free_slabs_.size()) {
      lower = count;
    } else {
      upper = count - 1;
    }
  }
  return lower;
}

size_t SharedSlabAllocator::reclaimable_slab_count(
    BlockType type,
    const std::vector<const int32_t*>& block_rows) const {
  std::unordered_map<uint32_t, size_t> candidate_objects;
  for (const int32_t* rows : block_rows) {
    const size_t objects = objects_per_block(type);
    for (size_t object = 0; object < objects; ++object) {
      const SlabType slab_type =
          type == BlockType::KV
              ? SlabType::KV
              : (object % 2 == 0 ? SlabType::CONV : SlabType::SSM);
      const int32_t row = rows[object];
      const uint32_t slab_id = slab_for_row(row, slab_type);
      ++candidate_objects[slab_id];
    }
  }
  size_t reclaimable = 0;
  for (const auto& [slab_id, objects] : candidate_objects) {
    reclaimable += objects == slabs_[slab_id].live_objects;
  }
  return reclaimable;
}

}  // namespace xllm
