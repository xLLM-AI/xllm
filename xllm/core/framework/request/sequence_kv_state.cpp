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

#include "core/framework/request/sequence_kv_state.h"

#include <algorithm>
#include <iterator>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/layout/cache_table_layout.h"

namespace xllm {

const CachePartitionId& KVCacheState::partition_id(BlockType type) const {
  const auto it = legacy_bindings_.find(type);
  return it == legacy_bindings_.end() ? legacy_cache_partition_id(type)
                                      : it->second;
}

const CachePartitionId& KVCacheState::writable_partition_id(BlockType type) {
  const CachePartitionId& id = partition_id(type);
  retentions_.try_emplace(id, legacy_cache_retention(type));
  legacy_bindings_.try_emplace(type, id);
  return partition_id(type);
}

void KVCacheState::bind_partition(const CachePartitionId& id,
                                  CacheRetention retention,
                                  std::optional<BlockType> legacy_type) {
  if (legacy_type.has_value()) {
    const CachePartitionId previous = partition_id(*legacy_type);
    if (!(previous == id)) {
      const auto binding = legacy_bindings_.find(*legacy_type);
      CHECK(binding == legacy_bindings_.end() ||
            binding->second == legacy_cache_partition_id(*legacy_type))
          << "Cannot rebind an active model's worker cache slot";
      // Legacy callers can populate a sequence before its manager sees it.
      // Move those handles and cursors; never duplicate ownership.
      auto rekey = [&](auto& table) {
        auto node = table.extract(previous);
        if (!node.empty()) {
          CHECK(!table.contains(id));
          node.key() = id;
          table.insert(std::move(node));
        }
      };
      rekey(composite_blocks_);
      rekey(released_prefix_);
      rekey(block_sizes_);
      rekey(num_owned_shared_blocks_);
      rekey(num_cached_blocks_);
      rekey(restore_tokens_);
      retentions_.erase(previous);
    }
    legacy_bindings_.insert_or_assign(*legacy_type, id);
  }
  const auto [it, inserted] = retentions_.try_emplace(id, retention);
  CHECK(inserted || it->second == retention);
}

SequenceCacheView KVCacheState::view(const CachePartitionId& id) const {
  SequenceCacheView result;
  const Slice<Block> bs = blocks(id);
  result.logical_blocks = bs.size();
  result.resident_blocks = std::ranges::count_if(
      bs, [](const Block& block) { return block.is_valid(); });
  const auto stride = block_sizes_.find(id);
  result.token_stride = stride == block_sizes_.end() ? 0 : stride->second;
  result.shared_logical_blocks = shared_blocks_num(id);
  result.published_logical_blocks = num_cached_blocks(id);
  const auto restore = restore_tokens_.find(id);
  if (restore != restore_tokens_.end() && result.shared_logical_blocks > 0 &&
      result.shared_logical_blocks <= bs.size() &&
      bs[result.shared_logical_blocks - 1].is_valid()) {
    result.restore_tokens = restore->second;
  }
  return result;
}

void KVCacheState::truncate_blocks(const CachePartitionId& id,
                                   size_t logical_end) {
  auto it = composite_blocks_.find(id);
  CHECK(it != composite_blocks_.end());
  CHECK_LE(logical_end, it->second.size());
  if (logical_end == it->second.size()) {
    return;
  }
  const bool removed_restore = logical_end < shared_blocks_num(id);
  std::vector<Block> suffix;
  suffix.reserve(it->second.size() - logical_end);
  std::move(it->second.begin() + logical_end,
            it->second.end(),
            std::back_inserter(suffix));
  it->second.resize(logical_end);
  if (auto prefix = released_prefix_.find(id);
      prefix != released_prefix_.end()) {
    prefix->second = std::min(prefix->second, logical_end);
  }
  Block::release(std::move(suffix));
  num_owned_shared_blocks_[id] = std::min(shared_blocks_num(id), logical_end);
  const auto retention = retentions_.find(id);
  if (retention == retentions_.end() ||
      retention->second != CacheRetention::RECURRENT) {
    num_cached_blocks_[id] = std::min(num_cached_blocks(id), logical_end);
  }
  if (removed_restore) {
    remember_restore_point(id, it->second, shared_blocks_num(id));
  }
}

void KVCacheState::release_blocks_before(const CachePartitionId& id,
                                         size_t logical_end) {
  auto it = composite_blocks_.find(id);
  CHECK(it != composite_blocks_.end());
  CHECK_LE(logical_end, it->second.size());
  std::vector<Block> released;
  auto& begin = released_prefix_[id];
  if (logical_end <= begin) {
    return;
  }
  released.reserve(logical_end - begin);
  std::move(it->second.begin() + begin,
            it->second.begin() + logical_end,
            std::back_inserter(released));
  begin = logical_end;
  Block::release(std::move(released));
}

void KVCacheState::set_kv_cache_tokens_num(size_t num) {
  kv_cache_tokens_num_ = num;
}

void KVCacheState::incr_kv_cache_tokens_num(size_t num) {
  CHECK(kv_cache_tokens_num_ + num <= current_max_tokens_capacity());
  kv_cache_tokens_num_ += num;
}

Slice<Block> KVCacheState::blocks(const CachePartitionId& id) const {
  const auto it = composite_blocks_.find(id);
  return it == composite_blocks_.end() ? Slice<Block>{}
                                       : Slice<Block>(it->second);
}

std::vector<Block>* KVCacheState::mutable_blocks(const CachePartitionId& id) {
  released_prefix_.erase(id);
  return &composite_blocks_[id];
}

size_t KVCacheState::num_blocks(const CachePartitionId& id) const {
  const auto it = composite_blocks_.find(id);
  return it == composite_blocks_.end() ? 0 : it->second.size();
}

bool KVCacheState::has_any_blocks() const {
  return std::ranges::any_of(composite_blocks_, [this](const auto& entry) {
    const auto retention = retentions_.find(entry.first);
    const CacheRetention kind = retention == retentions_.end()
                                    ? CacheRetention::HISTORY
                                    : retention->second;
    return !entry.second.empty() &&
           (kind == CacheRetention::HISTORY || kind == CacheRetention::WINDOW);
  });
}

void KVCacheState::append_flat_kv_slots(size_t first_token,
                                        std::vector<int32_t>& slots) const {
  const auto& id = partition_id(/*type=*/BlockType::KV);
  const auto it = composite_blocks_.find(id);
  CHECK(it != composite_blocks_.end() && !it->second.empty())
      << "no cache blocks available";
  const std::vector<Block>& bs = it->second;
  const size_t block_size = block_sizes_.at(id);
  for (size_t token = first_token; token < kv_cache_tokens_num_; ++token) {
    const int32_t block_id = bs[token / block_size].id();
    const int32_t block_offset = token % block_size;
    slots.push_back(block_id * block_size + block_offset);
  }
}

void KVCacheState::add_blocks(const CachePartitionId& id,
                              const std::vector<Block>& new_blocks) {
  remember_block_size(id, new_blocks);
  std::vector<Block>& bs = composite_blocks_[id];
  bs.insert(bs.end(), new_blocks.begin(), new_blocks.end());
}

void KVCacheState::retain_recurrent_source(const CachePartitionId& id) {
  auto& slots = composite_blocks_[id];
  if (slots.size() <= 1) {
    return;
  }
  const bool shared_source = shared_blocks_num(id) == slots.size();
  for (Block& slot : std::span<Block>(slots).first(slots.size() - 1)) {
    if (BlockManager* manager = slot.manager()) {
      manager->release(std::span<Block>(&slot, /*count=*/1));
    }
  }
  slots.front() = std::move(slots.back());
  slots.resize(1);
  set_shared_blocks_num(id, shared_source ? 1 : 0);
}

void KVCacheState::append_window_blocks(
    const CachePartitionId& id,
    size_t skipped_blocks,
    std::span<const size_t> recycled_positions,
    std::vector<Block>&& live_blocks) {
  remember_block_size(id, live_blocks);
  auto& blocks = composite_blocks_[id];
  for (size_t index : recycled_positions) {
    Block& source = blocks[index];
    source.manager()->release(std::span<Block>(&source, 1));
  }
  if (skipped_blocks > 0) {
    blocks.reserve(blocks.size() + skipped_blocks + live_blocks.size());
    blocks.resize(blocks.size() + skipped_blocks);
  }
  blocks.insert(blocks.end(),
                std::make_move_iterator(live_blocks.begin()),
                std::make_move_iterator(live_blocks.end()));
}

void KVCacheState::remember_block_size(const CachePartitionId& id,
                                       const std::vector<Block>& blocks) {
  for (const Block& block : blocks) {
    if (!block.is_valid()) {
      continue;
    }
    const auto [it, inserted] = block_sizes_.emplace(id, block.size());
    CHECK(inserted || it->second == block.size())
        << "block size changed for cache type " << id.model_id << ":"
        << id.ordinal;
    return;
  }
}

void KVCacheState::remember_restore_point(const CachePartitionId& id,
                                          const std::vector<Block>& bs,
                                          size_t shared) {
  restore_tokens_.erase(id);
  const auto retention = retentions_.find(id);
  if (retention == retentions_.end() ||
      retention->second != CacheRetention::RECURRENT) {
    return;
  }
  for (size_t index = shared; index > 0; --index) {
    if (bs[index - 1].is_valid()) {
      restore_tokens_[id] = index * bs[index - 1].size();
      return;
    }
  }
}

void KVCacheState::set_shared_blocks_num(const CachePartitionId& id,
                                         size_t num) {
  CHECK_LE(num, num_blocks(id));
  num_owned_shared_blocks_[id] = static_cast<uint32_t>(num);
  if (num == 0) {
    restore_tokens_.erase(id);
  }
}

void KVCacheState::erase_blocks(const CachePartitionId& id) {
  restore_tokens_.erase(id);
  released_prefix_.erase(id);
  composite_blocks_.erase(id);
  block_sizes_.erase(id);
  num_owned_shared_blocks_.erase(id);
  num_cached_blocks_.erase(id);
}

std::vector<Block> KVCacheState::take_blocks(const CachePartitionId& id) {
  restore_tokens_.erase(id);
  auto it = composite_blocks_.find(id);
  if (it == composite_blocks_.end()) {
    num_owned_shared_blocks_.erase(id);
    num_cached_blocks_.erase(id);
    block_sizes_.erase(id);
    return {};
  }
  std::vector<Block> blocks = std::move(it->second);
  released_prefix_.erase(id);
  composite_blocks_.erase(it);
  block_sizes_.erase(id);
  num_owned_shared_blocks_.erase(id);
  num_cached_blocks_.erase(id);
  return blocks;
}

size_t KVCacheState::shared_blocks_num(const CachePartitionId& id) const {
  const auto it = num_owned_shared_blocks_.find(id);
  return it == num_owned_shared_blocks_.end() ? 0 : it->second;
}

size_t KVCacheState::shared_tokens_num() const {
  if (exact_shared_tokens_.has_value()) {
    return *exact_shared_tokens_;
  }
  // Shared token count is a sequence-level value: shared_blocks * block_size
  // is the same across cache-bearing block types by construction (composite
  // trim keeps every leaf aligned to a common safe_hit). Read it off any type
  // that carries shared blocks. Use the first VALID block in the vector for
  // block_size -- vec[0] may be an invalid placeholder in the gap-tolerant
  // SWA case (last_hit at position K, vec_len = K+1, positions [0..K-1] may
  // include invalid placeholders), and reading .size() off an invalid Block
  // returns 0.
  for (const auto& [type, shared] : num_owned_shared_blocks_) {
    if (shared == 0) {
      continue;
    }
    const Slice<Block> bs = blocks(type);
    for (const auto& b : bs) {
      if (b.is_valid()) {
        return static_cast<size_t>(shared) * b.size();
      }
    }
  }
  return 0;
}

void KVCacheState::mount_shared_history(const CachePartitionId& id,
                                        std::vector<Block>&& shared_blocks) {
  remember_block_size(id, shared_blocks);
  released_prefix_.erase(id);
  auto& blocks = composite_blocks_[id];
  auto& shared = num_owned_shared_blocks_[id];
  const size_t num_shared_blocks = shared_blocks.size();
  if (blocks.empty()) {
    blocks = std::move(shared_blocks);
  } else {
    const size_t replacement_end = std::min(num_shared_blocks, blocks.size());
    // Capacity may extend beyond readable KV. Replace only the newly reusable
    // prefix, keeping the private tail available for the next forward.
    for (size_t index = shared; index < replacement_end; ++index) {
      Block& block = blocks[index];
      if (BlockManager* manager = block.manager()) {
        manager->release(std::span<Block>(&block, /*count=*/1));
      }
      block = std::move(shared_blocks[index]);
    }
    blocks.reserve(std::max(blocks.size(), num_shared_blocks));
    for (size_t index = blocks.size(); index < num_shared_blocks; ++index) {
      blocks.emplace_back(std::move(shared_blocks[index]));
    }
  }
  shared = num_shared_blocks;
  num_cached_blocks_[id] = std::max(num_cached_blocks(id), num_shared_blocks);
  // Duplicate aliases must stop counting as active usage.
  Block::release(std::move(shared_blocks));
}

void KVCacheState::mount_composite_shared(const CachePartitionId& id,
                                          std::vector<Block>&& shared_blocks) {
  if (shared_blocks.empty()) {
    return;
  }
  remember_block_size(id, shared_blocks);
  std::vector<Block>& bs = composite_blocks_[id];
  CHECK(bs.empty()) << "mount_composite_shared: existing blocks under type "
                    << id.model_id << ":" << id.ordinal;
  const size_t count = shared_blocks.size();
  remember_restore_point(id, shared_blocks, count);
  released_prefix_.erase(id);
  bs = std::move(shared_blocks);
  num_owned_shared_blocks_[id] = static_cast<uint32_t>(count);
  // The probe vector length is the actual matched logical reach for this
  // state and BlockType. For SWA it may include invalid placeholders before
  // the deepest hit; insert() uses this as a position cursor, not as a count
  // of valid physical blocks.
  num_cached_blocks_[id] = count;
}

void KVCacheState::replace_composite_blocks(const CachePartitionId& id,
                                            std::vector<Block>&& blocks,
                                            size_t num_shared_blocks,
                                            size_t cache_publish_cursor) {
  CHECK_LE(num_shared_blocks, blocks.size());
  CHECK_LE(cache_publish_cursor, blocks.size());
  remember_block_size(id, blocks);
  remember_restore_point(id, blocks, num_shared_blocks);
  released_prefix_.erase(id);
  composite_blocks_[id] = std::move(blocks);
  num_owned_shared_blocks_[id] = static_cast<uint32_t>(num_shared_blocks);
  num_cached_blocks_[id] = cache_publish_cursor;
}

size_t KVCacheState::num_cached_blocks(const CachePartitionId& id) const {
  const auto it = num_cached_blocks_.find(id);
  return it == num_cached_blocks_.end() ? 0 : it->second;
}

void KVCacheState::set_num_cached_blocks(const CachePartitionId& id, size_t n) {
  num_cached_blocks_[id] = n;
}

size_t KVCacheState::current_max_tokens_capacity() const {
  size_t capacity = 0;
  for (const auto& [id, blocks] : composite_blocks_) {
    const auto retention = retentions_.find(id);
    if (blocks.empty() || (retention != retentions_.end() &&
                           retention->second != CacheRetention::HISTORY)) {
      continue;
    }
    const size_t partition_capacity = blocks.size() * block_sizes_.at(id);
    capacity = capacity == 0 ? partition_capacity
                             : std::min(capacity, partition_capacity);
  }
  return capacity;
}

Slice<Block> KVCacheState::secondary_window_blocks() const {
  const auto* decoder =
      cache_tables_ ? cache_tables_->decoder_window() : nullptr;
  return decoder ? blocks(decoder->partition_id) : Slice<Block>{};
}

bool KVCacheState::has_multi_block_export() const {
  return std::ranges::any_of(kMultiBlockExportOrder, [this](BlockType type) {
    return num_blocks(type) != 0;
  });
}

int32_t KVCacheState::get_embedding_block_id() const {
  const Slice<Block> bs = blocks(BlockType::EMBEDDING);
  return bs.empty() || !bs[0].is_valid() ? -1 : bs[0].id();
}

int32_t KVCacheState::get_linear_block_id() const {
  const Slice<Block> bs = blocks(BlockType::LINEAR);
  return bs.empty() || !bs.back().is_valid() ? -1 : bs.back().id();
}

std::vector<PDCacheTransfer::Partition> KVCacheState::pd_partitions() const {
  std::vector<PDCacheTransfer::Partition> partitions;
  partitions.reserve(legacy_bindings_.size());
  const auto append = [&](BlockType type) {
    const auto& id = partition_id(type);
    const auto table = blocks(id);
    if (!table.empty() || type == BlockType::KV) {
      partitions.push_back({id, type, table, shared_blocks_num(id)});
    }
  };
  if (has_multi_block_export()) {
    for (const BlockType type : kMultiBlockExportOrder) {
      append(type);
    }
  } else {
    append(BlockType::KV);
  }
  append(BlockType::LINEAR);
  append(BlockType::EMBEDDING);
  return partitions;
}

void KVCacheState::start_pd_send(TransferKVInfo info) {
  CHECK(pd_transfer_ == nullptr);
  pd_transfer_ = std::make_shared<PDCacheTransfer>(std::move(info));
}

void KVCacheState::start_pd_receive(size_t target_tokens) {
  CHECK(pd_transfer_ == nullptr);
  const auto partitions = pd_partitions();
  pd_transfer_ = std::make_shared<PDCacheTransfer>(
      target_tokens, partitions, retain_blocks());
}

PDCacheTransfer::Chunk KVCacheState::prepare_pd_push(uint32_t seq_len,
                                                     uint32_t kv_split_size) {
  const auto partitions = pd_partitions();
  return pd_transfer_->build_push(
      partitions, seq_len, kv_split_size, retain_blocks());
}

std::shared_ptr<KVCacheBlockLease> KVCacheState::retain_blocks() const {
  size_t block_count = 0;
  for (const auto& [id, blocks] : composite_blocks_) {
    block_count += blocks.size();
  }
  std::vector<Block> retained_blocks;
  retained_blocks.reserve(block_count);
  for (const auto& [id, blocks] : composite_blocks_) {
    for (const Block& block : blocks) {
      if (block.is_valid()) {
        retained_blocks.emplace_back(block);
      }
    }
  }
  if (retained_blocks.empty()) {
    return nullptr;
  }
  return std::make_shared<KVCacheBlockLease>(std::move(retained_blocks));
}

void KVCacheState::collect_virtual_blocks(
    std::vector<Slice<Block>>& ranges) const {
  for (const auto& [id, blocks] : composite_blocks_) {
    if (blocks.empty()) {
      continue;
    }
    // Histories are contiguous. A sparse window may start with restore gaps
    // or retired positions, and an unwritten decoder may consist only of gaps.
    const auto& last = blocks.back();
    const auto* manager = last.manager();
    if (!manager || !manager->options().enable_vmm_kvcache()) {
      continue;
    }
    if (manager->cache_retention() == CacheRetention::HISTORY) {
      ranges.emplace_back(blocks);
    } else if (manager->cache_retention() == CacheRetention::WINDOW ||
               manager->cache_retention() == CacheRetention::RECURRENT) {
      size_t begin = blocks.size();
      while (begin && blocks[begin - 1].is_valid()) {
        --begin;
      }
      ranges.emplace_back(blocks.data() + begin, blocks.size() - begin);
    }
  }
}

void KVCacheState::reset() {
  if (pd_transfer_) {
    pd_transfer_->retire();
    pd_transfer_.reset();
  }
  prefix_producer_.reset();
  prefix_consumer_.reset();
  slab_placement_ = {};
  kv_cache_tokens_num_ = 0;
  prefix_cache_matched_ = false;
  restore_tokens_.clear();
  num_owned_shared_blocks_.clear();
  num_cached_blocks_.clear();
  for (auto& [type, blocks] : composite_blocks_) {
    Block::release(std::move(blocks));
  }
  composite_blocks_.clear();
  released_prefix_.clear();
  block_sizes_.clear();
  exact_shared_tokens_.reset();
  swa_replay_start_.reset();
}

Slice<Block> KVCacheState::blocks(BlockType type) const {
  return blocks(partition_id(type));
}
std::vector<Block>* KVCacheState::mutable_blocks(BlockType type) {
  return mutable_blocks(writable_partition_id(type));
}
size_t KVCacheState::num_blocks(BlockType type) const {
  return num_blocks(partition_id(type));
}
void KVCacheState::append_pinned_blocks(
    std::vector<Block>& pinned,
    std::optional<BlockType> excluded_type) const {
  const CachePartitionId* excluded_partition =
      excluded_type ? &partition_id(*excluded_type) : nullptr;
  for (const auto& [id, blocks] : composite_blocks_) {
    if (excluded_partition != nullptr && id == *excluded_partition) {
      continue;
    }
    const auto prefix = released_prefix_.find(id);
    const size_t first = prefix == released_prefix_.end() ? 0 : prefix->second;
    for (size_t i = first; i < blocks.size(); ++i) {
      const auto& block = blocks[i];
      if (block.is_valid()) {
        pinned.emplace_back(block, /*pin_block=*/true);
      }
    }
  }
}

void KVCacheState::add_blocks(BlockType type,
                              const std::vector<Block>& blocks) {
  add_blocks(writable_partition_id(type), blocks);
}
void KVCacheState::mount_composite_shared(BlockType type,
                                          std::vector<Block>&& blocks) {
  mount_composite_shared(writable_partition_id(type), std::move(blocks));
}
void KVCacheState::replace_composite_blocks(BlockType type,
                                            std::vector<Block>&& blocks,
                                            size_t shared,
                                            size_t published) {
  replace_composite_blocks(
      writable_partition_id(type), std::move(blocks), shared, published);
}
void KVCacheState::set_shared_blocks_num(BlockType type, size_t num) {
  set_shared_blocks_num(writable_partition_id(type), num);
}
void KVCacheState::erase_blocks(BlockType type) {
  erase_blocks(partition_id(type));
}
std::vector<Block> KVCacheState::take_blocks(BlockType type) {
  return take_blocks(partition_id(type));
}
size_t KVCacheState::shared_blocks_num(BlockType type) const {
  return shared_blocks_num(partition_id(type));
}
size_t KVCacheState::num_cached_blocks(BlockType type) const {
  return num_cached_blocks(partition_id(type));
}
void KVCacheState::set_num_cached_blocks(BlockType type, size_t n) {
  set_num_cached_blocks(writable_partition_id(type), n);
}

}  // namespace xllm
