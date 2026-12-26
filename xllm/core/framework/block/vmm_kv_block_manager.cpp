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

#include "core/framework/block/vmm_kv_block_manager.h"

#include <glog/logging.h>

#include <algorithm>

#include "core/common/metrics.h"
#include "core/kv_cache/prefix/prefix_cache_factory.h"

namespace xllm {

VmmKVBlockManager::VmmKVBlockManager(const Options& options,
                                     VmmKVPageAllocator& page_allocator,
                                     int32_t dp_rank)
    : BlockManager(options),
      page_allocator_(page_allocator),
      dp_rank_(dp_rank) {
  const size_t page_size = page_allocator.page_size();
  const int32_t block_size = options.block_size();
  const size_t block_mem_size = options.virtual_block_bytes();
  num_blocks_per_page_ =
      VmmKVPageState::get_num_blocks(page_size, block_mem_size);
  CHECK_EQ(page_size, num_blocks_per_page_ * block_mem_size);
  if (options.enable_prefix_cache()) {
    prefix_cache_ = create_prefix_cache(
        block_size, options.num_lookahead_tokens(), options.block_type());
  }
  LOG(INFO) << "VmmKVBlockManager initialized: "
            << "model_id=" << options_.model_id() << ", dp_rank=" << dp_rank_
            << ", page_size=" << page_size << ", block_size=" << block_size
            << ", block_mem_size=" << block_mem_size
            << ", num_blocks=" << options.num_blocks();
}

void VmmKVBlockManager::reserve_virtual_memory_padding_blocks() {
  // Reserve the first block as padding block for padding tokens
  auto padding_blocks = alloc_internal(1);
  if (padding_blocks.empty() || padding_blocks[0] != 0) {
    LOG(FATAL) << "Failed to reserve padding block, got "
               << (padding_blocks.empty() ? -1 : padding_blocks[0]);
  }
  padding_block_ = padding_blocks[0];
}

VmmKVBlockManager::~VmmKVBlockManager() {
  // Cached Block destructors call free(), which still needs the page states.
  prefix_cache_.reset();
  std::vector<int64_t> page_ids;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    page_ids.reserve(avail_pages_.size() + full_pages_.size());
    for (const auto& [page_id, page] : avail_pages_) {
      page_ids.emplace_back(page_id);
    }
    for (const auto& [page_id, page] : full_pages_) {
      page_ids.emplace_back(page_id);
    }
    avail_pages_.clear();
    full_pages_.clear();
  }

  if (!page_ids.empty() && page_allocator_.is_initialized()) {
    page_allocator_.free_kv_cache_pages(
        options_.model_id(), dp_rank_, page_ids);
  }
}

std::vector<int32_t> VmmKVBlockManager::alloc_internal(size_t need_size) {
  std::unique_lock<std::mutex> lock(mtx_);

  std::vector<int32_t> ret_index;
  ret_index.reserve(need_size);

  const std::string& model_id = options_.model_id();
  const size_t block_mem_size = options_.virtual_block_bytes();
  while (ret_index.size() < need_size) {
    const size_t remaining_need = need_size - ret_index.size();
    auto page_it = avail_pages_.begin();
    if (page_it == avail_pages_.end()) {
      // Mapping can wait for device RPCs or a lifecycle transition. Keep local
      // block queries and frees available while the allocator owns that work.
      lock.unlock();
      auto new_page = page_allocator_.alloc_kv_cache_page(model_id, dp_rank_);
      if (new_page == nullptr) {
        // Allocation is the authoritative live-budget check. Cache-only blocks
        // may be reclaimed without invalidating any active sequence's mapping.
        if (prefix_cache_) {
          std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
          AUTO_COUNTER(prefix_cache_latency_seconds_evict);
          if (prefix_cache_->evict(remaining_need) > 0) {
            lock.lock();
            continue;
          }
        }
        LOG_EVERY_N(ERROR, 1000)
            << "Failed to allocate new page for dp_rank=" << dp_rank_;
        // Return what we have allocated so far (caller should handle partial
        // allocation)
        return ret_index;
      }
      new_page->init(block_mem_size);
      lock.lock();
      num_avail_blocks_ += new_page->num_free_blocks();
      const int64_t page_id = new_page->page_id();
      page_it = avail_pages_.emplace(page_id, std::move(new_page)).first;
    }

    VmmKVPageState& page = *page_it->second;
    const std::vector<int64_t> allocated_indices = page.alloc(remaining_need);

    for (int64_t idx : allocated_indices) {
      ret_index.push_back(static_cast<int32_t>(idx));
    }

    if (page.full()) {
      full_pages_.insert(avail_pages_.extract(page_it));
    }
    num_avail_blocks_ -= allocated_indices.size();
  }
  return ret_index;
}

std::vector<Block> VmmKVBlockManager::allocate(size_t num_blocks,
                                               SlabPlacement* /*placement*/) {
  auto indices = alloc_internal(num_blocks);
  if (indices.size() != num_blocks) {
    free_blocks(indices);
    return {};
  }

  std::vector<Block> blocks;
  blocks.reserve(num_blocks);
  for (int32_t idx : indices) {
    blocks.emplace_back(idx, this);
  }
  return blocks;
}

void VmmKVBlockManager::free_blocks(absl::Span<const int32_t> indices) {
  if (indices.empty()) {
    return;
  }

  const std::string& model_id = options_.model_id();
  const size_t block_mem_size = options_.virtual_block_bytes();
  std::unordered_map<int64_t, std::vector<int64_t>> idx_dict;
  for (int32_t idx : indices) {
    const int64_t page_id =
        page_allocator_.get_virt_page_id(idx, block_mem_size);
    idx_dict[page_id].push_back(static_cast<int64_t>(idx));
  }
  std::vector<int64_t> pages_to_free;
  pages_to_free.reserve(idx_dict.size());
  std::unique_lock<std::mutex> lock(mtx_);

  for (int32_t idx : indices) {
    inactive_blocks_.erase(idx);
  }

  for (auto& [page_id, idxs] : idx_dict) {
    const auto full_it = full_pages_.find(page_id);
    const bool was_full = full_it != full_pages_.end();
    auto& pages = was_full ? full_pages_ : avail_pages_;
    const auto page_it = was_full ? full_it : pages.find(page_id);
    CHECK(page_it != pages.end())
        << "Page " << page_id << " not found in avail_pages or full_pages. "
        << "model_id: " << model_id << ", dp_rank: " << dp_rank_ << ", "
        << "avail_pages size: " << avail_pages_.size() << ", "
        << "full_pages size: " << full_pages_.size() << ", "
        << "block_mem_size: " << block_mem_size << ", "
        << "page_size: " << page_allocator_.page_size();

    VmmKVPageState& page = *page_it->second;
    page.free_batch(idxs);
    num_avail_blocks_ += idxs.size();

    if (page.empty()) {
      pages_to_free.push_back(page_id);
      num_avail_blocks_ -= page.num_free_blocks();
      pages.erase(page_it);
    } else if (was_full) {
      avail_pages_.insert(full_pages_.extract(page_it));
    }
  }

  lock.unlock();
  if (!pages_to_free.empty()) {
    page_allocator_.free_kv_cache_pages(model_id, dp_rank_, pages_to_free);
  }
}

void VmmKVBlockManager::deallocate(const Slice<Block>& blocks) {
  if (!prefix_cache_) {
    return;
  }
  std::lock_guard<std::mutex> lock(mtx_);
  for (const Block& block : blocks) {
    // One cache owner and the departing sequence remain. Additional sequence
    // or transfer owners must keep the block in active usage.
    if (block.is_valid() && block.ref_count() <= 2u) {
      inactive_blocks_.insert(block.id());
    }
  }
}

void VmmKVBlockManager::release(std::span<Block> blocks) {
  if (!prefix_cache_) {
    BlockManager::release(blocks);
    return;
  }
  std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
  for (Block& block : blocks) {
    if (block.is_valid() && block.ref_count() == 2u &&
        prefix_cache_->owns(block)) {
      deallocate({&block, /*size=*/1});
    }
    block = Block();
  }
}

void VmmKVBlockManager::free(int32_t block_id) { free_blocks({block_id}); }

std::vector<Block> VmmKVBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  if (!prefix_cache_) {
    return {};
  }
  std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
  AUTO_COUNTER(prefix_cache_latency_seconds_match);
  std::vector<Block> blocks = prefix_cache_->match(
      token_ids, existed_shared_blocks, mm_data, block_hashes, consumer);
  std::lock_guard<std::mutex> lock(mtx_);
  for (const Block& block : blocks) {
    inactive_blocks_.erase(block.id());
  }
  return blocks;
}

void VmmKVBlockManager::cache(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (prefix_cache_) {
    std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
    AUTO_COUNTER(prefix_cache_latency_seconds_insert);
    prefix_cache_->insert(token_ids,
                          blocks,
                          existed_shared_blocks_num,
                          mm_data,
                          block_hashes,
                          producer);
  }
}

void VmmKVBlockManager::cache(const std::vector<Block>& blocks,
                              std::vector<PrefixCacheEventData> event_data) {
  if (prefix_cache_) {
    std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
    AUTO_COUNTER(prefix_cache_latency_seconds_insert);
    prefix_cache_->insert(blocks, {}, std::move(event_data));
  }
}

size_t VmmKVBlockManager::num_blocks_in_prefix_cache() const {
  std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
  return prefix_cache_ ? prefix_cache_->num_blocks() : 0;
}

size_t VmmKVBlockManager::evict_prefix_cache(size_t num_blocks) {
  std::lock_guard<std::mutex> cache_lock(prefix_cache_mtx_);
  AUTO_COUNTER(prefix_cache_latency_seconds_evict);
  return prefix_cache_ ? prefix_cache_->evict(num_blocks) : 0;
}

size_t VmmKVBlockManager::num_free_blocks() const {
  // This legacy query includes handles reclaimable through prefix eviction.
  const auto capacity = block_capacity();
  return capacity.admission_blocks -
         std::min(capacity.admission_blocks, capacity.used_blocks);
}

size_t VmmKVBlockManager::num_used_blocks() const {
  std::lock_guard<std::mutex> lock(mtx_);
  size_t used_blocks = get_num_allocated_blocks() - inactive_blocks_.size();
  if (padding_block_.has_value()) {
    --used_blocks;
  }
  return used_blocks;
}

double VmmKVBlockManager::kv_cache_utilization() const {
  std::lock_guard<std::mutex> lock(mtx_);
  size_t total = num_total_blocks();
  size_t used_blocks = get_num_allocated_blocks() - inactive_blocks_.size();
  if (padding_block_.has_value()) {
    --total;
    --used_blocks;
  }
  if (total == 0) {
    return 0.0;
  }
  return static_cast<double>(used_blocks) / total;
}

size_t VmmKVBlockManager::num_total_blocks() const {
  return options_.num_blocks();
}

size_t VmmKVBlockManager::admission_capacity() const {
  return block_capacity().admission_blocks;
}

CacheBlockCapacity VmmKVBlockManager::capacity_snapshot() const {
  auto snapshot = block_capacity();
  snapshot.prefix_cached_blocks = num_blocks_in_prefix_cache();
  return snapshot;
}

CacheBlockCapacity VmmKVBlockManager::block_capacity() const {
  CacheBlockCapacity snapshot;
  snapshot.configured_blocks = num_total_blocks() - 1;
  size_t occupied_blocks;
  size_t mapped_blocks;
  size_t pending_padding_blocks;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    const size_t padding = padding_block_.has_value() ? 1 : 0;
    pending_padding_blocks = 1 - padding;
    occupied_blocks = get_num_allocated_blocks() - padding;
    snapshot.used_blocks = occupied_blocks - inactive_blocks_.size();
    mapped_blocks = occupied_blocks + num_avail_blocks_;
  }
  // Never hold the leaf lock while querying the live shared budget.
  const auto pages =
      page_allocator_.page_capacity(options_.model_id(), dp_rank_);
  snapshot.virtual_pages = CacheVirtualPageCapacity{
      .blocks_per_virtual_page = num_blocks_per_page_,
      .physical_pages_per_virtual_page = pages.physical_pages_per_virtual_page,
      .mapped_blocks = mapped_blocks,
      .reserved_virtual_pages = pages.reserved_virtual_pages,
      .available_physical_pages = pages.available_physical_pages,
      .pending_padding_blocks = pending_padding_blocks};
  const size_t backed_blocks =
      mapped_blocks + available_virtual_pages(pages) * num_blocks_per_page_;
  snapshot.admission_blocks =
      std::min(snapshot.configured_blocks,
               backed_blocks - std::min(backed_blocks, pending_padding_blocks));
  // Cache-only aliases require eviction and do not count as free handles.
  snapshot.free_blocks = snapshot.admission_blocks -
                         std::min(snapshot.admission_blocks, occupied_blocks);
  return snapshot;
}

size_t VmmKVBlockManager::get_num_allocated_blocks() const {
  return (full_pages_.size() + avail_pages_.size()) * num_blocks_per_page_ -
         num_avail_blocks_;
}

}  // namespace xllm
