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

#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace xllm {

VmmKVPageAllocatorImpl::VmmKVPageAllocatorImpl(KVCachePageBudget& page_budget,
                                               KVCachePageMapper& page_mapper)
    : page_budget_(page_budget), page_mapper_(page_mapper) {}

VmmKVPageAllocatorImpl::~VmmKVPageAllocatorImpl() { shutdown(); }

size_t VmmKVPageAllocatorImpl::DpGroupPages::num_unmapped_virt_pages(
    size_t num_total_virt_pages) const {
  return retry_virt_page_list.size() +
         (num_total_virt_pages - next_fresh_virt_page_id) +
         recycled_virt_page_list.size();
}

int64_t VmmKVPageAllocatorImpl::DpGroupPages::take_free_virt_page(
    size_t num_total_virt_pages) {
  if (!retry_virt_page_list.empty()) {
    int64_t page_id = retry_virt_page_list.front();
    retry_virt_page_list.pop_front();
    return page_id;
  }
  if (next_fresh_virt_page_id < num_total_virt_pages) {
    return static_cast<int64_t>(next_fresh_virt_page_id++);
  }
  CHECK(!recycled_virt_page_list.empty());
  int64_t page_id = recycled_virt_page_list.front();
  recycled_virt_page_list.pop_front();
  return page_id;
}

void VmmKVPageAllocatorImpl::DpGroupPages::restore_free_virt_pages(
    std::span<const int64_t> virtual_page_ids) {
  retry_virt_page_list.insert(retry_virt_page_list.begin(),
                              virtual_page_ids.begin(),
                              virtual_page_ids.end());
}

void VmmKVPageAllocatorImpl::DpGroupPages::recycle_free_virt_pages(
    const std::vector<int64_t>& virtual_page_ids) {
  recycled_virt_page_list.insert(recycled_virt_page_list.end(),
                                 virtual_page_ids.begin(),
                                 virtual_page_ids.end());
}

void VmmKVPageAllocatorImpl::shutdown() {
  std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
  {
    std::lock_guard<std::mutex> lock(mtx_);
    shutting_down_ = true;
    prealloc_running_ = false;
    cond_.notify_all();
  }
  if (prealloc_thread_ && prealloc_thread_->joinable()) {
    prealloc_thread_->join();
  }
  std::unique_lock<std::mutex> lock(mtx_);
  cond_.wait(lock, [this] {
    return std::all_of(
        model_states_.begin(), model_states_.end(), [](const auto& item) {
          return item.second.pending_map_ops == 0;
        });
  });
}

void VmmKVPageAllocatorImpl::init(size_t total_pages,
                                  size_t page_size,
                                  int32_t dp_size,
                                  bool enable_prealloc,
                                  size_t max_reserved_pages) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (initialized_) {
    LOG(WARNING) << "VmmKVPageAllocatorImpl already initialized";
    return;
  }
  CHECK_GT(page_size, 0);
  CHECK_LE(page_size, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  CHECK_GT(dp_size, 0);
  CHECK_LE(max_reserved_pages, kMaxReservedPages);
  total_pages_ = total_pages;
  page_size_ = page_size;
  dp_size_ = dp_size;
  max_reserved_pages_ = max_reserved_pages;
  enable_prealloc_ = enable_prealloc && max_reserved_pages_ > 0;
  initialized_ = true;
}

bool VmmKVPageAllocatorImpl::is_initialized() const {
  std::lock_guard<std::mutex> lock(mtx_);
  return initialized_;
}

VmmKVPageAllocatorImpl::ModelState* VmmKVPageAllocatorImpl::add_model_locked(
    const std::string& model_id,
    int64_t num_layers) {
  CHECK(initialized_) << "VmmKVPageAllocatorImpl not initialized";
  CHECK(!shutting_down_) << "VmmKVPageAllocatorImpl is shutting down";
  CHECK_GT(num_layers, 0);
  CHECK_LE(static_cast<uint64_t>(num_layers),
           std::numeric_limits<size_t>::max() / (2 * kMaxReservedPages));
  auto [it, inserted] = model_states_.try_emplace(model_id);
  if (!inserted) {
    LOG(WARNING) << "Model " << model_id << " already registered";
    return nullptr;
  }
  ModelState& state = it->second;
  state.num_layers = num_layers;
  state.dp_group_pages.resize(dp_size_);
  state.dp_group_blocks.resize(dp_size_);
  return &state;
}

bool VmmKVPageAllocatorImpl::register_partitioned_model(
    const std::string& model_id,
    int64_t num_layers) {
  std::lock_guard<std::mutex> lock(mtx_);
  return add_model_locked(model_id, num_layers) != nullptr;
}

bool VmmKVPageAllocatorImpl::register_model(
    const std::string& model_id,
    int64_t num_layers,
    size_t physical_pages_per_virtual_page,
    size_t max_virtual_pages) {
  std::lock_guard<std::mutex> lock(mtx_);
  auto* model = add_model_locked(model_id, num_layers);
  if (!model) {
    return false;
  }
  ModelState& state = *model;
  const size_t symmetric_pages = 2 * static_cast<size_t>(num_layers);
  state.phy_pages_per_virt_page = physical_pages_per_virtual_page == 0
                                      ? symmetric_pages
                                      : physical_pages_per_virtual_page;
  state.num_total_virt_pages = total_pages_ / state.phy_pages_per_virt_page;
  if (max_virtual_pages > 0) {
    state.num_total_virt_pages =
        std::min(state.num_total_virt_pages, max_virtual_pages);
  }
  // Preserve the symmetric allocator's physical preallocation budget when
  // one logical page expands into multiple hardware pages per tensor.
  state.min_reserved_pages =
      max_reserved_pages_ == 0
          ? 0
          : std::max<size_t>(1,
                             std::min(kMinReservedPages, max_reserved_pages_) *
                                 symmetric_pages /
                                 state.phy_pages_per_virt_page);
  state.max_reserved_pages =
      max_reserved_pages_ == 0
          ? 0
          : std::max<size_t>(1,
                             max_reserved_pages_ * symmetric_pages /
                                 state.phy_pages_per_virt_page);
  CHECK_LE(state.num_total_virt_pages,
           static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  for (auto& pages : state.dp_group_pages) {
    pages.num_free_virt_pages = state.num_total_virt_pages;
  }
  return true;
}

bool VmmKVPageAllocatorImpl::unregister_model(const std::string& model_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  auto it = model_states_.find(model_id);
  if (it == model_states_.end()) {
    return false;
  }
  ModelState& state = it->second;
  const auto has_allocated_pages = [&state] {
    return std::ranges::any_of(
               state.dp_group_blocks,
               [](const auto& group) { return !group.empty(); }) ||
           std::any_of(state.dp_group_pages.begin(),
                       state.dp_group_pages.end(),
                       [](const DpGroupPages& pages) {
                         return !pages.allocated_virt_page_list.empty();
                       });
  };
  if (state.unregistering || state.transition != ModelTransition::IDLE ||
      state.transition_waiters > 0 || has_allocated_pages()) {
    LOG(ERROR) << "Cannot unregister active KV cache model " << model_id;
    return false;
  }
  state.unregistering = true;
  cond_.notify_all();
  cond_.wait(lock, [&state] { return state.pending_map_ops == 0; });
  // A synchronous allocation already mapping when cleanup began can finish
  // with a live page. Keep its state available for the owner to recycle it.
  if (has_allocated_pages()) {
    state.unregistering = false;
    cond_.notify_all();
    return false;
  }
  const bool mapped = state.kv_cache_mapped;
  const auto plan = snapshot_pages(state);
  lock.unlock();
  if (mapped) {
    unmap_pages(model_id, plan);
    for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      page_budget_.release_pages(model_id,
                                 dp_rank,
                                 plan.dp_group_page_ids[dp_rank].size() *
                                     plan.physical_pages_per_virtual_page);
    }
  }
  lock.lock();
  model_states_.erase(model_id);
  return true;
}

void VmmKVPageAllocatorImpl::start_prealloc_thread(
    const std::string& model_id) {
  std::lock_guard<std::mutex> lock(mtx_);
  CHECK(initialized_) << "VmmKVPageAllocatorImpl not initialized";
  CHECK(!shutting_down_) << "VmmKVPageAllocatorImpl is shutting down";
  ModelState& state = get_model_state(model_id);
  CHECK(!state.unregistering)
      << "Cannot preallocate for unregistering model " << model_id;
  if (state.num_total_virt_pages == 0) {
    return;
  }
  state.ready_for_preallocation = true;
  if (!enable_prealloc_) {
    return;
  }
  prealloc_needed_ = true;
  if (!prealloc_thread_) {
    prealloc_running_ = true;
    prealloc_thread_ = std::make_unique<std::thread>(
        &VmmKVPageAllocatorImpl::prealloc_worker, this);
  }
  cond_.notify_all();
}

std::unique_ptr<VmmKVPageState> VmmKVPageAllocatorImpl::alloc_kv_cache_page(
    const std::string& model_id,
    int32_t dp_rank) {
  auto batch = reserve_kv_cache_pages(model_id, dp_rank, 1);
  if (!batch) {
    return nullptr;
  }
  commit_kv_cache_pages(model_id, dp_rank);
  return std::make_unique<VmmKVPageState>(batch->page_ids.front(), page_size_);
}

std::optional<VmmKVPageBatch> VmmKVPageAllocatorImpl::reserve_kv_cache_pages(
    const std::string& model_id,
    int32_t dp_rank,
    size_t count) {
  std::unique_lock<std::mutex> lock(mtx_);
  CHECK(initialized_) << "VmmKVPageAllocatorImpl not initialized";
  validate_dp_rank(dp_rank);
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  CHECK(!state.suspended) << "Cannot allocate from suspended model "
                          << model_id;
  auto& pages = state.dp_group_pages[dp_rank];
  const size_t prepaid = std::min(count, pages.reserved_virt_page_list.size());
  const size_t missing = count - prepaid;
  const size_t unmapped_virt_pages =
      pages.num_unmapped_virt_pages(state.num_total_virt_pages);
  if (missing > unmapped_virt_pages) {
    LOG_EVERY_N(WARNING, 1000)
        << "VMM KV page allocation failed: "
           "reason=virtual_capacity_exhausted"
        << " model_id=" << model_id << " dp_rank=" << dp_rank
        << " total_virtual_pages=" << state.num_total_virt_pages
        << " free_virtual_pages=" << pages.num_free_virt_pages
        << " reserved_virtual_pages=" << pages.reserved_virt_page_list.size()
        << " allocated_virtual_pages=" << pages.allocated_virt_page_list.size()
        << " unmapped_virtual_pages=" << unmapped_virt_pages;
    return std::nullopt;
  }
  const size_t charge = missing * state.phy_pages_per_virt_page;
  if (missing > 0 &&
      !page_budget_.try_reserve_pages(model_id, dp_rank, charge)) {
    LOG_EVERY_N(WARNING, 1000)
        << "VMM KV page allocation failed: "
           "reason=physical_page_budget_rejected"
        << " model_id=" << model_id << " dp_rank=" << dp_rank
        << " requested_physical_pages=" << charge
        << " total_virtual_pages=" << state.num_total_virt_pages
        << " free_virtual_pages=" << pages.num_free_virt_pages
        << " reserved_virtual_pages=" << pages.reserved_virt_page_list.size()
        << " allocated_virtual_pages=" << pages.allocated_virt_page_list.size()
        << " unmapped_virtual_pages=" << unmapped_virt_pages;
    return std::nullopt;
  }
  VmmKVPageBatch batch;
  batch.num_preallocated = prepaid;
  batch.page_ids.reserve(count);
  for (size_t i = 0; i < prepaid; ++i) {
    batch.page_ids.push_back(pages.reserved_virt_page_list.front());
    pages.reserved_virt_page_list.pop_front();
  }
  pages.num_free_virt_pages -= count;
  if (missing > 0) {
    for (size_t i = 0; i < missing; ++i) {
      batch.page_ids.push_back(
          pages.take_free_virt_page(state.num_total_virt_pages));
    }
    const auto fresh =
        std::span<const int64_t>(batch.page_ids).subspan(prepaid);
    ++state.pending_map_ops;
    lock.unlock();
    const bool mapped =
        map_virtual_pages(model_id, dp_rank, fresh, MappingSource::ALLOCATION);
    lock.lock();
    --state.pending_map_ops;
    cond_.notify_all();
    if (!mapped) {
      // The mapper has confirmed rollback on every participating worker.
      pages.restore_free_virt_pages(fresh);
      pages.reserved_virt_page_list.insert(
          pages.reserved_virt_page_list.begin(),
          batch.page_ids.begin(),
          batch.page_ids.begin() + prepaid);
      pages.num_free_virt_pages += count;
      page_budget_.release_pages(model_id, dp_rank, charge);
      return std::nullopt;
    }
  }
  pages.allocated_virt_page_list.insert(batch.page_ids.begin(),
                                        batch.page_ids.end());
  return batch;
}

void VmmKVPageAllocatorImpl::commit_kv_cache_pages(const std::string& model_id,
                                                   int32_t dp_rank) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (!enable_prealloc_ || shutting_down_) {
    return;
  }
  const ModelState& state = get_model_state(model_id);
  if (state.dp_group_pages[dp_rank].reserved_virt_page_list.size() <
      state.min_reserved_pages) {
    prealloc_needed_ = true;
    cond_.notify_all();
  }
}

void VmmKVPageAllocatorImpl::rollback_kv_cache_pages(
    const std::string& model_id,
    int32_t dp_rank,
    const VmmKVPageBatch& batch) {
  return_kv_cache_pages(
      model_id, dp_rank, batch.page_ids, batch.num_preallocated);
}

void VmmKVPageAllocatorImpl::free_kv_cache_pages(
    const std::string& model_id,
    int32_t dp_rank,
    const std::vector<int64_t>& virtual_page_ids) {
  return_kv_cache_pages(model_id, dp_rank, virtual_page_ids, std::nullopt);
}

void VmmKVPageAllocatorImpl::return_kv_cache_pages(
    const std::string& model_id,
    int32_t dp_rank,
    const std::vector<int64_t>& virtual_page_ids,
    std::optional<size_t> num_preallocated) {
  std::unique_lock<std::mutex> lock(mtx_);
  if (shutting_down_) {
    return;
  }
  validate_dp_rank(dp_rank);
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  auto& pages = state.dp_group_pages[dp_rank];
  for (int64_t page_id : virtual_page_ids) {
    CHECK_EQ(pages.allocated_virt_page_list.erase(page_id), 1)
        << "KV page " << page_id << " is not allocated for model " << model_id;
  }
  pages.num_free_virt_pages += virtual_page_ids.size();
  if (!state.kv_cache_mapped) {
    pages.recycle_free_virt_pages(virtual_page_ids);
    return;
  }
  const size_t reserve_capacity =
      state.max_reserved_pages -
      std::min(state.max_reserved_pages, pages.reserved_virt_page_list.size());
  const size_t num_to_reserve = std::min(
      reserve_capacity, num_preallocated.value_or(virtual_page_ids.size()));
  pages.reserved_virt_page_list.insert(
      num_preallocated ? pages.reserved_virt_page_list.begin()
                       : pages.reserved_virt_page_list.end(),
      virtual_page_ids.begin(),
      virtual_page_ids.begin() + num_to_reserve);
  std::vector<int64_t> pages_to_unmap(virtual_page_ids.begin() + num_to_reserve,
                                      virtual_page_ids.end());
  if (pages_to_unmap.empty()) {
    return;
  }
  ++state.pending_map_ops;
  lock.unlock();
  unmap_virtual_pages(model_id, dp_rank, pages_to_unmap);
  lock.lock();
  if (num_preallocated) {
    pages.restore_free_virt_pages(pages_to_unmap);
  } else {
    pages.recycle_free_virt_pages(pages_to_unmap);
  }
  page_budget_.release_pages(
      model_id, dp_rank, pages_to_unmap.size() * state.phy_pages_per_virt_page);
  --state.pending_map_ops;
  cond_.notify_all();
}

void VmmKVPageAllocatorImpl::trim_kv_cache(const std::string& model_id,
                                           int32_t dp_rank) {
  std::unique_lock<std::mutex> lock(mtx_);
  validate_dp_rank(dp_rank);
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  auto& pages = state.dp_group_pages[dp_rank];
  std::vector<int64_t> pages_to_unmap(pages.reserved_virt_page_list.begin(),
                                      pages.reserved_virt_page_list.end());
  pages.reserved_virt_page_list.clear();
  if (!state.kv_cache_mapped) {
    pages.recycle_free_virt_pages(pages_to_unmap);
    return;
  }
  if (pages_to_unmap.empty()) {
    return;
  }
  ++state.pending_map_ops;
  lock.unlock();
  unmap_virtual_pages(model_id, dp_rank, pages_to_unmap);
  lock.lock();
  pages.recycle_free_virt_pages(pages_to_unmap);
  page_budget_.release_pages(
      model_id, dp_rank, pages_to_unmap.size() * state.phy_pages_per_virt_page);
  --state.pending_map_ops;
  cond_.notify_all();
}

VmmKVBlockMapping VmmKVPageAllocatorImpl::BlockMappings::snapshot() const {
  VmmKVBlocks blocks;
  blocks.reserve(partitions_.size());
  for (const auto& [partition, ids] : partitions_) {
    blocks.push_back({partition, {ids.begin(), ids.end()}});
  }
  return {std::move(blocks), pages_per_worker_};
}

void VmmKVPageAllocatorImpl::BlockMappings::filter(
    VmmKVBlocks& blocks,
    BlockOperation operation) const {
  for (auto& [partition, ids] : blocks) {
    const auto live =
        std::ranges::find(partitions_, partition, &PartitionBlocks::partition);
    std::erase_if(ids, [&](int32_t id) {
      const bool mapped = live != partitions_.end() && live->ids.contains(id);
      return operation == BlockOperation::RESERVE ? mapped : !mapped;
    });
  }
  std::erase_if(blocks,
                [](const auto& entry) { return entry.block_ids.empty(); });
}

void VmmKVPageAllocatorImpl::BlockMappings::apply(
    const VmmKVBlockMapping& change,
    BlockOperation operation) {
  if (change.blocks.empty()) {
    return;
  }
  for (const auto& [partition, ids] : change.blocks) {
    auto live =
        std::ranges::find(partitions_, partition, &PartitionBlocks::partition);
    if (operation == BlockOperation::RESERVE) {
      auto& target = live == partitions_.end()
                         ? partitions_.emplace_back(partition).ids
                         : live->ids;
      target.insert(ids.begin(), ids.end());
    } else {
      for (int32_t id : ids) {
        live->ids.erase(id);
      }
    }
  }
  std::erase_if(partitions_,
                [](const auto& entry) { return entry.ids.empty(); });
  if (change.pages_per_worker.empty()) {
    // Suspended releases change only logical IDs. Remaining neighbors can
    // still cover the same pages, so obtain fresh counts on the next resume.
    pages_per_worker_.clear();
    return;
  }
  if (pages_per_worker_.empty()) {
    pages_per_worker_.resize(change.pages_per_worker.size());
  }
  for (size_t i = 0; i < change.pages_per_worker.size(); ++i) {
    if (operation == BlockOperation::RESERVE) {
      pages_per_worker_[i] += change.pages_per_worker[i];
    } else {
      CHECK_GE(pages_per_worker_[i], change.pages_per_worker[i]);
      pages_per_worker_[i] -= change.pages_per_worker[i];
    }
  }
}

bool VmmKVPageAllocatorImpl::reserve_blocks(
    const std::string& model_id,
    std::vector<VmmKVBlocks> dp_blocks) {
  return update_blocks(model_id, std::move(dp_blocks), BlockOperation::RESERVE);
}

bool VmmKVPageAllocatorImpl::release_blocks(
    const std::string& model_id,
    std::vector<VmmKVBlocks> dp_blocks) {
  return update_blocks(model_id, std::move(dp_blocks), BlockOperation::RELEASE);
}

bool VmmKVPageAllocatorImpl::update_blocks(const std::string& model_id,
                                           std::vector<VmmKVBlocks> dp_blocks,
                                           BlockOperation operation) {
  std::unique_lock<std::mutex> lock(mtx_);
  if (shutting_down_) {
    return operation == BlockOperation::RELEASE;
  }
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  if ((state.suspended && operation == BlockOperation::RESERVE) ||
      dp_blocks.size() > state.dp_group_blocks.size()) {
    return false;
  }
  KVCacheMappingPlan plan;
  plan.dp_group_blocks.resize(dp_blocks.size());
  for (size_t rank = 0; rank < dp_blocks.size(); ++rank) {
    state.dp_group_blocks[rank].filter(dp_blocks[rank], operation);
    plan.dp_group_blocks[rank].blocks = std::move(dp_blocks[rank]);
  }
  if (std::ranges::all_of(plan.dp_group_blocks, [](const auto& group) {
        return group.blocks.empty();
      })) {
    return true;
  }
  if (state.suspended) {
    for (size_t rank = 0; rank < plan.dp_group_blocks.size(); ++rank) {
      state.dp_group_blocks[rank].apply(plan.dp_group_blocks[rank], operation);
    }
    return true;
  }
  // Freeze this model's block ownership from the first worker quote until
  // every mapping or rollback is acknowledged. Other models can still grow.
  state.transition = ModelTransition::UPDATING_BLOCKS;
  ++state.pending_map_ops;
  lock.unlock();
  bool success = true;
  if (operation == BlockOperation::RESERVE) {
    success = reserve_and_map_blocks(model_id, plan);
  } else {
    for (size_t rank = 0; rank < plan.dp_group_blocks.size(); ++rank) {
      auto& group = plan.dp_group_blocks[rank];
      if (!group.blocks.empty()) {
        auto released = page_mapper_.unmap_blocks(model_id, rank, group.blocks);
        CHECK(released)
            << "Failed to unmap KV blocks; mapping state is uncertain";
        group.pages_per_worker = std::move(*released);
      }
    }
  }
  lock.lock();
  if (success) {
    for (size_t rank = 0; rank < plan.dp_group_blocks.size(); ++rank) {
      state.dp_group_blocks[rank].apply(plan.dp_group_blocks[rank], operation);
    }
  }
  if (operation == BlockOperation::RELEASE) {
    page_budget_.release_kv_mapping_budget(model_id, plan);
  }
  --state.pending_map_ops;
  state.transition = ModelTransition::IDLE;
  cond_.notify_all();
  return success;
}

bool VmmKVPageAllocatorImpl::count_missing_pages(const std::string& model_id,
                                                 KVCacheMappingPlan& plan) {
  for (size_t rank = 0; rank < plan.dp_group_blocks.size(); ++rank) {
    auto& group = plan.dp_group_blocks[rank];
    if (group.blocks.empty() || !group.pages_per_worker.empty()) {
      continue;
    }
    auto missing =
        page_mapper_.count_missing_pages(model_id, rank, group.blocks);
    if (!missing) {
      return false;
    }
    group.pages_per_worker = std::move(*missing);
  }
  return true;
}

bool VmmKVPageAllocatorImpl::reserve_and_map_blocks(const std::string& model_id,
                                                    KVCacheMappingPlan& plan) {
  if (!count_missing_pages(model_id, plan) ||
      !page_budget_.try_reserve_kv_mapping_budget(model_id, plan)) {
    return false;
  }
  if (!map_pages(model_id, plan)) {
    page_budget_.release_kv_mapping_budget(model_id, plan);
    return false;
  }
  return true;
}

std::optional<KVCacheMappingPlan> VmmKVPageAllocatorImpl::begin_suspend(
    const std::string& model_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  if (state.suspended) {
    return std::nullopt;
  }
  state.suspended = true;
  state.transition = ModelTransition::SUSPENDING;
  cond_.notify_all();
  cond_.wait(lock, [&state] { return state.pending_map_ops == 0; });
  return snapshot_pages(state);
}

void VmmKVPageAllocatorImpl::finish_suspend(const std::string& model_id) {
  std::lock_guard<std::mutex> lock(mtx_);
  ModelState& state = get_model_state(model_id);
  CHECK(state.transition == ModelTransition::SUSPENDING);
  state.kv_cache_mapped = false;
  state.transition = ModelTransition::IDLE;
  cond_.notify_all();
}

std::optional<KVCacheMappingPlan> VmmKVPageAllocatorImpl::begin_resume(
    const std::string& model_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  ModelState& state = get_model_state(model_id);
  wait_for_model_transition(state, lock);
  if (!state.suspended) {
    return std::nullopt;
  }
  state.transition = ModelTransition::RESUMING;
  auto plan = snapshot_pages(state);
  if (std::ranges::any_of(plan.dp_group_blocks, [](const auto& group) {
        return !group.blocks.empty() && group.pages_per_worker.empty();
      })) {
    ++state.pending_map_ops;
    lock.unlock();
    const bool counted = count_missing_pages(model_id, plan);
    lock.lock();
    --state.pending_map_ops;
    cond_.notify_all();
    if (!counted) {
      state.transition = ModelTransition::IDLE;
      return std::nullopt;
    }
    for (size_t rank = 0; rank < plan.dp_group_blocks.size(); ++rank) {
      state.dp_group_blocks[rank].set_page_counts(
          plan.dp_group_blocks[rank].pages_per_worker);
    }
  }
  return plan;
}

void VmmKVPageAllocatorImpl::finish_resume(const std::string& model_id,
                                           bool success) {
  {
    std::lock_guard<std::mutex> lock(mtx_);
    ModelState& state = get_model_state(model_id);
    CHECK(state.transition == ModelTransition::RESUMING);
    state.suspended = !success;
    state.kv_cache_mapped = success;
    state.transition = ModelTransition::IDLE;
    cond_.notify_all();
  }
  if (success) {
    trigger_preallocation();
  }
}

bool VmmKVPageAllocatorImpl::is_suspended(const std::string& model_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = model_states_.find(model_id);
  return it != model_states_.end() && it->second.suspended;
}

bool VmmKVPageAllocatorImpl::map_pages(const std::string& model_id,
                                       const KVCacheMappingPlan& plan) {
  size_t page_rank = 0;
  for (; page_rank < plan.dp_group_page_ids.size(); ++page_rank) {
    if (!map_virtual_pages(model_id,
                           page_rank,
                           plan.dp_group_page_ids[page_rank],
                           MappingSource::MAPPING_PLAN)) {
      break;
    }
  }
  if (page_rank == plan.dp_group_page_ids.size()) {
    size_t block_rank = 0;
    for (; block_rank < plan.dp_group_blocks.size(); ++block_rank) {
      const auto& group = plan.dp_group_blocks[block_rank];
      if (!group.blocks.empty() &&
          !page_mapper_.map_blocks(model_id, block_rank, group)) {
        break;
      }
    }
    if (block_rank == plan.dp_group_blocks.size()) {
      return true;
    }
    unmap_block_groups(model_id, plan, block_rank);
  }

  // The failing group has already rolled itself back. Undo earlier groups
  // before allowing the caller to return any part of the reservation.
  while (page_rank > 0) {
    --page_rank;
    unmap_virtual_pages(model_id, page_rank, plan.dp_group_page_ids[page_rank]);
  }
  return false;
}

void VmmKVPageAllocatorImpl::unmap_block_groups(const std::string& model_id,
                                                const KVCacheMappingPlan& plan,
                                                size_t count) {
  while (count > 0) {
    const auto& group = plan.dp_group_blocks[--count];
    if (!group.blocks.empty()) {
      const auto released =
          page_mapper_.unmap_blocks(model_id, count, group.blocks);
      CHECK(released && *released == group.pages_per_worker)
          << "Failed to unmap KV blocks; mapping state is uncertain";
    }
  }
}

void VmmKVPageAllocatorImpl::unmap_pages(const std::string& model_id,
                                         const KVCacheMappingPlan& plan) {
  unmap_block_groups(model_id, plan, plan.dp_group_blocks.size());
  for (size_t rank = 0; rank < plan.dp_group_page_ids.size(); ++rank) {
    unmap_virtual_pages(model_id, rank, plan.dp_group_page_ids[rank]);
  }
}

VmmKVPageCapacity VmmKVPageAllocatorImpl::page_capacity(
    const std::string& model_id,
    int32_t dp_rank) const {
  std::lock_guard<std::mutex> lock(mtx_);
  validate_dp_rank(dp_rank);
  const ModelState& state = get_model_state(model_id);
  if (shutting_down_ || state.unregistering || state.suspended ||
      state.transition != ModelTransition::IDLE) {
    return {.physical_pages_per_virtual_page = state.phy_pages_per_virt_page};
  }
  const auto& pages = state.dp_group_pages[dp_rank];
  return {
      .unmapped_virtual_pages =
          pages.num_unmapped_virt_pages(state.num_total_virt_pages),
      .reserved_virtual_pages = pages.reserved_virt_page_list.size(),
      .available_physical_pages =
          page_budget_.available_pages(model_id, dp_rank),
      .physical_pages_per_virtual_page = state.phy_pages_per_virt_page,
      .mapped_partition_pages = state.dp_group_blocks[dp_rank].mapped_pages()};
}

size_t VmmKVPageAllocatorImpl::get_num_free_virt_pages(
    const std::string& model_id,
    int32_t dp_rank) const {
  std::lock_guard<std::mutex> lock(mtx_);
  validate_dp_rank(dp_rank);
  return get_model_state(model_id).dp_group_pages[dp_rank].num_free_virt_pages;
}

size_t VmmKVPageAllocatorImpl::get_num_inuse_virt_pages(
    const std::string& model_id,
    int32_t dp_rank) const {
  std::lock_guard<std::mutex> lock(mtx_);
  validate_dp_rank(dp_rank);
  const ModelState& state = get_model_state(model_id);
  return state.num_total_virt_pages -
         state.dp_group_pages[dp_rank].num_free_virt_pages;
}

size_t VmmKVPageAllocatorImpl::get_num_reserved_virt_pages(
    const std::string& model_id,
    int32_t dp_rank) const {
  std::lock_guard<std::mutex> lock(mtx_);
  validate_dp_rank(dp_rank);
  return get_model_state(model_id)
      .dp_group_pages[dp_rank]
      .reserved_virt_page_list.size();
}

size_t VmmKVPageAllocatorImpl::get_num_total_virt_pages(
    const std::string& model_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  return get_model_state(model_id).num_total_virt_pages;
}

int64_t VmmKVPageAllocatorImpl::get_virt_page_id(
    int64_t block_id,
    size_t block_memory_size) const {
  CHECK_GE(block_id, 0);
  CHECK_GT(page_size_, 0);
  CHECK_GT(block_memory_size, 0);
  CHECK_LE(static_cast<uint64_t>(block_id),
           std::numeric_limits<uint64_t>::max() / block_memory_size);
  uint64_t page_id =
      static_cast<uint64_t>(block_id) * block_memory_size / page_size_;
  CHECK_LE(page_id, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  return static_cast<int64_t>(page_id);
}

int64_t VmmKVPageAllocatorImpl::get_offset(int64_t virtual_page_id) const {
  CHECK_GE(virtual_page_id, 0);
  CHECK_GT(page_size_, 0);
  CHECK_LE(
      static_cast<uint64_t>(virtual_page_id),
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / page_size_);
  return virtual_page_id * static_cast<int64_t>(page_size_);
}

int64_t VmmKVPageAllocatorImpl::num_layers(const std::string& model_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  return get_model_state(model_id).num_layers;
}

size_t VmmKVPageAllocatorImpl::phy_pages_per_virt_page(
    const std::string& model_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  return get_model_state(model_id).phy_pages_per_virt_page;
}

VmmKVPageAllocatorImpl::ModelState& VmmKVPageAllocatorImpl::get_model_state(
    const std::string& model_id) {
  auto it = model_states_.find(model_id);
  CHECK(it != model_states_.end()) << "Model " << model_id << " not registered";
  return it->second;
}

const VmmKVPageAllocatorImpl::ModelState&
VmmKVPageAllocatorImpl::get_model_state(const std::string& model_id) const {
  auto it = model_states_.find(model_id);
  CHECK(it != model_states_.end()) << "Model " << model_id << " not registered";
  return it->second;
}

void VmmKVPageAllocatorImpl::wait_for_model_transition(
    ModelState& state,
    std::unique_lock<std::mutex>& lock) {
  CHECK(!shutting_down_) << "VmmKVPageAllocatorImpl is shutting down";
  CHECK(!state.unregistering) << "KV cache model is unregistering";
  ++state.transition_waiters;
  cond_.wait(lock, [this, &state] {
    return shutting_down_ || state.transition == ModelTransition::IDLE;
  });
  --state.transition_waiters;
  CHECK(!shutting_down_) << "VmmKVPageAllocatorImpl is shutting down";
  CHECK(!state.unregistering) << "KV cache model is unregistering";
}

KVCacheMappingPlan VmmKVPageAllocatorImpl::snapshot_pages(
    const ModelState& state) const {
  KVCacheMappingPlan plan;
  plan.physical_pages_per_virtual_page = state.phy_pages_per_virt_page;
  plan.dp_group_page_ids.resize(dp_size_);
  for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    const auto& pages = state.dp_group_pages[dp_rank];
    const auto& group = state.dp_group_blocks[dp_rank];
    if (!group.empty()) {
      if (plan.dp_group_blocks.empty()) {
        plan.dp_group_blocks.resize(dp_size_);
      }
      plan.dp_group_blocks[dp_rank] = group.snapshot();
    }
    auto& page_ids = plan.dp_group_page_ids[dp_rank];
    page_ids.reserve(pages.reserved_virt_page_list.size() +
                     pages.allocated_virt_page_list.size());
    page_ids.insert(page_ids.end(),
                    pages.reserved_virt_page_list.begin(),
                    pages.reserved_virt_page_list.end());
    page_ids.insert(page_ids.end(),
                    pages.allocated_virt_page_list.begin(),
                    pages.allocated_virt_page_list.end());
  }
  return plan;
}

void VmmKVPageAllocatorImpl::validate_dp_rank(int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(dp_rank, dp_size_);
}

bool VmmKVPageAllocatorImpl::map_virtual_pages(
    const std::string& model_id,
    int32_t dp_rank,
    std::span<const int64_t> virtual_page_ids,
    MappingSource source) {
  if (virtual_page_ids.empty()) {
    return true;
  }
  std::vector<int64_t> offsets;
  offsets.reserve(virtual_page_ids.size());
  for (int64_t page_id : virtual_page_ids) {
    offsets.emplace_back(get_offset(page_id));
  }
  const bool mapped = page_mapper_.map_pages(model_id, dp_rank, offsets);
  if (!mapped) {
    LOG(WARNING) << "VMM KV page mapping failed: "
                    "reason=backend_mapping_failure"
                 << " source=" << mapping_source_name(source)
                 << " model_id=" << model_id << " dp_rank=" << dp_rank
                 << " virtual_page_count=" << virtual_page_ids.size()
                 << " offset_count=" << offsets.size();
  }
  return mapped;
}

const char* VmmKVPageAllocatorImpl::mapping_source_name(MappingSource source) {
  switch (source) {
    case MappingSource::ALLOCATION:
      return "allocation";
    case MappingSource::MAPPING_PLAN:
      return "mapping_plan";
    case MappingSource::PREALLOCATION:
      return "preallocation";
  }
  return "unknown";
}

void VmmKVPageAllocatorImpl::unmap_virtual_pages(
    const std::string& model_id,
    int32_t dp_rank,
    const std::vector<int64_t>& virtual_page_ids) {
  if (virtual_page_ids.empty()) {
    return;
  }
  std::vector<int64_t> offsets;
  offsets.reserve(virtual_page_ids.size());
  for (int64_t page_id : virtual_page_ids) {
    offsets.emplace_back(get_offset(page_id));
  }
  CHECK(page_mapper_.unmap_pages(model_id, dp_rank, offsets))
      << "Failed to unmap KV pages for model=" << model_id
      << " dp_rank=" << dp_rank << "; mapping state is uncertain";
}

void VmmKVPageAllocatorImpl::trigger_preallocation() {
  std::lock_guard<std::mutex> lock(mtx_);
  if (!enable_prealloc_ || shutting_down_) {
    return;
  }
  prealloc_needed_ = true;
  cond_.notify_all();
}

void VmmKVPageAllocatorImpl::prealloc_worker() {
  while (true) {
    std::vector<PreallocationBatch> batches;
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cond_.wait(lock,
                 [this] { return prealloc_needed_ || !prealloc_running_; });
      if (!prealloc_running_) {
        return;
      }
      prealloc_needed_ = false;
      batches.reserve(model_states_.size() * static_cast<size_t>(dp_size_));
      for (auto& [model_id, state] : model_states_) {
        if (!state.ready_for_preallocation || state.unregistering ||
            state.suspended || state.transition != ModelTransition::IDLE) {
          continue;
        }
        for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
          auto& pages = state.dp_group_pages[dp_rank];
          size_t current_reserved = pages.reserved_virt_page_list.size();
          size_t to_reserve =
              state.min_reserved_pages -
              std::min(state.min_reserved_pages, current_reserved);
          to_reserve = std::min(
              to_reserve,
              pages.num_unmapped_virt_pages(state.num_total_virt_pages));
          to_reserve =
              std::min(to_reserve,
                       page_budget_.available_pages(model_id, dp_rank) /
                           state.phy_pages_per_virt_page);
          if (to_reserve == 0 ||
              !page_budget_.try_reserve_pages(
                  model_id,
                  dp_rank,
                  to_reserve * state.phy_pages_per_virt_page)) {
            continue;
          }
          std::vector<int64_t> page_ids;
          page_ids.reserve(to_reserve);
          for (size_t index = 0; index < to_reserve; ++index) {
            page_ids.emplace_back(
                pages.take_free_virt_page(state.num_total_virt_pages));
          }
          // Count batches at reservation time so suspend cannot miss an
          // unexecuted batch while it collects its mapping snapshot.
          ++state.pending_map_ops;
          batches.emplace_back(
              PreallocationBatch{model_id, dp_rank, std::move(page_ids)});
        }
      }
    }
    for (auto& batch : batches) {
      {
        std::lock_guard<std::mutex> lock(mtx_);
        ModelState& state = get_model_state(batch.model_id);
        if (state.unregistering || state.suspended || !prealloc_running_) {
          auto& pages = state.dp_group_pages[batch.dp_rank];
          pages.restore_free_virt_pages(batch.virtual_page_ids);
          page_budget_.release_pages(
              batch.model_id,
              batch.dp_rank,
              batch.virtual_page_ids.size() * state.phy_pages_per_virt_page);
          --state.pending_map_ops;
          cond_.notify_all();
          continue;
        }
      }
      const bool mapped = map_virtual_pages(batch.model_id,
                                            batch.dp_rank,
                                            batch.virtual_page_ids,
                                            MappingSource::PREALLOCATION);
      {
        std::lock_guard<std::mutex> lock(mtx_);
        ModelState& state = get_model_state(batch.model_id);
        auto& pages = state.dp_group_pages[batch.dp_rank];
        if (mapped) {
          pages.reserved_virt_page_list.insert(
              pages.reserved_virt_page_list.end(),
              batch.virtual_page_ids.begin(),
              batch.virtual_page_ids.end());
        } else {
          pages.restore_free_virt_pages(batch.virtual_page_ids);
          page_budget_.release_pages(
              batch.model_id,
              batch.dp_rank,
              batch.virtual_page_ids.size() * state.phy_pages_per_virt_page);
        }
        --state.pending_map_ops;
        cond_.notify_all();
      }
    }
  }
}

}  // namespace xllm
