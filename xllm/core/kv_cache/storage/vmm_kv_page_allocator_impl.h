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

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/kv_cache/block/vmm_kv_page_state.h"
#include "core/kv_cache/storage/kv_cache_page_budget.h"
#include "core/kv_cache/storage/kv_cache_page_mapper.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"

namespace xllm {

// Owns KV page queues and preallocation policy. Physical page capacity and
// mapping execution are separate, borrowed capabilities. Both must outlive the
// allocator, including its preallocation thread. Model lifecycle and weight
// policy belong to the caller.
class VmmKVPageAllocatorImpl final : public VmmKVPageAllocator {
 public:
  VmmKVPageAllocatorImpl(KVCachePageBudget& page_budget,
                         KVCachePageMapper& page_mapper);
  ~VmmKVPageAllocatorImpl() override;
  VmmKVPageAllocatorImpl(const VmmKVPageAllocatorImpl&) = delete;
  VmmKVPageAllocatorImpl& operator=(const VmmKVPageAllocatorImpl&) = delete;

  void init(size_t total_pages,
            size_t page_size,
            int32_t dp_size,
            bool enable_prealloc = true,
            size_t max_reserved_pages = kMaxReservedPages);
  bool is_initialized() const override;
  // Explicit geometry is supplied after cache shapes are known. Zero values
  // retain the symmetric K/V geometry for callers without tensor metadata.
  bool register_model(const std::string& model_id,
                      int64_t num_layers,
                      size_t physical_pages_per_virtual_page = 0,
                      size_t max_virtual_pages = 0);
  // Partitioned models map tensor byte ranges and have no common page queue.
  bool register_partitioned_model(const std::string& model_id,
                                  int64_t num_layers);
  // The caller must stop model operations and destroy every page-state user
  // first. Refuses live allocations or an unfinished residency transition.
  // Drains preallocation, releases resident reserves, then forgets the model.
  bool unregister_model(const std::string& model_id);
  // Stops and joins background allocation before budget and mapping resources
  // disappear. Stop all model operations first. Late page returns from block
  // destructors leave the final mappings to backend teardown.
  void shutdown();
  void start_prealloc_thread(const std::string& model_id) override;

  std::unique_ptr<VmmKVPageState> alloc_kv_cache_page(
      const std::string& model_id,
      int32_t dp_rank);
  std::optional<VmmKVPageBatch> reserve_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      size_t count) override;
  void commit_kv_cache_pages(const std::string& model_id,
                             int32_t dp_rank) override;
  void rollback_kv_cache_pages(const std::string& model_id,
                               int32_t dp_rank,
                               const VmmKVPageBatch& batch) override;
  void free_kv_cache_pages(
      const std::string& model_id,
      int32_t dp_rank,
      const std::vector<int64_t>& virtual_page_ids) override;
  void trim_kv_cache(const std::string& model_id, int32_t dp_rank) override;

  // The outer vector is indexed by DP rank. Existing blocks are retained
  // without a second charge. Only a confirmed release makes IDs reusable.
  bool reserve_blocks(const std::string& model_id,
                      std::vector<VmmKVBlocks> dp_blocks) override;
  bool release_blocks(const std::string& model_id,
                      std::vector<VmmKVBlocks> dp_blocks) override;

  // begin_* freezes allocation, recycling and preallocation until finish_*.
  // Suspend also drains every reserved or executing mapping batch before
  // returning its snapshot. A null plan means no transition was started.
  std::optional<KVCacheMappingPlan> begin_suspend(const std::string& model_id);
  void finish_suspend(const std::string& model_id);
  std::optional<KVCacheMappingPlan> begin_resume(const std::string& model_id);
  void finish_resume(const std::string& model_id, bool success);
  bool is_suspended(const std::string& model_id) const;

  // Execute mappings only; the caller owns lifecycle budget transactions.
  bool map_pages(const std::string& model_id, const KVCacheMappingPlan& plan);
  void unmap_pages(const std::string& model_id, const KVCacheMappingPlan& plan);

  VmmKVPageCapacity page_capacity(const std::string& model_id,
                                  int32_t dp_rank) const override;
  size_t get_num_free_virt_pages(const std::string& model_id,
                                 int32_t dp_rank) const;
  size_t get_num_inuse_virt_pages(const std::string& model_id,
                                  int32_t dp_rank) const override;
  size_t get_num_reserved_virt_pages(const std::string& model_id,
                                     int32_t dp_rank) const override;
  size_t get_num_total_virt_pages(const std::string& model_id) const;
  int64_t get_virt_page_id(int64_t block_id,
                           size_t block_memory_size) const override;
  int64_t get_offset(int64_t virtual_page_id) const;
  size_t page_size() const override { return page_size_; }
  int64_t num_layers(const std::string& model_id) const;
  size_t phy_pages_per_virt_page(const std::string& model_id) const override;

 private:
  static constexpr size_t kMinReservedPages = 8;
  static constexpr size_t kMaxReservedPages = 32;

  class DpGroupPages final {
   public:
    size_t num_free_virt_pages = 0;
    // Rollback IDs precede unissued IDs; ordinary recycling follows them.
    // Represent the unissued range with a cursor instead of one entry per ID.
    size_t next_fresh_virt_page_id = 0;
    std::deque<int64_t> retry_virt_page_list;
    std::deque<int64_t> recycled_virt_page_list;
    std::deque<int64_t> reserved_virt_page_list;
    std::unordered_set<int64_t> allocated_virt_page_list;

    size_t num_unmapped_virt_pages(size_t num_total_virt_pages) const;
    int64_t take_free_virt_page(size_t num_total_virt_pages);
    void restore_free_virt_pages(std::span<const int64_t> virtual_page_ids);
    void recycle_free_virt_pages(const std::vector<int64_t>& virtual_page_ids);
  };

  enum class ModelTransition : uint8_t {
    IDLE,
    SUSPENDING,
    RESUMING,
    UPDATING_BLOCKS
  };

  enum class BlockOperation { RESERVE, RELEASE };

  // Logical ownership and worker charges are committed together. The registry
  // owns the tensor page references, so only the live IDs are duplicated here.
  class BlockMappings final {
   public:
    bool empty() const { return partitions_.empty(); }
    size_t mapped_pages() const {
      return pages_per_worker_.empty() ? 0
                                       : std::ranges::min(pages_per_worker_);
    }
    VmmKVBlockMapping snapshot() const;
    void set_page_counts(std::vector<size_t> counts) {
      pages_per_worker_ = std::move(counts);
    }
    void filter(VmmKVBlocks& blocks, BlockOperation operation) const;
    void apply(const VmmKVBlockMapping& change, BlockOperation operation);

   private:
    struct PartitionBlocks {
      VmmKVPartition partition;
      std::unordered_set<int32_t> ids;
    };
    std::vector<PartitionBlocks> partitions_;
    std::vector<size_t> pages_per_worker_;
  };

  enum class MappingSource : uint8_t {
    ALLOCATION,
    MAPPING_PLAN,
    PREALLOCATION,
  };

  struct ModelState {
    int64_t num_layers = 0;
    size_t num_total_virt_pages = 0;
    size_t phy_pages_per_virt_page = 0;
    size_t min_reserved_pages = kMinReservedPages;
    size_t max_reserved_pages = kMaxReservedPages;
    bool ready_for_preallocation = false;
    bool unregistering = false;
    bool suspended = false;
    bool kv_cache_mapped = true;
    ModelTransition transition = ModelTransition::IDLE;
    size_t transition_waiters = 0;
    size_t pending_map_ops = 0;
    std::vector<DpGroupPages> dp_group_pages;
    std::vector<BlockMappings> dp_group_blocks;
  };

  struct PreallocationBatch {
    std::string model_id;
    int32_t dp_rank = 0;
    std::vector<int64_t> virtual_page_ids;
  };

  ModelState* add_model_locked(const std::string& model_id, int64_t num_layers);
  ModelState& get_model_state(const std::string& model_id);
  const ModelState& get_model_state(const std::string& model_id) const;
  void wait_for_model_transition(ModelState& state,
                                 std::unique_lock<std::mutex>& lock);
  KVCacheMappingPlan snapshot_pages(const ModelState& state) const;
  bool update_blocks(const std::string& model_id,
                     std::vector<VmmKVBlocks> dp_blocks,
                     BlockOperation operation);
  bool count_missing_pages(const std::string& model_id,
                           KVCacheMappingPlan& plan);
  bool reserve_and_map_blocks(const std::string& model_id,
                              KVCacheMappingPlan& plan);
  void unmap_block_groups(const std::string& model_id,
                          const KVCacheMappingPlan& plan,
                          size_t count);
  void validate_dp_rank(int32_t dp_rank) const;
  bool map_virtual_pages(const std::string& model_id,
                         int32_t dp_rank,
                         std::span<const int64_t> virtual_page_ids,
                         MappingSource source);
  static const char* mapping_source_name(MappingSource source);
  void unmap_virtual_pages(const std::string& model_id,
                           int32_t dp_rank,
                           const std::vector<int64_t>& virtual_page_ids);
  void prealloc_worker();
  void trigger_preallocation();
  void return_kv_cache_pages(const std::string& model_id,
                             int32_t dp_rank,
                             const std::vector<int64_t>& virtual_page_ids,
                             std::optional<size_t> num_preallocated);

  KVCachePageBudget& page_budget_;
  KVCachePageMapper& page_mapper_;
  bool initialized_ = false;
  bool shutting_down_ = false;
  size_t total_pages_ = 0;
  size_t page_size_ = 0;
  int32_t dp_size_ = 1;
  bool enable_prealloc_ = true;
  size_t max_reserved_pages_ = kMaxReservedPages;
  std::unordered_map<std::string, ModelState> model_states_;
  std::mutex shutdown_mutex_;
  mutable std::mutex mtx_;
  std::condition_variable cond_;
  bool prealloc_running_ = false;
  bool prealloc_needed_ = false;
  std::unique_ptr<std::thread> prealloc_thread_;
};

}  // namespace xllm
