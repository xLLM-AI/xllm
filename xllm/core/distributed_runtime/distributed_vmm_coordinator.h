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

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/distributed_runtime/worker_memory_options.h"
#include "core/framework/allocator/worker_physical_page_budget.h"
#include "core/kv_cache/storage/kv_cache_page_budget.h"
#include "core/kv_cache/storage/kv_cache_page_mapper.h"

namespace xllm {

class WorkerMemoryClient;
class WorkerMemoryServer;
class VmmKVPageAllocatorImpl;
namespace runtime {
class Options;
}

// Coordinates the virtual-memory subsystem across workers, including shared
// physical-page capacity for KV caches and weights and their mapping commands.
// Worker-local resources remain owned by WorkerMemoryResources in runtime.
class DistributedVmmCoordinator final : public KVCachePageBudget,
                                        public KVCachePageMapper {
 public:
  static DistributedVmmCoordinator& get_instance();

  // Validates the worker-process topology before starting memory RPC servers.
  void setup_worker_memory_rpc(const WorkerMemoryOptions& options,
                               const std::string& master_node_addr,
                               int32_t dp_size);
  int64_t init_physical_page_pools(double max_memory_utilization = 0.9,
                                   int64_t max_cache_size = 0,
                                   int64_t reserved_memory_bytes = 0,
                                   int64_t resident_memory_bytes = 0);

  // Prepare the shared KV page pool after persistent target/draft state
  // budgets are known, then register the model's parallel strategy.
  void prepare_kv_cache_pool(const runtime::Options& options,
                             int64_t world_size,
                             size_t worker_count,
                             int64_t reserved_state_bytes,
                             int64_t encoder_cache_reserved_bytes);

  void init_page_budget(size_t total_pages,
                        int32_t dp_size,
                        int32_t worker_count,
                        size_t page_size,
                        bool enable_prealloc = true);
  bool is_initialized() const;
  size_t get_num_total_phy_pages() const;
  // Stable KV address capacity when this model is resident on its own.
  size_t kv_cache_page_capacity(const std::string& model_id) const;
  VmmKVPageAllocatorImpl& vmm_kv_page_allocator();

  bool reserve_weight_pages(const std::string& model_id, size_t num_pages);
  void set_weight_page_count(const std::string& model_id, size_t num_pages);
  size_t get_weight_page_count(const std::string& model_id) const;
  void release_weight_pages(const std::string& model_id);
  bool restore_weight_pages(const std::string& model_id);

  // Reserve every worker's KV and weight demand in one transaction. The KV
  // allocator must freeze the mapping plan throughout the residency transition.
  bool try_reserve_model_memory(const std::string& model_id,
                                const KVCacheMappingPlan& plan);
  // Release a failed resume's whole reservation after all mappings roll back.
  void release_model_memory_budget(const std::string& model_id,
                                   const KVCacheMappingPlan& plan);
  bool try_reserve_kv_mapping_budget(const std::string& model_id,
                                     const KVCacheMappingPlan& plan) override;
  void release_kv_mapping_budget(const std::string& model_id,
                                 const KVCacheMappingPlan& plan) override;
  std::vector<size_t> get_worker_free_page_counts() const;
  size_t get_free_pages_for_model(const std::string& model_id) const;

  bool try_reserve_pages(const std::string& model_id,
                         int32_t dp_rank,
                         size_t physical_pages) override;
  void release_pages(const std::string& model_id,
                     int32_t dp_rank,
                     size_t physical_pages) override;
  size_t available_pages(const std::string& model_id,
                         int32_t dp_rank) const override;
  std::optional<std::vector<size_t>> count_missing_pages(
      const std::string& model_id,
      int32_t dp_rank,
      const VmmKVBlocks& blocks) override;
  bool map_blocks(const std::string& model_id,
                  int32_t dp_rank,
                  const VmmKVBlockMapping& mapping) override;
  std::optional<std::vector<size_t>> unmap_blocks(
      const std::string& model_id,
      int32_t dp_rank,
      const VmmKVBlocks& blocks) override;
  bool map_pages(const std::string& model_id,
                 int32_t dp_rank,
                 const std::vector<int64_t>& offsets) override;
  bool unmap_pages(const std::string& model_id,
                   int32_t dp_rank,
                   const std::vector<int64_t>& offsets) override;

  void set_model_parallel_strategy(const std::string& model_id,
                                   int32_t dp_size,
                                   int32_t tp_size);
  std::pair<int32_t, int32_t> get_model_parallel_strategy(
      const std::string& model_id) const;

  // Returns byte offsets in the worker's shared physical-page pool mapping for
  // virtual-memory KV blocks, rather than offsets in model-local tensor views.
  bool get_vmm_kv_offsets(
      int32_t dp_rank,
      const std::string& model_id,
      const std::vector<int32_t>& block_ids,
      std::vector<VirtualKVCacheLayerGlobalOffsets>& layer_offsets);

 private:
  struct ModelParallelStrategy {
    int32_t dp_size;
    int32_t tp_size;
  };

  friend class DistributedVmmCoordinatorTestPeer;
  DistributedVmmCoordinator();
  ~DistributedVmmCoordinator() override;
  DistributedVmmCoordinator(const DistributedVmmCoordinator&) = delete;
  DistributedVmmCoordinator& operator=(const DistributedVmmCoordinator&) =
      delete;

  enum class BlockOperation { COUNT_MISSING, UNMAP };
  std::optional<std::vector<size_t>> worker_block_page_counts(
      const std::string& model_id,
      int32_t dp_rank,
      const VmmKVBlocks& blocks,
      BlockOperation operation);
  bool broadcast_map_to_kv_tensors(const std::string& model_id,
                                   int32_t dp_rank,
                                   const std::vector<int64_t>& offsets,
                                   const VmmKVBlockMapping* mapping = nullptr);
  bool broadcast_unmap_from_kv_tensors(const std::string& model_id,
                                       int32_t dp_rank,
                                       const std::vector<int64_t>& offsets);
  bool broadcast_alloc_weight_pages(const std::string& model_id,
                                    size_t num_pages);
  bool broadcast_free_weight_pages(const std::string& model_id);

  void configure_workers(int32_t world_size, int32_t dp_size, int32_t tp_size);
  void destroy();
  void invalidate_worker_capacity_snapshot(const std::string& model_id,
                                           int32_t dp_rank);
  void refresh_worker_capacity_snapshot();
  void start_worker_capacity_refresh();
  void stop_worker_capacity_refresh();
  ModelParallelStrategy parallel_strategy_locked(
      const std::string& model_id) const;
  std::pair<int32_t, int32_t> dp_worker_range_locked(
      const std::string& model_id,
      int32_t dp_rank) const;
  size_t available_pages_locked(int32_t first_worker,
                                int32_t last_worker) const;
  int32_t model_worker_count_locked(const std::string& model_id) const;
  bool reserve_worker_pages_locked(const std::vector<size_t>& demand);
  std::vector<size_t> kv_page_demand_locked(
      const std::string& model_id,
      const KVCacheMappingPlan& plan) const;
  std::vector<size_t> model_memory_demand_locked(
      const std::string& model_id,
      const KVCacheMappingPlan& plan) const;
  void update_memory_usage_locked() const;

  // No call into the KV allocator may hold this mutex. KV page operations can
  // enter these resource ports while holding the allocator's own mutex.
  mutable std::mutex mutex_;
  // Serialize initialization without holding the page budget lock.
  std::mutex initialization_mutex_;
  // A worker retains one reversible mapping transaction. Serializing map and
  // unmap prevents a later allocation from retiring undo state too early.
  std::mutex mapping_transaction_mutex_;
  uint64_t next_mapping_transaction_id_ = 1;
  WorkerPhysicalPageBudget page_budget_;
  bool budget_initialized_ = false;
  std::unordered_map<std::string, size_t> weight_page_counts_;
  std::unordered_map<std::string, ModelParallelStrategy>
      model_parallel_strategies_;
  int32_t world_size_ = 0;
  int32_t node_rank_ = 0;
  int32_t dp_size_ = 1;
  int32_t tp_size_ = 1;
  std::vector<std::shared_ptr<WorkerMemoryClient>> clients_;
  std::vector<std::unique_ptr<WorkerMemoryServer>> servers_;
  std::vector<size_t> worker_allocatable_pages_;
  uint64_t worker_capacity_generation_ = 0;
  bool capacity_refresh_running_ = false;
  std::condition_variable capacity_refresh_cv_;
  std::thread capacity_refresh_thread_;
  std::string collective_server_name_{"WorkerMemoryRpcCollectiveServer"};
  std::unique_ptr<VmmKVPageAllocatorImpl> kv_cache_pages_;
};

}  // namespace xllm
