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

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/connector/kv_cache_lookup_executor.h"
#include "core/kv_cache/events/kv_cache_event_publisher.h"
#include "core/kv_cache/layout/cache_capacity_snapshot.h"
#include "core/kv_cache/layout/cache_growth_requirements.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/layout/paged_cache_partition.h"
#include "core/kv_cache/layout/recurrent_cache_partition.h"
#include "core/kv_cache/manager/kv_cache_manager_options.h"
#include "core/kv_cache/manager/multi_dp_group_block_manager.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "framework/batch/batch_group.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"

namespace xllm {

class VmmKVPageAllocator;
class SchedulerTaskQueue;
class KVTransferCoordinatorBase;
class HierarchyCacheConnector;
struct KVStoreLookupConfig;
class PrefillRestoreBatch;
class PrefillRestoreEstimate;
class PrefillRestoreSources;

// The cache capacity check result. CAN_ATTEMPT is advisory: allocation
// may still fail because observations are sampled and resources can race.
enum class CacheCapacityStatus : int8_t {
  CAN_ATTEMPT,
  WAIT_FOR_CAPACITY,
  EXCEEDS_CAPACITY,
};

// Chunked prefill can preserve extra headroom for active decode work.
enum class CacheCapacityCheck : int8_t {
  TOTAL_CAPACITY,
  AVAILABLE_CAPACITY,
  PRESERVE_DECODE_HEADROOM,
};

// Owns the device partitions and the connectors that populate them.
class KVCacheManager {
 public:
  struct KVCacheReservation {
    Sequence* sequence;
    size_t target_tokens;
    // Only a pending chunk needs new window blocks. Earlier rows in the
    // batch already hold their windows but still need future history.
    std::optional<size_t> chunk_end_tokens = std::nullopt;
  };

  using PrefetchDoneCallback = std::function<void(std::shared_ptr<Request>)>;

  using Options = KVCacheManagerOptions;

  explicit KVCacheManager(
      const Options& options,
      int32_t dp_size = 1,
      VmmKVPageAllocator* page_allocator = nullptr,
      const std::optional<PagedCachePartition>& paged_partition = std::nullopt,
      const std::optional<RecurrentCachePartition>& recurrent_partition =
          std::nullopt,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator =
          nullptr);

  virtual ~KVCacheManager();

  virtual bool allocate(Sequence* sequence);
  virtual bool allocate(std::vector<Sequence*>& sequences);
  virtual bool allocate(Sequence* sequence, size_t num_tokens);
  virtual CacheCapacityStatus check_cache_capacity(
      const std::vector<KVCacheReservation>& reservations,
      CacheCapacityCheck check) const;

  // PD admission reserves destinations without certifying their KV contents.
  virtual bool reserve_pd_receive(Sequence* sequence);
  bool complete_pd_receive(
      Sequence* sequence,
      const std::shared_ptr<PDCacheTransfer>& expected_operation) {
    if (sequence->kv_state().pd_transfer() != expected_operation ||
        !expected_operation || !expected_operation->receiving() ||
        !expected_operation->retire()) {
      return false;
    }
    sequence->kv_state().set_kv_cache_tokens_num(
        expected_operation->target_tokens());
    sequence->kv_state().clear_pd_transfer();
    return true;
  }

  std::vector<int32_t> take_released_embedding_ids(size_t rank);
  virtual void deallocate(Request* request);
  virtual void deallocate(std::vector<Sequence*>& sequences);
  virtual void deallocate(Sequence* sequence);

  // Profiling grows device resources without scheduling Host restoration.
  virtual bool allocate_for_profiling(Sequence* sequence, size_t num_tokens);
  // Discard the sequence without publishing its cache contents.
  virtual void deallocate_without_cache(Sequence* sequence);
  // Reject a PD request permanently only for a proven active-layout bound.
  virtual bool exceeds_decode_capacity(Sequence* sequence) const;
  bool has_sliding_window() const;
  virtual bool uses_virtual_memory() const {
    return options_.enable_vmm_kvcache();
  }
  virtual const std::string& model_id() const { return options_.model_id(); }

  virtual void begin_prefix_batch();
  virtual void prepare_prefix_consumer(Sequence* sequence);
  virtual void bind_prefix_batch(BatchGroup& batches);
  virtual void allocate_shared(Sequence* sequence);
  // Drop an uncommitted match when admission defers the prefill.
  void release_prefill_match(Sequence* sequence);
  virtual bool needs_shared_reprobe(Sequence* sequence) const;
  virtual bool supports_host_cache_restore() const;
  virtual HostCacheRestorePoint select_host_cache_restore(
      Sequence* sequence,
      size_t max_copy_units,
      const PrefillRestoreSources* sources = nullptr);
  virtual HostCacheRestorePoint estimate_host_cache_restore(
      Sequence* sequence,
      PrefillRestoreEstimate& estimate);
  virtual void trim_host_cache(Sequence* sequence,
                               const HostCacheRestorePoint& selected_restore);
  void configure_store(KVStoreLookupConfig config);
  virtual bool has_storage_prefetch() const;
  virtual void prefetch_from_storage(
      std::shared_ptr<Request> request,
      PrefetchDoneCallback done,
      const KVCacheLookupExecutor& execute_lookup = {});
  const std::shared_ptr<SchedulerTaskQueue>& scheduler_tasks() const {
    return scheduler_tasks_;
  }
  virtual void shutdown_storage_prefetch();
  virtual void publish_prefix(Sequence* sequence);
  virtual void publish_prefix(Sequence* sequence, size_t num_tokens);

  virtual float average_cache_utilization() const;

  // Read-only capacity observations neither reserve resources nor evict
  // prefixes.
  virtual std::optional<CacheGrowthRequirements> cache_growth_requirements(
      const Sequence& sequence,
      size_t num_tokens,
      int32_t dp_rank,
      std::optional<size_t> chunk_end_tokens = std::nullopt) const;
  virtual std::optional<CacheCapacitySnapshot> capacity_snapshot(
      int32_t dp_rank) const;

  // Report configured capacity. Physical backing can change with an elastic
  // cache.
  virtual uint32_t num_blocks() const;
  virtual size_t block_resource_units(BlockType type, size_t count) const;
  virtual size_t admission_capacity(int32_t dp_rank) const;
  virtual int32_t block_size() const;
  // Run on the scheduler after stopping admission. Live device blocks
  // prevent suspension, including those not yet published to the prefix cache.
  bool evict_device_prefix_cache();

  virtual std::vector<size_t> num_blocks_in_prefix_cache() const;
  virtual std::vector<size_t> num_free_blocks() const;
  virtual std::vector<size_t> num_used_blocks() const;
  virtual double kv_cache_utilization() const;

  // Predict the DP rank using the same effective headroom as allocation.
  virtual int32_t select_dp_rank() const;

  // Reserve VirtualMemory padding blocks for each DP manager.
  // Should be called after KV tensors are created.
  virtual void reserve_virtual_memory_padding_blocks();

  virtual void transfer_blocks(BatchGroup& batches);
  virtual void transfer_blocks();
  // Submit a prepared Host restore before Decode can reenter the forward batch.
  virtual bool submit_decode_restore(Sequence* sequence);
  // Pending Host writes may release device capacity. Global snapshots hold Host
  // pages.
  virtual bool has_pending_async_block_release() const;
  size_t sequence_resource_units(size_t num_tokens) const {
    const size_t tokens_per_block = block_size();
    const size_t full_blocks =
        num_tokens / tokens_per_block + (num_tokens % tokens_per_block != 0);
    return block_resource_units(BlockType::KV, full_blocks) +
           block_resource_units(BlockType::LINEAR, 1);
  }

 private:
  friend class CacheTierTestPeer;
  PrefillRestoreBatch* restore_batch_for(const Sequence& sequence) const;
  bool allocate_device(Sequence* sequence, size_t num_tokens);
  bool exceeds_total_capacity(Sequence* sequence, size_t num_tokens) const;
  bool exceeds_total_capacity(
      const std::vector<KVCacheReservation>& reservations) const;

  // Non-owning optional dependency, required for virtual-memory cache leaves.
  // The runtime retains it until this pool and its blocks have been destroyed.
  VmmKVPageAllocator* page_allocator_;
  std::vector<std::shared_ptr<KVCacheBlockLease>> prefix_batch_leases_;

 protected:
  // the options for the block manager
  Options options_;
  std::unique_ptr<KVCacheEventPublisher> event_publisher_;
  std::unique_ptr<MultiDPGroupBlockManager> device_blocks_;

 private:
  // The scheduler runs tasks from this queue while the manager supplies them.
  std::shared_ptr<SchedulerTaskQueue> scheduler_tasks_;
  std::unique_ptr<HierarchyCacheConnector> hierarchy_connector_;
  std::unique_ptr<PrefillRestoreBatch> prefill_restores_;
};

}  // namespace xllm
