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

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/kv_cache/events/kv_cache_event_publisher.h"
#include "core/kv_cache/layout/paged_cache_partition.h"
#include "core/kv_cache/layout/recurrent_cache_partition.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/manager/kv_cache_manager_options.h"
#include "core/kv_cache/manager/multi_dp_group_block_manager.h"

namespace xllm {

class VmmKVPageAllocator;
class KVTransferCoordinatorBase;
class HostKVConnector;
class PrefillRestoreBatch;
class RemotePrefixLoader;

class BlockManagerPool : public KVCacheManager {
 public:
  using Options = KVCacheManagerOptions;

  explicit BlockManagerPool(
      const Options& options,
      int32_t dp_size = 1,
      VmmKVPageAllocator* page_allocator = nullptr,
      const std::optional<PagedCachePartition>& paged_partition = std::nullopt,
      const std::optional<RecurrentCachePartition>& recurrent_partition =
          std::nullopt,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator =
          nullptr);

  ~BlockManagerPool() override;

  bool allocate(Sequence* sequence) override;
  bool allocate(std::vector<Sequence*>& sequences) override;
  bool allocate(Sequence* sequence, size_t num_tokens) override;
  CacheCapacityStatus check_cache_capacity(
      const std::vector<KVCacheReservation>& reservations,
      CacheCapacityCheck check) const override;
  bool try_allocate(Sequence* sequence) override;
  bool reserve_pd_receive(Sequence* sequence) override;

  void deallocate(Request* request) override;
  void deallocate(std::vector<Sequence*>& sequences) override;
  void deallocate(Sequence* sequence) override;

  bool allocate_for_profiling(Sequence* sequence, size_t num_tokens) override;
  void deallocate_without_cache(Sequence* sequence) override;
  bool exceeds_decode_capacity(Sequence* sequence) const override;
  bool uses_virtual_memory() const override {
    return options_.enable_vmm_kvcache();
  }
  const std::string& model_id() const override { return options_.model_id(); }

  void transfer_blocks(BatchGroup& batches) override;
  void transfer_blocks() override;
  bool submit_decode_restore(Sequence* sequence) override;
  bool has_pending_async_block_release() const override;
  void begin_prefix_batch() override;
  void prepare_prefix_consumer(Sequence* sequence) override;
  void bind_prefix_batch(BatchGroup& batches) override;
  void allocate_shared(Sequence* sequence) override;
  bool needs_shared_reprobe(Sequence* sequence) const override;
  bool supports_host_cache_restore() const override;
  HostCacheRestorePoint select_host_cache_restore(
      Sequence* sequence,
      size_t max_copy_units,
      const PrefillRestoreSources* sources = nullptr) override;
  HostCacheRestorePoint estimate_host_cache_restore(
      Sequence* sequence,
      PrefillRestoreEstimate& estimate) override;
  void trim_host_cache(Sequence* sequence,
                       const HostCacheRestorePoint& selected_restore) override;
  bool has_storage_prefetch() const override;
  void prefetch_from_storage(std::shared_ptr<Request> request,
                             PrefetchDoneCallback done) override;
  void set_prefetch_completion_callback(
      PrefetchCompletionCallback callback) override;
  void drain_prefetch_completions() override;
  void shutdown_storage_prefetch() override;
  void publish_prefix(Sequence* sequence) override;
  void publish_prefix(Sequence* sequence, size_t num_tokens) override;

  float average_cache_utilization() const override;

  std::optional<CacheGrowthRequirements> cache_growth_requirements(
      const Sequence& sequence,
      size_t num_tokens,
      int32_t dp_rank) const override;
  std::optional<CacheCapacitySnapshot> capacity_snapshot(
      int32_t dp_rank) const override;

  uint32_t num_blocks() const override;
  size_t block_resource_units(BlockType type, size_t count) const override;
  size_t admission_capacity(int32_t dp_rank) const override;
  int32_t block_size() const override;
  std::vector<size_t> num_blocks_in_prefix_cache() const override;
  std::vector<size_t> num_free_blocks() const override;
  std::vector<size_t> num_used_blocks() const override;
  double kv_cache_utilization() const override;

  int32_t select_dp_rank() const override;

  // Reserve VirtualMemory padding blocks for each DP manager.
  // Should be called after KV tensors are created.
  void reserve_virtual_memory_padding_blocks() override;

 private:
  KVConnector* connector() const override;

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
  // The Remote loader retires before its destination Host cache.
  std::unique_ptr<HostKVConnector> host_connector_;
  std::unique_ptr<RemotePrefixLoader> remote_prefix_loader_;
  std::unique_ptr<PrefillRestoreBatch> prefill_restores_;
};

}  // namespace xllm
