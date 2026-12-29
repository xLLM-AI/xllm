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

#include <folly/Function.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kv_cache/connector/kv_connector.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/manager/multi_dp_group_block_manager.h"
#include "core/kv_cache/prefix/prefix_cache_publication.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "util/blockingconcurrentqueue.h"

namespace xllm {

class Batch;
class BatchKVTransfers;
class KVCacheManagerOptions;
class PrefillRestoreBatch;
class PrefillRestoreSources;
class Sequence;

struct HostPrefixWrite {
  Block src;
  Block dst;
  std::optional<PrefixCacheEventData> event_data = std::nullopt;
  uint32_t store_page = 0;
  std::shared_ptr<const proto::StorePrefix> store_prefix = nullptr;
};

// Owns the Host prefix cache and its pending reads and writes. Loads reuse
// existing prefixes in Device memory; writes save computed prefixes for later
// requests. Physical transfers retain both tiers until completion.
class HostKVConnector final : private KVConnector {
 public:
  HostKVConnector(
      SchedulerTaskQueue& scheduler_tasks,
      MultiDPGroupBlockManager& device_managers,
      const KVCacheManagerOptions& options,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);
  ~HostKVConnector() override;

  using SnapshotCallback = std::function<
      void(int32_t, std::vector<Block>, std::vector<BlockTransferInfo>)>;
  void require_store_prefix(bool required) {
    store_prefix_required_ = required;
  }
  void set_snapshot_callback(SnapshotCallback callback) {
    snapshot_callback_ = std::move(callback);
  }
  void finish_transfers() {
    submit_pending();
    wait_for_transfers();
  }

  // Query metadata without allocating destinations. Logical positions remain
  // on the scheduler and are bound to slots only for the selected prefix.
  class StoreProbe final {
   public:
    StoreProbe() = default;
    StoreProbe(StoreProbe&&) = default;
    ~StoreProbe();
    // The Store returns a subset of our keys in Worker slot order. Resolve
    // those slots against the same partition bindings that issued the probe.
    const CompositeBlockManager* host = nullptr;
    std::map<CachePartitionId, std::vector<Block>> cached;
    StoragePrefetchRequest keys;
    size_t base_tokens = 0;
    size_t unit_tokens = 0;
    size_t required_tail_units = 0;
  };
  StoreProbe store_prefix_keys(Sequence& sequence, size_t base_tokens) const;
  class StoreReservation final {
   public:
    StoreReservation(HostKVConnector& owner,
                     Sequence& sequence,
                     const StoreProbe& probe);
    ~StoreReservation();
    StoreReservation(const StoreReservation&) = delete;
    StoreReservation& operator=(const StoreReservation&) = delete;
    void finish(const PrefetchSummary& summary,
                bool workers_quiescent,
                bool cancelled);
    std::shared_ptr<const StoragePrefetchRequest> transfers() const {
      return transfers_;
    }

   private:
    friend class HostKVConnector;
    HostKVConnector& owner_;
    Sequence& sequence_;
    size_t base_tokens_;
    size_t unit_tokens_;
    size_t required_tail_units_;
    std::shared_ptr<StoragePrefetchRequest> transfers_ =
        std::make_shared<StoragePrefetchRequest>();
    std::vector<Block> checkpoint_;
    std::shared_ptr<KVCacheBlockLease> lease_;
    bool finished_ = false;
  };

  std::unique_ptr<StoreReservation> reserve_store_read(
      Sequence& sequence,
      const StoreProbe& probe,
      const StoragePrefetchRequest& present);

  class PrefixMatch final {
   public:
    PrefixMatch(size_t tokens, folly::Function<void(Sequence&)> mount)
        : tokens_(tokens), mount_(std::move(mount)) {}
    size_t tokens() const { return tokens_; }
    void mount(Sequence& sequence) &&;

   private:
    size_t tokens_ = 0;
    folly::Function<void(Sequence&)> mount_;
  };
  bool needs_match(Sequence* sequence) const;
  PrefixMatch lookup_prefix(Sequence& sequence, size_t hbm_tokens);

  HostCacheRestorePoint select_load(
      Sequence* sequence,
      size_t max_copy_units,
      const PrefillRestoreSources* sources = nullptr) const;

  void trim(Sequence* sequence, const HostCacheRestorePoint& selected_restore);
  void release_match(Sequence* sequence);

  // Device growth belongs to the caller. Register loads only after it has
  // reserved destinations, using the readable Device range before growth.
  void prepare_transfers(
      Sequence* sequence,
      size_t num_tokens,
      size_t restore_tokens,
      const std::map<CachePartitionId, size_t>& previous_device_cached_blocks,
      PrefillRestoreBatch* batch);
  void save(Sequence* sequence, bool defer_checkpoint = false);
  bool is_loading(Sequence* sequence) const;
  bool cancel_load(Sequence* sequence);
  bool submit_restore(Sequence& sequence);
  void submit_restore(Batch& batch, uint32_t dp_rank);
  void prepare_prefill_writeback(int32_t dp_rank, Batch& batch);
  void submit_pending();

  bool has_pending_hbm_release() const;

 private:
  // Borrow the Host partition while the restore lease pins both pages.
  class RestorePage final {
   public:
    const BlockManager* partition;
    int32_t source;
    int32_t destination;
    XXH3Key hash;

    BlockTransferInfo transfer() const {
      return {source,
              destination,
              hash.data,
              TransferType::H2D,
              partition->block_type()};
    }
  };

  struct SequenceLoad {
    size_t restore_tokens;
    std::weak_ptr<KVCacheBlockLease> lease;
    std::vector<RestorePage> mappings;
  };

  struct LoadingSequence {
    Sequence* sequence;
    size_t restore_tokens;
    std::shared_ptr<KVCacheBlockLease> lease;
  };

  class WriteReservation;
  class SlotReservation;
  std::optional<SlotReservation> reserve_slot(const Block& source,
                                              Block& slot,
                                              const uint8_t* hash);
  class RestorePlan;
  class WritePlan;

  using PendingWriteQueue =
      moodycamel::BlockingConcurrentQueue<std::shared_ptr<HostPrefixWrite>>;

  CompositeBlockManager* host_manager(int32_t dp_rank) const {
    return host_managers_[host_managers_.size() == 1 ? 0 : dp_rank].get();
  }

  friend class CacheTierTestPeer;
  SnapshotCallback snapshot_callback_;
  bool store_prefix_required_ = false;
  std::shared_ptr<const proto::StorePrefix> store_prefix(
      const Sequence& sequence,
      const CompositeBlockManager& host,
      size_t end) const;
  void complete_write(int32_t dp_rank,
                      WriteReservation& reservation,
                      const Result& result);
  void copy_blocks(uint32_t dp_rank,
                   std::optional<uint64_t> batch_id,
                   const std::vector<BlockTransferInfo>& blocks,
                   Done done);
  Plan build_restore(Batch& batch, uint32_t dp_rank);
  void submit_write(uint32_t dp_rank,
                    std::shared_ptr<WriteReservation> write,
                    Batch* batch = nullptr);
  void prepare_load(
      Sequence* sequence,
      size_t restore_tokens,
      const std::map<CachePartitionId, size_t>& previous_device_cached_blocks,
      PrefillRestoreBatch* batch);

  HostCacheRestorePoint fit_load(Sequence* sequence,
                                 size_t max_copy_units) const;

  // Device pools are borrowed. Host pools outlive every operation and lease
  // retained by this cache; the Remote loader also retires before this owner.
  MultiDPGroupBlockManager& device_managers_;
  std::vector<std::unique_ptr<CompositeBlockManager>> host_managers_;
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  std::vector<std::weak_ptr<KVCacheBlockLease>> host_restore_leases_;
  std::vector<std::weak_ptr<WriteReservation>> host_write_leases_;
  std::unordered_map<Sequence*, SequenceLoad> loading_sequences_;
  std::vector<PendingWriteQueue> pending_writes_;
  const bool layerwise_host_offload_;
  std::map<int32_t, std::vector<std::shared_ptr<KVCacheBlockLease>>>
      quarantined_reads_;
};

}  // namespace xllm
