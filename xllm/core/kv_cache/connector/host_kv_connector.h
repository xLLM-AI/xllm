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

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/kv_cache/connector/kv_connector.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/manager/multi_dp_group_block_manager.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "util/blockingconcurrentqueue.h"

namespace xllm {

class Batch;
class KVCacheManagerOptions;
class PrefillRestoreBatch;
class PrefillRestoreSources;

struct HostPrefixWrite {
  Block src;
  Block dst;
  BlockType block_type = BlockType::KV;
};

// Owns the Host prefix cache and its pending reads and writes. Loads reuse
// existing prefixes in Device memory; writes save computed prefixes for later
// requests. Physical transfers retain both tiers until completion.
class HostKVConnector final : public KVConnector {
 public:
  HostKVConnector(
      MultiDPGroupBlockManager& device_managers,
      const KVCacheManagerOptions& options,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);
  ~HostKVConnector() override;

  bool needs_match(Sequence* sequence) const;
  void match(Sequence* sequence);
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
      const std::map<BlockType, size_t>& previous_device_cached_blocks,
      PrefillRestoreBatch* batch);
  void save(Sequence* sequence, bool defer_checkpoint = false);
  bool is_loading(Sequence* sequence) const;
  bool cancel_load(Sequence* sequence);
  void submit_for_batch(BatchGroup& batches) override;
  void submit_pending() override;

  bool has_pending() const override;
  void set_completion_callback(CompletionCallback callback) override;
  void drain_completions() override;

 private:
  struct SequenceLoad {
    size_t restore_tokens;
    std::weak_ptr<KVCacheBlockLease> lease;
    std::vector<BlockTransferInfo> mappings;
  };

  struct LoadingSequence {
    Sequence* sequence;
    size_t restore_tokens;
    std::shared_ptr<KVCacheBlockLease> lease;
  };

  struct LoadCompletion {
    int32_t dp_rank;
    uint64_t batch_id;
    bool success;
  };

  void prepare_prefill_writeback(int32_t dp_rank, Batch& batch);

  using PendingWriteQueue =
      moodycamel::BlockingConcurrentQueue<std::shared_ptr<HostPrefixWrite>>;

  struct WriteCompletion {
    int32_t dp_rank;
    bool success;
    std::vector<Block> host_blocks;
    std::vector<BlockType> block_types;
    std::shared_ptr<KVCacheBlockLease> lease;
  };

  CompositeBlockManager* host_manager(int32_t dp_rank) const {
    return host_managers_[host_managers_.size() == 1 ? 0 : dp_rank].get();
  }

  friend class CacheTierTestPeer;
  friend class RemotePrefixLoader;
  void submit_loads(int32_t dp_rank,
                    uint64_t batch_id,
                    std::vector<BlockTransferInfo> mappings,
                    std::vector<LoadingSequence> restoring);
  void complete_load(const LoadCompletion& completion);
  void prepare_load(
      Sequence* sequence,
      size_t restore_tokens,
      const std::map<BlockType, size_t>& previous_device_cached_blocks,
      PrefillRestoreBatch* batch);

  HostCacheRestorePoint fit_load(Sequence* sequence,
                                 size_t max_copy_units) const;

  // Device pools are borrowed. Host pools outlive every operation and lease
  // retained by this cache; the Remote loader also retires before this owner.
  MultiDPGroupBlockManager& device_managers_;
  std::vector<std::unique_ptr<CompositeBlockManager>> host_managers_;
  std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator_;
  std::vector<std::weak_ptr<KVCacheBlockLease>> host_restore_leases_;
  std::unordered_map<Sequence*, SequenceLoad> loading_sequences_;
  std::vector<std::unordered_map<uint64_t, std::vector<LoadingSequence>>>
      inflight_loads_;
  std::vector<PendingWriteQueue> pending_writes_;
  const bool layerwise_host_offload_;

  mutable std::mutex completion_mutex_;
  CompletionCallback completion_callback_;
  std::deque<LoadCompletion> completed_loads_;
  std::deque<WriteCompletion> completed_writes_;
  KVTransferTracker transfers_;
};

}  // namespace xllm
