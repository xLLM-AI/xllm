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

#include <folly/executors/ManualExecutor.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/scheduler_task_queue.h"
#include "core/framework/batch/batch_factory.h"
#include "core/framework/batch/batch_group.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/connector/global_kv_connector.h"
#include "core/kv_cache/connector/hierarchy_cache_connector.h"
#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/kv_cache/connector/prefill_restore_batch.h"
#include "core/kv_cache/layout/cache_partition_builder.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/prefix/prefix_cache_producer.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"
#include "core/kv_cache/transfer/kv_transfer_coordinator_base.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "core/util/scope_guard.h"
#include "core/util/utils.h"
#include "framework/block/grouped_cache_test_utils.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"
#include "kv_cache.pb.h"
#include "tests/core/kv_cache/deepseek_v41_flash_args.h"
#include "tests/core/kv_cache/prefix_copy_recorder.h"
#include "tests/core/kv_cache/store_metadata_test_peer.h"

namespace xllm {

// Peer that reaches inside KVCacheManager for verification of host
// leaf construction. Layout tests do not dispatch transfers, so they can omit
// the transfer coordinator.
class CacheTierTestPeer final {
 public:
  static HierarchyCacheConnector& hierarchy(KVCacheManager& pool) {
    return *pool.hierarchy_connector_;
  }
  static KVConnector::Plan build_restore(HostKVConnector& host, Batch& batch) {
    return host.build_restore(batch, /*dp_rank=*/0);
  }
  static Status submit_restore(HostKVConnector& host,
                               KVConnector::Plan plan,
                               KVConnector::OnDone done) {
    return host.submit(std::move(plan), std::move(done));
  }
  static HostKVConnector& host_connector(KVCacheManager& pool) {
    return *pool.hierarchy_connector_->host_;
  }
  static const std::vector<std::unique_ptr<CompositeBlockManager>>&
  host_block_managers(const KVCacheManager& pool) {
    return pool.hierarchy_connector_->host_->host_managers_;
  }

  static const CompositeBlockManager::LegacyLeafMap& host_leaves(
      const KVCacheManager& pool,
      int32_t dp_rank = 0) {
    return pool.hierarchy_connector_->host_->host_manager(dp_rank)
        ->leaf_entries();
  }

  static std::vector<BlockTransferInfo> pending_load_infos(
      const KVCacheManager& pool,
      std::optional<int32_t> dp_rank = std::nullopt) {
    std::vector<BlockTransferInfo> infos;
    for (const auto& [sequence, load] :
         pool.hierarchy_connector_->host_->loading_sequences_) {
      if (!dp_rank || sequence->dp_rank() == *dp_rank) {
        for (const auto& page : load.mappings) {
          infos.emplace_back(page.transfer());
        }
      }
    }
    return infos;
  }

  static CompositeBlockManager* device_composite(KVCacheManager& pool) {
    return &pool.device_blocks_->at(0);
  }

  static void dispatch_pending_h2d(KVCacheManager& pool, Sequence& sequence) {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&sequence, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
    pool.scheduler_tasks()->run_ready();
  }

  static std::unique_ptr<HostKVConnector> take_host_connector(
      KVCacheManager& pool) {
    auto hierarchy = std::move(pool.hierarchy_connector_);
    return std::move(hierarchy->host_);
  }

  static void collect_offload_pairs(KVCacheManager& pool, Sequence* sequence) {
    pool.hierarchy_connector_->host_->save(sequence);
  }

  static size_t pending_offload_pair_count(const KVCacheManager& pool) {
    size_t count = 0;
    for (const auto& queue :
         pool.hierarchy_connector_->host_->pending_writes_) {
      count += queue.size_approx();
    }
    return count;
  }

  static size_t pending_offload_pair_count(const KVCacheManager& pool,
                                           int32_t dp_rank) {
    return pool.hierarchy_connector_->host_->pending_writes_.at(dp_rank)
        .size_approx();
  }

  static void release_pending_offload_pairs(KVCacheManager& pool) {
    for (auto& queue : pool.hierarchy_connector_->host_->pending_writes_) {
      std::shared_ptr<HostPrefixWrite> pair;
      while (queue.try_dequeue(pair)) {
        pair.reset();
      }
    }
  }

  static std::vector<HostPrefixWrite> take_offload_pairs(KVCacheManager& pool,
                                                         int32_t dp_rank = 0) {
    std::vector<HostPrefixWrite> snapshot;
    auto& queue = pool.hierarchy_connector_->host_->pending_writes_.at(dp_rank);
    std::shared_ptr<HostPrefixWrite> pair;
    while (queue.try_dequeue(pair)) {
      if (pair != nullptr) {
        snapshot.emplace_back(*pair);
      }
      pair.reset();
    }
    return snapshot;
  }
};

namespace {

// Exercises real page/block ownership without device mappings or RPCs.
class HostOffloadPageAllocator final : public VmmKVPageAllocator {
 public:
  explicit HostOffloadPageAllocator(size_t max_pages) : max_pages_(max_pages) {}

  bool is_initialized() const override { return true; }
  void start_prealloc_thread(const std::string& /*model_id*/) override {}

  std::optional<VmmKVPageBatch> reserve_kv_cache_pages(
      const std::string& /*model_id*/,
      int32_t /*dp_rank*/,
      size_t count) override {
    if (count > max_pages_ - mapped_pages_.size()) {
      return std::nullopt;
    }
    VmmKVPageBatch batch;
    for (size_t index = 0; batch.page_ids.size() < count; ++index) {
      const int64_t page_id = static_cast<int64_t>(index);
      if (mapped_pages_.insert(page_id).second) {
        ++mapping_count_;
        batch.page_ids.push_back(page_id);
      }
    }
    return batch;
  }

  void free_kv_cache_pages(
      const std::string& /*model_id*/,
      int32_t /*dp_rank*/,
      const std::vector<int64_t>& virtual_page_ids) override {
    for (const int64_t page_id : virtual_page_ids) {
      EXPECT_EQ(mapped_pages_.erase(page_id), 1u);
      ++unmapping_count_;
    }
  }

  void trim_kv_cache(const std::string& /*model_id*/,
                     int32_t /*dp_rank*/) override {}

  VmmKVPageCapacity page_capacity(const std::string& model_id,
                                  int32_t dp_rank) const override {
    const size_t available = max_pages_ - mapped_pages_.size();
    const size_t reserved = get_num_reserved_virt_pages(model_id, dp_rank);
    const size_t cost = phy_pages_per_virt_page(model_id);
    return {.unmapped_virtual_pages = available - reserved,
            .reserved_virtual_pages = reserved,
            .available_physical_pages = (available - reserved) * cost,
            .physical_pages_per_virtual_page = cost};
  }
  size_t get_num_inuse_virt_pages(const std::string& /*model_id*/,
                                  int32_t /*dp_rank*/) const override {
    return mapped_pages_.size();
  }
  size_t get_num_reserved_virt_pages(const std::string& /*model_id*/,
                                     int32_t /*dp_rank*/) const override {
    return mapped_pages_.empty() ? 1 : 0;
  }
  int64_t get_virt_page_id(int64_t block_id,
                           size_t block_memory_size) const override {
    return block_id * static_cast<int64_t>(block_memory_size) /
           static_cast<int64_t>(page_size());
  }
  size_t page_size() const override { return 64; }
  size_t phy_pages_per_virt_page(
      const std::string& /*model_id*/) const override {
    return 4;
  }

  size_t mapped_pages() const { return mapped_pages_.size(); }
  size_t mapping_count() const { return mapping_count_; }
  size_t unmapping_count() const { return unmapping_count_; }

 private:
  size_t max_pages_;
  std::unordered_set<int64_t> mapped_pages_;
  size_t mapping_count_ = 0;
  size_t unmapping_count_ = 0;
};

class DeferredOffloadCoordinator final : public KVTransferCoordinatorBase {
 public:
  explicit DeferredOffloadCoordinator(size_t worker_count = 1,
                                      bool empty_results = false)
      : worker_count_(worker_count), empty_results_(empty_results) {}

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& infos) override {
    if (empty_results_) {
      return {};
    }
    last_direction = infos.front().transfer_type;
    if (*last_direction == TransferType::H2G) {
      auto& pages = store_writes.emplace_back();
      pages.reserve(infos.size());
      for (const auto& page : infos) {
        pages.emplace_back(page.block_type);
      }
    }
    count_ = static_cast<uint32_t>(infos.size());
    promises_.clear();
    promises_.resize(worker_count_);
    std::vector<folly::SemiFuture<uint32_t>> futures;
    futures.reserve(promises_.size());
    for (auto& promise : promises_) {
      futures.emplace_back(promise.getSemiFuture());
    }
    return futures;
  }
  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      uint64_t /*batch_id*/,
      const std::vector<BlockTransferInfo>& infos) override {
    EXPECT_EQ(last_direction, TransferType::H2G);
    for (const auto& info : infos) {
      EXPECT_EQ(info.transfer_type, TransferType::H2D);
    }
    restored_blocks += infos.size();
    std::vector<folly::SemiFuture<uint32_t>> receipts;
    receipts.emplace_back(
        folly::makeSemiFuture(static_cast<uint32_t>(infos.size())));
    return receipts;
  }

  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> /*request*/,
      PrefetchResult::StopPredicate /*stop_requested*/,
      PrefetchResult::DoneCallback /*done*/) override {
    ADD_FAILURE() << "Offload tests must not dispatch storage prefetches.";
  }

  size_t restored_blocks = 0;
  std::vector<std::vector<BlockType>> store_writes;
  std::optional<TransferType> last_direction;
  void finish_worker(size_t index, bool success) {
    // The last receipt can synchronously submit the next phase.
    auto promise = std::move(promises_.at(index));
    promise.setValue(success ? count_ : 0u);
  }

  void fail_worker(size_t index) {
    promises_.at(index).setException(std::runtime_error("offload RPC failed"));
  }

  std::vector<folly::SemiFuture<bool>> wait_for_host_writeback(
      uint32_t /*dp_rank*/,
      uint64_t /*batch_id*/) override {
    writeback_receipts_.clear();
    writeback_receipts_.resize(worker_count_);
    std::vector<folly::SemiFuture<bool>> futures;
    for (auto& receipt : writeback_receipts_) {
      futures.emplace_back(receipt.getSemiFuture());
    }
    return futures;
  }

  void finish_writeback(size_t index) {
    writeback_receipts_.at(index).setValue(true);
  }

 private:
  std::vector<folly::Promise<bool>> writeback_receipts_;
  size_t worker_count_ = 1;
  bool empty_results_ = false;
  uint32_t count_ = 0;
  std::vector<folly::Promise<uint32_t>> promises_;
};

class RecordingHostRestoreCoordinator final : public KVTransferCoordinatorBase {
 public:
  explicit RecordingHostRestoreCoordinator(bool deferred = false)
      : deferred_(deferred) {}

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& /*infos*/) override {
    ADD_FAILURE() << "Host restore tests must not dispatch offloads.";
    return {};
  }

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& infos) override {
    batch_id_ = batch_id;
    dispatched_infos_ = infos;
    std::vector<folly::SemiFuture<uint32_t>> futures;
    futures.reserve(1);
    if (deferred_) {
      pending_copies_.reserve(pending_copies_.size() + 1);
      auto& pending = pending_copies_.emplace_back();
      pending.count = static_cast<uint32_t>(infos.size());
      futures.emplace_back(pending.promise.getSemiFuture());
    } else {
      futures.emplace_back(
          folly::makeSemiFuture(static_cast<uint32_t>(infos.size())));
    }
    return futures;
  }

  void complete(bool success, size_t copy_index = 0) {
    auto& pending = pending_copies_.at(copy_index);
    pending.promise.setValue(success ? pending.count : 0);
  }

  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> /*request*/,
      PrefetchResult::StopPredicate /*stop_requested*/,
      PrefetchResult::DoneCallback /*done*/) override {
    ADD_FAILURE() << "Host restore tests must not prefetch storage.";
  }

  uint64_t batch_id() const { return batch_id_; }
  size_t dispatch_count() const { return pending_copies_.size(); }

  const std::vector<BlockTransferInfo>& dispatched_infos() const {
    return dispatched_infos_;
  }

 private:
  struct PendingCopy {
    folly::Promise<uint32_t> promise;
    uint32_t count = 0;
  };

  uint64_t batch_id_ = 0;
  bool deferred_;
  std::vector<PendingCopy> pending_copies_;
  std::vector<BlockTransferInfo> dispatched_infos_;
};

class LeasedStoreMetadata final : public KVStoreMetadata {
 public:
  LookupFuture lookup_prefix(uint32_t /*dp_rank*/,
                             const StoragePrefetchRequest& candidates,
                             size_t /*required_tail_units*/,
                             StoreLookupContext /*context*/) override {
    return folly::makeSemiFuture(StorePrefixMatch(
        StoreLookup{candidates, std::make_unique<Lease>(*this)}));
  }

  size_t release_count = 0;
  folly::Promise<bool> release;

 private:
  class Lease final : public StoreReadLease {
   public:
    explicit Lease(LeasedStoreMetadata& store) : store_(store) {}
    folly::SemiFuture<bool> finish() override {
      ++store_.release_count;
      return store_.release.getSemiFuture();
    }

   private:
    LeasedStoreMetadata& store_;
  };
};

class FakePrefetchCoordinator final : public KVTransferCoordinatorBase {
 public:
  explicit FakePrefetchCoordinator(size_t worker_count,
                                   int64_t timeout_ms = -1,
                                   size_t batch_size = 2)
      : worker_count_(worker_count),
        timeout_ms_(timeout_ms),
        batch_size_(batch_size) {}

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& /*infos*/) override {
    ADD_FAILURE() << "Storage-prefetch tests must not dispatch offloads.";
    return {};
  }

  std::vector<folly::SemiFuture<uint32_t>> transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      uint64_t /*batch_id*/,
      const std::vector<BlockTransferInfo>& /*infos*/) override {
    ADD_FAILURE() << "Storage-prefetch tests must not dispatch loads.";
    return {};
  }

  void prefetch_from_storage(
      uint32_t dp_rank,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override {
    CHECK(request != nullptr);
    dp_rank_ = dp_rank;
    request_ = std::move(request);
    result_ = std::make_shared<PrefetchResult>(worker_count_,
                                               *request_,
                                               batch_size_,
                                               timeout_ms_,
                                               std::move(stop_requested),
                                               std::move(done));
  }

  uint32_t dp_rank() const { return dp_rank_; }

  const StoragePrefetchRequest& request() const { return *request_; }

  const std::shared_ptr<PrefetchResult>& result() const { return result_; }

  void finish_worker(size_t worker_index,
                     size_t hit_units,
                     bool worker_ok = true,
                     bool worker_quiescent = true) {
    CHECK(result_ != nullptr);
    size_t remaining_hits = hit_units;
    for (size_t batch_index = 0;
         batch_index < request_->batch_count(batch_size_);
         ++batch_index) {
      const size_t batch_units =
          request_->batch_unit_count(batch_index, batch_size_);
      const size_t batch_hits = std::min(remaining_hits, batch_units);
      std::vector<uint8_t> gated(batch_size_, 0);
      std::vector<uint8_t> non_gated(batch_size_, 1);
      for (size_t hit = 0; hit < batch_hits; ++hit) {
        gated[hit] = 1;
      }
      const std::optional<PrefetchControl> control =
          result_->record_batch_result(worker_index, gated, non_gated);
      CHECK(control.has_value());
      remaining_hits -= batch_hits;
      if (*control == PrefetchControl::STOP) {
        break;
      }
    }
    CHECK_EQ(remaining_hits, 0u);
    result_->mark_worker_ended(worker_index, worker_ok, worker_quiescent);
  }

 private:
  size_t worker_count_ = 0;
  int64_t timeout_ms_ = -1;
  size_t batch_size_ = 2;
  uint32_t dp_rank_ = 0;
  std::shared_ptr<const StoragePrefetchRequest> request_;
  std::shared_ptr<PrefetchResult> result_;
};

KVCacheManager::Options make_flat_kv_options() {
  KVCacheManager::Options opts;
  opts.num_blocks(64)
      .host_num_blocks(128)
      .block_size(128)
      .enable_prefix_cache(true)
      .enable_host_offload(true);
  return opts;
}

KVCacheManager::Options make_flat_kv_linear_options() {
  KVCacheManager::Options opts;
  opts.num_blocks(64)
      .block_size(16)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_linear_state(true)
      .linear_state_chunk_stride(128)
      .linear_state_num_slots(64)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}});
  return opts;
}

KVCacheManager::Options make_vmm_host_offload_options() {
  KVCacheManager::Options options = make_flat_kv_options();
  options.num_blocks(8)
      .host_num_blocks(32)
      .block_size(4)
      .enable_vmm_kvcache(true)
      .virtual_block_bytes(16)
      .model_id("host-offload");
  return options;
}

void evict_device_prefix_cache(KVCacheManager& pool) {
  BlockManager* leaf = CacheTierTestPeer::device_composite(pool)
                           ->leaf_entries()
                           .at(BlockType::KV)
                           .leaf;
  const size_t capacity = leaf->num_total_blocks();
  std::vector<Block> blocks = leaf->allocate(capacity);
  ASSERT_EQ(blocks.size(), capacity);
  leaf->deallocate(blocks);
}

KVCacheManager::Options make_typed_cache_options() {
  constexpr uint32_t kBaseBlockSize = 128;
  constexpr uint32_t kWindow = 128;
  const uint32_t swa_blocks_per_seq =
      static_cast<uint32_t>(util::ceil_div<int64_t>(kWindow, kBaseBlockSize));

  KVCacheManager::Options opts;
  opts.num_blocks(4096)
      .block_size(kBaseBlockSize)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .swa_blocks_per_seq(swa_blocks_per_seq)
      .swa_num_blocks(266)
      .max_tokens_per_batch(32768)
      .max_seqs_per_batch(4)
      .grouped_partitions(
          test::grouped_cache_partitions(kBaseBlockSize, kWindow))
      .host_num_blocks_by_type(
          {{BlockType::SWA, 512}, {BlockType::C4, 128}, {BlockType::C128, 16}});
  return opts;
}

KVCacheManager::Options make_v41_cache_options() {
  CacheLayoutOptions config;
  config.block_size = 128;
  const ModelCacheLayout layout(test::deepseek_v41_flash_args(), config);
  KVCacheManager::Options options;
  options.model_id("v41")
      .num_blocks(32)
      .block_size(config.block_size)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .swa_blocks_per_seq(1)
      .swa_num_blocks(16)
      .grouped_partitions(build_grouped_cache_partitions(
          options.model_id(), layout, config.block_size))
      .host_num_blocks_by_type(
          {{BlockType::SWA, 32}, {BlockType::C1, 64}, {BlockType::C2, 32}});
  options.cache_tables(layout.cache_tables().bind(
      options.model_id(), options.grouped_partitions()));
  return options;
}

class CacheTierManagerTest : public ::testing::Test {
 protected:
  CacheTierManagerTest() { stopping_checker_.set_max_generated_tokens(16); }

  Sequence make_test_sequence(size_t index,
                              const std::vector<int32_t>& prompt_token_ids) {
    SequenceParams seq_params;
    seq_params.seq_capacity =
        std::max<size_t>(32768, prompt_token_ids.size() + 16);
    // Sequences borrow these settings, so the fixture outlives every sequence.
    seq_params.stopping_checker = &stopping_checker_;
    seq_params.sampling_param = &sampling_param_;
    seq_params.skip_special_tokens = true;
    seq_params.echo = false;
    seq_params.logprobs = false;
    seq_params.enable_schedule_overlap = false;

    torch::Tensor input_embedding;
    MMData mm_data;
    IncrementalDecoder decoder("", 1, false, false);
    return Sequence(index,
                    prompt_token_ids,
                    input_embedding,
                    mm_data,
                    std::move(decoder),
                    seq_params);
  }

 private:
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
};

std::shared_ptr<Request> make_test_request(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t sequence_count = 1) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(16);
  stopping_checker.set_max_context_len(prompt_token_ids.size() + 16);
  stopping_checker.set_ignore_eos(true);

  RequestState request_state("test",
                             prompt_token_ids,
                             sampling_param,
                             scheduler_param,
                             stopping_checker,
                             prompt_token_ids.size() + 16,
                             /*n=*/sequence_count,
                             /*best_of=*/sequence_count,
                             /*logprobs=*/false,
                             /*stream=*/false,
                             /*echo=*/false,
                             /*skip_special_tokens=*/true,
                             /*enable_schedule_overlap=*/false,
                             /*output_func=*/nullptr,
                             /*outputs_func=*/nullptr);
  return std::make_shared<Request>("request",
                                   "x-request",
                                   "time",
                                   std::move(request_state),
                                   "service-request");
}

void seed_host_prefix(BlockManager* leaf, const std::vector<int32_t>& tokens) {
  ASSERT_NE(leaf, nullptr);
  const size_t block_count = tokens.size() / leaf->block_size();
  std::vector<Block> blocks = leaf->allocate(block_count);
  ASSERT_EQ(blocks.size(), block_count);
  leaf->cache(tokens, blocks);
  leaf->deallocate(blocks);
  blocks.clear();
}

size_t count_valid_blocks(const Slice<Block>& blocks) {
  return static_cast<size_t>(
      std::count_if(blocks.begin(), blocks.end(), [](const Block& block) {
        return block.is_valid();
      }));
}

bool allocate_with_host_cache_budget(KVCacheManager* pool,
                                     Sequence* sequence,
                                     size_t num_tokens,
                                     size_t max_copy_units) {
  pool->allocate_shared(sequence);
  const HostCacheRestorePoint selected =
      pool->select_host_cache_restore(sequence, max_copy_units);
  pool->trim_host_cache(sequence, selected);
  return pool->allocate(sequence, num_tokens);
}

TEST_F(CacheTierManagerTest, DevicePrefixEvictionRejectsLiveAliases) {
  for (const bool virtual_memory : {false, true}) {
    SCOPED_TRACE(virtual_memory);
    KVCacheManager::Options options = virtual_memory
                                          ? make_vmm_host_offload_options()
                                          : make_flat_kv_options();
    options.enable_host_offload(false);
    HostOffloadPageAllocator allocator(/*max_pages=*/4);
    KVCacheManager pool(
        options, /*dp_size=*/1, virtual_memory ? &allocator : nullptr);
    const size_t prefix_tokens = 2 * options.block_size();
    const std::vector<int32_t> tokens(prefix_tokens + 1, 113);
    Sequence seed = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&seed, prefix_tokens));
    seed.kv_state().set_kv_cache_tokens_num(prefix_tokens);
    pool.deallocate(&seed);
    ASSERT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{2}));

    Sequence consumer = make_test_sequence(/*index=*/1, tokens);
    pool.allocate_shared(&consumer);
    ASSERT_EQ(consumer.kv_state().kv_cache_tokens_num(), prefix_tokens);
    EXPECT_FALSE(pool.evict_device_prefix_cache());
    pool.deallocate(&consumer);
    EXPECT_TRUE(pool.evict_device_prefix_cache());
    EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{0}));
    EXPECT_EQ(allocator.mapped_pages(), 0u);

    Sequence restored = make_test_sequence(/*index=*/2, tokens);
    pool.allocate_shared(&restored);
    EXPECT_EQ(restored.kv_state().kv_cache_tokens_num(), 0u);
  }
}

TEST_F(CacheTierManagerTest,
       PdReceiveReservesCapacityWithoutPublishingRemoteContents) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_host_offload(false).enable_disagg_pd(true);
  KVCacheManager pool(options);
  const std::vector<int32_t> tokens(513, 113);
  Sequence seed = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&seed, /*num_tokens=*/256));
  seed.kv_state().set_kv_cache_tokens_num(256);
  pool.deallocate(&seed);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{2}));

  Sequence sequence = make_test_sequence(/*index=*/1, tokens);
  ASSERT_TRUE(pool.reserve_pd_receive(&sequence));
  const auto operation = sequence.kv_state().pd_transfer();
  ASSERT_NE(operation, nullptr);
  EXPECT_EQ(operation->target_tokens(), tokens.size());
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 5u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 256u);
  pool.publish_prefix(&sequence);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{2}));

  EXPECT_TRUE(pool.complete_pd_receive(&sequence, operation));
  EXPECT_EQ(sequence.kv_state().pd_transfer(), nullptr);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), tokens.size());
  EXPECT_FALSE(pool.complete_pd_receive(&sequence, operation));
  pool.deallocate(&sequence);
  EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{4}));
}

TEST_F(CacheTierManagerTest,
       CancelledPdReceivePinsBlocksAndRejectsStaleCompletion) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_host_offload(false)
      .enable_prefix_cache(false)
      .enable_disagg_pd(true);
  KVCacheManager pool(options);
  const auto free_before = pool.num_free_blocks();
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(257, 127));
  ASSERT_TRUE(pool.reserve_pd_receive(&sequence));
  auto cancelled = sequence.kv_state().pd_transfer();
  ASSERT_NE(cancelled, nullptr);
  const auto old_blocks = sequence.kv_state().blocks(BlockType::KV);
  std::unordered_set<int32_t> old_ids;
  old_ids.reserve(old_blocks.size());
  for (const Block& block : old_blocks) {
    old_ids.insert(block.id());
  }
  pool.deallocate(&sequence);
  EXPECT_FALSE(sequence.has_any_blocks());
  EXPECT_FALSE(cancelled->retire());
  EXPECT_EQ(pool.num_used_blocks(), (std::vector<size_t>{3}));
  EXPECT_FALSE(pool.complete_pd_receive(&sequence, cancelled));

  ASSERT_TRUE(pool.reserve_pd_receive(&sequence));
  auto current = sequence.kv_state().pd_transfer();
  ASSERT_NE(current, cancelled);
  for (const Block& block : sequence.kv_state().blocks(BlockType::KV)) {
    EXPECT_FALSE(old_ids.contains(block.id()));
  }
  EXPECT_FALSE(pool.complete_pd_receive(&sequence, cancelled));
  EXPECT_EQ(sequence.kv_state().pd_transfer(), current);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(pool.num_used_blocks(), (std::vector<size_t>{6}));
  cancelled.reset();
  EXPECT_EQ(pool.num_used_blocks(), (std::vector<size_t>{3}));
  pool.deallocate_without_cache(&sequence);
  EXPECT_FALSE(current->retire());
  EXPECT_EQ(pool.num_blocks_in_prefix_cache(), (std::vector<size_t>{0}));
  current.reset();
  EXPECT_EQ(pool.num_free_blocks(), free_before);
  EXPECT_EQ(pool.num_used_blocks(), (std::vector<size_t>{0}));
}

TEST_F(CacheTierManagerTest, RestoreDonorsAreScopedToTheModelPartition) {
  auto options = make_flat_kv_options();
  KVCacheManager target(options.model_id("target"));
  KVCacheManager draft(options.model_id("draft"));
  const std::vector<int32_t> tokens(129, 37);
  Sequence donor = make_test_sequence(0, tokens);
  Sequence peer = make_test_sequence(1, tokens);
  Sequence other = make_test_sequence(2, tokens);
  for (auto* pool : {&target, &draft}) {
    seed_host_prefix(
        CacheTierTestPeer::host_leaves(*pool).at(BlockType::KV).leaf, tokens);
  }
  target.allocate_shared(&donor);
  target.allocate_shared(&peer);
  draft.allocate_shared(&other);
  PrefillRestoreEstimate estimate;
  EXPECT_EQ(target.estimate_host_cache_restore(&donor, estimate).copy_units,
            1u);
  EXPECT_EQ(target.estimate_host_cache_restore(&peer, estimate).copy_units, 0u);
  EXPECT_EQ(draft.estimate_host_cache_restore(&other, estimate).copy_units, 1u);

  ASSERT_TRUE(target.allocate(&donor, tokens.size()));
  const auto& destination = donor.kv_state().blocks(BlockType::KV).front();
  {
    PrefillRestoreBatch batch;
    batch.record(donor, /*index=*/0, destination);
    EXPECT_EQ(
        target.select_host_cache_restore(&peer, /*max_copy_units=*/0, &batch)
            .restore_target_tokens,
        128u);
    EXPECT_EQ(
        draft.select_host_cache_restore(&other, /*max_copy_units=*/0, &batch)
            .restore_target_tokens,
        0u);
  }
  target.deallocate_without_cache(&donor);
  target.deallocate_without_cache(&peer);
  draft.deallocate_without_cache(&other);
}

TEST_F(CacheTierManagerTest, SharedHostPrefixCopiesEveryPrivateDestination) {
  constexpr size_t kPromptTokens = 65;
  constexpr size_t kPrefixBlocks = 4;
  for (size_t hbm_prefix_tokens : {0u, 32u}) {
    SCOPED_TRACE(hbm_prefix_tokens);
    auto options = make_flat_kv_options();
    options.block_size(/*value=*/16).num_lookahead_tokens(/*value=*/1);
    KVCacheManager pool(options,
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        /*transfer_coordinator=*/nullptr);

    std::vector<int32_t> tokens(kPromptTokens, 41);
    auto& host = CacheTierTestPeer::host_leaves(pool);
    seed_host_prefix(host.at(BlockType::KV).leaf, tokens);
    if (hbm_prefix_tokens > 0) {
      CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
      // MTP needs the next token to prove the second 16-token block.
      seed_host_prefix(
          device->leaf_entries().at(BlockType::KV).leaf,
          std::vector<int32_t>(tokens.begin(), tokens.begin() + 33));
    }

    Sequence first = make_test_sequence(/*index=*/0, tokens);
    Sequence second = make_test_sequence(/*index=*/1, tokens);
    // Admission may pin the same Host prefix for multiple requests before
    // either request receives its own HBM allocation.
    pool.allocate_shared(&first);
    pool.allocate_shared(&second);
    ASSERT_EQ(first.kv_cache_tokens_num(), 64u);
    ASSERT_EQ(second.kv_cache_tokens_num(), 64u);
    ASSERT_EQ(first.kv_state().kv_cache_tokens_num(), hbm_prefix_tokens);
    ASSERT_EQ(second.kv_state().kv_cache_tokens_num(), hbm_prefix_tokens);
    ASSERT_TRUE(pool.allocate(&first, kPromptTokens));
    ASSERT_TRUE(pool.allocate(&second, kPromptTokens));

    const auto transfers = CacheTierTestPeer::pending_load_infos(pool);
    const size_t expected_transfers = hbm_prefix_tokens == 0 ? 8 : 4;
    EXPECT_EQ(transfers.size(), expected_transfers);
    for (Sequence* sequence : {&first, &second}) {
      const auto host_blocks = sequence->host_kv_state().blocks(BlockType::KV);
      const auto device_blocks = sequence->kv_state().blocks(BlockType::KV);
      for (size_t i = 0; i < kPrefixBlocks; ++i) {
        const size_t expected_copies = i < hbm_prefix_tokens / 16 ? 0 : 1;
        EXPECT_EQ(
            std::count_if(transfers.begin(),
                          transfers.end(),
                          [&](const BlockTransferInfo& info) {
                            return info.transfer_type == TransferType::H2D &&
                                   info.block_type == BlockType::KV &&
                                   info.src_block_id == host_blocks[i].id() &&
                                   info.dst_block_id == device_blocks[i].id();
                          }),
            expected_copies)
            << "Unexpected Host restore count for device block "
            << device_blocks[i].id() << ", logical block " << i;
      }
    }

    for (size_t i = hbm_prefix_tokens / 16; i < kPrefixBlocks; ++i) {
      EXPECT_EQ(first.host_kv_state().blocks(BlockType::KV)[i].id(),
                second.host_kv_state().blocks(BlockType::KV)[i].id());
      EXPECT_NE(first.kv_state().blocks(BlockType::KV)[i].id(),
                second.kv_state().blocks(BlockType::KV)[i].id());
    }

    ASSERT_TRUE(pool.allocate(&first, kPromptTokens));
    ASSERT_TRUE(pool.allocate(&second, kPromptTokens));
    EXPECT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(),
              expected_transfers);

    pool.deallocate(&first);
    pool.deallocate(&second);
  }
}

}  // namespace

TEST_F(CacheTierManagerTest,
       ManagerProfilingUsesDeviceGrowthWithoutHostRestore) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.block_size(4).enable_host_offload(true).instance_is_decode(false);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  KVCacheManager& manager = pool;
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(8, 61);
  seed_host_prefix(host_leaf, tokens);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  ASSERT_TRUE(manager.allocate_for_profiling(&sequence, tokens.size()));
  EXPECT_TRUE(sequence.kv_state().has_any_blocks());
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  sequence.kv_state().set_kv_cache_tokens_num(tokens.size());
  manager.deallocate_without_cache(&sequence);
  EXPECT_FALSE(sequence.has_any_blocks());
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), (std::vector<size_t>{0}));
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
}

// A flat KV layout still creates a single KV host leaf. num_total_blocks
// reports one less than the raw count because block id 0 is reserved as a
// sentinel by BlockManagerImpl.
TEST_F(CacheTierManagerTest, FlatKvHasSingleHostKvLeaf) {
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  const auto& per_dp = CacheTierTestPeer::host_block_managers(pool);
  ASSERT_EQ(per_dp.size(), 1u);
  const auto& per_type = per_dp.front()->leaf_entries();
  ASSERT_EQ(per_type.size(), 1u);
  ASSERT_TRUE(per_type.count(BlockType::KV) == 1);
  EXPECT_EQ(per_type.at(BlockType::KV).leaf->block_size(), 128);
  EXPECT_EQ(per_type.at(BlockType::KV).leaf->num_total_blocks(), 127u);
}

TEST_F(CacheTierManagerTest, HostRestoreLeaseRetainsUsageUntilFinalRelease) {
  for (const auto [submitted, cancel_first] :
       {std::pair{false, true}, {true, true}, {true, false}}) {
    SCOPED_TRACE(submitted);
    SCOPED_TRACE(cancel_first);
    auto options = make_flat_kv_options();
    options.block_size(/*value=*/16).num_lookahead_tokens(/*value=*/1);
    KVCacheManager pool(options,
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        /*transfer_coordinator=*/nullptr);
    const std::vector<int32_t> tokens(33, 41);
    auto& host = CacheTierTestPeer::host_leaves(pool);
    BlockManager* host_leaf = host.at(BlockType::KV).leaf;
    BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                    ->leaf_entries()
                                    .at(BlockType::KV)
                                    .leaf;
    seed_host_prefix(host_leaf, tokens);
    const size_t host_used = host_leaf->num_used_blocks();
    const size_t device_used = device_leaf->num_used_blocks();
    const size_t device_free = device_leaf->num_free_blocks();
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    pool.allocate_shared(&sequence);
    ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
    std::shared_ptr<KVCacheBlockLease> lease;
    if (submitted) {
      lease = sequence.take_host_restore_blocks();
      ASSERT_NE(lease, nullptr);
    }
    EXPECT_TRUE(pool.has_pending_async_block_release());
    if (!cancel_first) {
      lease.reset();
      EXPECT_GT(host_leaf->num_used_blocks(), host_used);
      EXPECT_GT(device_leaf->num_used_blocks(), device_used);
      EXPECT_FALSE(pool.has_pending_async_block_release());
    }
    pool.deallocate(&sequence);
    if (lease != nullptr) {
      EXPECT_GT(host_leaf->num_used_blocks(), host_used);
      // Uncached H2D destinations remain active while the lease pins them.
      EXPECT_EQ(device_leaf->num_used_blocks(), device_used + 2);
      EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
      EXPECT_EQ(device_leaf->num_free_blocks(), device_free - 2);
      EXPECT_TRUE(pool.has_pending_async_block_release());
    }
    lease.reset();
    EXPECT_EQ(host_leaf->num_used_blocks(), host_used);
    EXPECT_EQ(device_leaf->num_used_blocks(), device_used);
    EXPECT_EQ(device_leaf->num_free_blocks(), device_free);
    EXPECT_FALSE(pool.has_pending_async_block_release());
  }
}

TEST_F(CacheTierManagerTest, VmmOffloadPinsSourcePagesUntilCopyCompletes) {
  for (const bool success : {false, true}) {
    SCOPED_TRACE(success);
    HostOffloadPageAllocator allocator(/*max_pages=*/2);
    auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
    KVCacheManager pool(make_vmm_host_offload_options(),
                        /*dp_size=*/1,
                        &allocator,
                        std::nullopt,
                        std::nullopt,
                        coordinator);
    pool.reserve_virtual_memory_padding_blocks();
    EXPECT_EQ(pool.admission_capacity(/*dp_rank=*/0), 7u);
    BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                    ->leaf_entries()
                                    .at(BlockType::KV)
                                    .leaf;
    EXPECT_EQ(device_leaf->num_used_blocks(), 0u);
    EXPECT_DOUBLE_EQ(device_leaf->kv_cache_utilization(), 0.0);
    EXPECT_DOUBLE_EQ(pool.kv_cache_utilization(), 0.0);
    BlockManager* host_leaf =
        CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
    const std::vector<int32_t> tokens(25, 43);
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
    sequence.kv_state().set_kv_cache_tokens_num(24);
    pool.deallocate(&sequence);
    ASSERT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 6u);
    EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), 0u);
    EXPECT_TRUE(device_leaf->allocate(/*num_blocks=*/2).empty());
    EXPECT_EQ(allocator.mapped_pages(), 2u);
    EXPECT_EQ(allocator.unmapping_count(), 0u);

    pool.transfer_blocks();
    EXPECT_TRUE(pool.has_pending_async_block_release());
    EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), 0u);
    EXPECT_TRUE(device_leaf->allocate(/*num_blocks=*/2).empty());
    EXPECT_EQ(allocator.unmapping_count(), 0u);

    coordinator->finish_worker(0, success);
    pool.scheduler_tasks()->run_ready();
    EXPECT_FALSE(pool.has_pending_async_block_release());
    EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), success ? 6u : 0u);
    // Seven usable blocks force eviction across both physical pages. The
    // padding block keeps the first page mapped after the pressure ends.
    std::vector<Block> pressure = device_leaf->allocate(/*num_blocks=*/7);
    ASSERT_EQ(pressure.size(), 7u);
    EXPECT_DOUBLE_EQ(pool.kv_cache_utilization(), 1.0);
    device_leaf->deallocate(pressure);
    pressure.clear();
    EXPECT_EQ(allocator.mapped_pages(), 1u);
    EXPECT_EQ(device_leaf->num_used_blocks(), 0u);
    EXPECT_DOUBLE_EQ(device_leaf->kv_cache_utilization(), 0.0);
    EXPECT_DOUBLE_EQ(pool.kv_cache_utilization(), 0.0);
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
  }
}

TEST_F(CacheTierManagerTest,
       ForwardCompletionReleasesVirtualPagesAfterSequenceReset) {
  HostOffloadPageAllocator allocator(/*max_pages=*/2);
  KVCacheManager::Options options = make_vmm_host_offload_options();
  options.enable_prefix_cache(false).enable_host_offload(false);
  KVCacheManager pool(options, /*dp_size=*/1, &allocator);
  pool.reserve_virtual_memory_padding_blocks();
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(25, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/25));
  ASSERT_EQ(allocator.mapped_pages(), 2u);
  BatchState state;
  state.add(&sequence, /*token_budget=*/25);
  state.prepare_batch_input();
  pool.deallocate_without_cache(&sequence);
  EXPECT_EQ(allocator.mapped_pages(), 2u);
  EXPECT_EQ(allocator.unmapping_count(), 0u);
  EXPECT_GT(pool.num_used_blocks().front(), 0u);
  state.complete_forward();
  EXPECT_EQ(allocator.mapped_pages(), 1u);
  EXPECT_EQ(allocator.unmapping_count(), 1u);
  EXPECT_EQ(pool.num_used_blocks().front(), 0u);
}

TEST_F(CacheTierManagerTest,
       VmmHostRestoreMapsDestinationPagesAndPinsCancelledLease) {
  HostOffloadPageAllocator allocator(/*max_pages=*/2);
  KVCacheManager pool(make_vmm_host_offload_options(),
                      /*dp_size=*/1,
                      &allocator,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  pool.reserve_virtual_memory_padding_blocks();
  BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                  ->leaf_entries()
                                  .at(BlockType::KV)
                                  .leaf;
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(25, 47);
  seed_host_prefix(host_leaf, tokens);
  const size_t host_used = host_leaf->num_used_blocks();
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(allocator.mapping_count(), 1u);

  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  EXPECT_EQ(allocator.mapping_count(), 2u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 24u);
  const std::vector<BlockTransferInfo> infos =
      CacheTierTestPeer::pending_load_infos(pool);
  ASSERT_EQ(infos.size(), 6u);
  for (size_t index = 0; index < infos.size(); ++index) {
    EXPECT_EQ(infos[index].src_block_id,
              sequence.host_kv_state().blocks(BlockType::KV)[index].id());
    EXPECT_EQ(infos[index].dst_block_id,
              sequence.kv_state().blocks(BlockType::KV)[index].id());
  }

  auto lease = sequence.take_host_restore_blocks();
  ASSERT_NE(lease, nullptr);
  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  pool.deallocate(&sequence);
  EXPECT_TRUE(pool.has_pending_async_block_release());
  EXPECT_TRUE(device_leaf->allocate(/*num_blocks=*/2).empty());
  EXPECT_EQ(allocator.mapped_pages(), 2u);
  EXPECT_EQ(allocator.unmapping_count(), 0u);

  lease.reset();
  EXPECT_FALSE(pool.has_pending_async_block_release());
  std::vector<Block> pressure = device_leaf->allocate(/*num_blocks=*/7);
  ASSERT_EQ(pressure.size(), 7u);
  device_leaf->deallocate(pressure);
  pressure.clear();
  EXPECT_EQ(allocator.mapped_pages(), 1u);
  EXPECT_EQ(device_leaf->num_used_blocks(), 0u);
  EXPECT_DOUBLE_EQ(device_leaf->kv_cache_utilization(), 0.0);
  EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), 6u);
  EXPECT_EQ(host_leaf->num_used_blocks(), host_used);
}

TEST_F(CacheTierManagerTest,
       VmmRestoreCompletionOwnsPagesAndControlsPublication) {
  for (const bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    HostOffloadPageAllocator allocator(/*max_pages=*/2);
    auto coordinator = std::make_shared<RecordingHostRestoreCoordinator>(
        /*deferred=*/true);
    KVCacheManager pool(make_vmm_host_offload_options(),
                        /*dp_size=*/1,
                        &allocator,
                        std::nullopt,
                        std::nullopt,
                        coordinator);
    pool.reserve_virtual_memory_padding_blocks();
    BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                    ->leaf_entries()
                                    .at(BlockType::KV)
                                    .leaf;
    BlockManager* host_leaf =
        CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
    const std::vector<int32_t> tokens(25, 61);
    seed_host_prefix(host_leaf, tokens);
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
    pool.publish_prefix(&sequence);
    pool.publish_prefix(&sequence, tokens.size());
    ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
    {
      BatchGroup batches(/*dp_size=*/1);
      batches[0].add(&sequence, /*allowed_max_token=*/1);
      pool.transfer_blocks(batches);
    }
    EXPECT_TRUE(pool.has_pending_async_block_release());
    if (cancel) {
      pool.deallocate(&sequence);
      EXPECT_FALSE(sequence.kv_state().has_any_blocks());
    }
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
    EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
    EXPECT_TRUE(device_leaf->allocate(/*num_blocks=*/2).empty());
    EXPECT_EQ(allocator.unmapping_count(), 0u);

    coordinator->complete(/*success=*/true);
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
    pool.scheduler_tasks()->run_ready();
    EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), cancel ? 0u : 6u);
    EXPECT_FALSE(pool.has_pending_async_block_release());
    if (!cancel) {
      pool.deallocate(&sequence);
    }
    EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
    std::vector<Block> pressure = device_leaf->allocate(/*num_blocks=*/7);
    ASSERT_EQ(pressure.size(), 7u);
    device_leaf->deallocate(pressure);
    pressure.clear();
    EXPECT_EQ(allocator.mapped_pages(), 1u);
  }
}

TEST_F(CacheTierManagerTest,
       WorkerRestoreCompletionNotifiesWithoutPublishingSequence) {
  auto coordinator = std::make_shared<RecordingHostRestoreCoordinator>(
      /*deferred=*/true);
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  const std::vector<int32_t> tokens(513, 71);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  seed_host_prefix(host, tokens);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&sequence, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
  }
  ASSERT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);

  std::thread worker([&] { coordinator->complete(/*success=*/true); });
  worker.join();
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  // Installing a scheduler wakeup after completion must observe queued work.
  size_t notifications = 0;
  pool.scheduler_tasks()->set_wakeup([&] { ++notifications; });
  EXPECT_EQ(notifications, 1u);
  pool.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 4u);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       SharesOnlyReadOnlyRestorePagesWithinOnePrefillBatch) {
  auto transfer = std::make_shared<RecordingHostRestoreCoordinator>();
  auto options = make_flat_kv_options();
  options.num_blocks(5).host_num_blocks(12).block_size(128);
  KVCacheManager pool(
      options, 1, nullptr, std::nullopt, std::nullopt, transfer);
  std::vector<int32_t> tokens(257, 5);
  seed_host_prefix(CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf,
                   tokens);
  Sequence first = make_test_sequence(0, tokens);
  tokens.back() = 7;
  Sequence second = make_test_sequence(1, tokens);
  pool.begin_prefix_batch();
  size_t budget = 2;
  for (Sequence* seq : {&first, &second}) {
    pool.prepare_prefix_consumer(seq);
    pool.allocate_shared(seq);
    const auto selected = pool.select_host_cache_restore(seq, budget);
    ASSERT_EQ(selected.restore_target_tokens, 256u);
    ASSERT_LE(selected.copy_units, budget);
    budget -= selected.copy_units;
    pool.trim_host_cache(seq, selected);
    EXPECT_EQ(pool.check_cache_capacity({{seq, 257}},
                                        CacheCapacityCheck::AVAILABLE_CAPACITY),
              CacheCapacityStatus::CAN_ATTEMPT);
    ASSERT_TRUE(pool.allocate(seq, 257));
  }
  EXPECT_EQ(budget, 0u);
  const auto a = first.kv_state().blocks(BlockType::KV);
  const auto b = second.kv_state().blocks(BlockType::KV);
  ASSERT_EQ(a.size(), 3u);
  ASSERT_EQ(b.size(), 3u);
  EXPECT_EQ(a[0].id(), b[0].id());
  EXPECT_EQ(a[1].id(), b[1].id());
  EXPECT_NE(a[2].id(), b[2].id());
  BatchGroup batch = BatchFactory(1).create_batches({&first, &second}, {1, 1});
  pool.bind_prefix_batch(batch);
  ASSERT_EQ(transfer->batch_id(), batch[0].batch_id());
  ASSERT_EQ(transfer->dispatched_infos().size(), 2u);
  EXPECT_EQ(transfer->dispatched_infos()[0].dst_block_id, a[0].id());
  EXPECT_EQ(transfer->dispatched_infos()[1].dst_block_id, a[1].id());
  pool.scheduler_tasks()->run_ready();
  pool.deallocate_without_cache(&first);
  pool.deallocate_without_cache(&second);
}

TEST_F(CacheTierManagerTest,
       PrefillWritesPublishAfterAllWorkerReceiptsAndSaveTheOldLiveSlot) {
  auto options = make_flat_kv_linear_options();
  options.layerwise_host_offload(true).linear_state_num_slots(2);
  auto coordinator = std::make_shared<DeferredOffloadCoordinator>(2);
  KVCacheManager pool(
      options, 1, nullptr, std::nullopt, std::nullopt, coordinator);
  const auto& host = CacheTierTestPeer::host_leaves(pool);
  const std::vector<int32_t> tokens(257, 31);
  Sequence seq = make_test_sequence(0, tokens);
  int32_t live_slot = -1;
  for (size_t chunk = 0; chunk < 2; ++chunk) {
    ASSERT_TRUE(pool.allocate(&seq, (chunk + 1) * 128));
    ASSERT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
    if (chunk == 0) {
      live_slot = seq.get_linear_state_slot_id();
    } else {
      EXPECT_EQ(seq.get_linear_state_slot_id(), live_slot);
    }
    BatchGroup batch = BatchFactory(1).create_batches({&seq}, {128});
    pool.transfer_blocks(batch);
    // Input preparation advances the scheduling cursor before the Worker has
    // written any bytes. Neither the placeholder nor the real output
    // certifies the Host data.
    seq.kv_state().set_kv_cache_tokens_num((chunk + 1) * 128);
    batch[0].process_sample_output(RawForwardOutput{},
                                   BatchOutputAction::RESERVE_PENDING);
    pool.scheduler_tasks()->run_ready();
    EXPECT_EQ(host.at(BlockType::KV).leaf->num_blocks_in_prefix_cache(),
              chunk * 8);
    EXPECT_EQ(host.at(BlockType::LINEAR).leaf->num_blocks_in_prefix_cache(),
              0u);
    batch[0].process_sample_output(RawForwardOutput{},
                                   BatchOutputAction::COMMIT_PENDING);
    pool.scheduler_tasks()->run_ready();
    EXPECT_EQ(host.at(BlockType::KV).leaf->num_blocks_in_prefix_cache(),
              chunk * 8);
    coordinator->finish_writeback(0);
    pool.scheduler_tasks()->run_ready();
    EXPECT_EQ(host.at(BlockType::KV).leaf->num_blocks_in_prefix_cache(),
              chunk * 8);
    coordinator->finish_writeback(1);
    pool.scheduler_tasks()->run_ready();
    EXPECT_EQ(host.at(BlockType::KV).leaf->num_blocks_in_prefix_cache(),
              (chunk + 1) * 8);
    EXPECT_EQ(host.at(BlockType::LINEAR).leaf->num_blocks_in_prefix_cache(),
              chunk);
  }
  auto checkpoints = host.at(BlockType::LINEAR).leaf->prefix_cache_entries();
  ASSERT_EQ(checkpoints.size(), 1u);
  EXPECT_EQ(checkpoints.front().hash, seq.linear_state_hashes()[0]);
  pool.deallocate_without_cache(&seq);
}

TEST_F(CacheTierManagerTest, BatchRestoresOnlyItsSequencesAndRetiresEachLease) {
  auto transfer =
      std::make_shared<RecordingHostRestoreCoordinator>(/*deferred=*/true);
  auto options = make_flat_kv_options();
  options.num_blocks(16).host_num_blocks(8);
  KVCacheManager pool(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, transfer);
  auto* host = CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  auto* device =
      CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
  const std::vector<int32_t> keep_tokens(129, 3), cancel_tokens(129, 5),
      later_tokens(129, 7);
  for (const auto* tokens : {&keep_tokens, &cancel_tokens, &later_tokens}) {
    seed_host_prefix(host, *tokens);
  }
  Sequence keep = make_test_sequence(0, keep_tokens);
  Sequence cancel = make_test_sequence(1, cancel_tokens);
  Sequence later = make_test_sequence(2, later_tokens);
  for (Sequence* sequence : {&keep, &cancel, &later}) {
    ASSERT_TRUE(pool.allocate(sequence, 129));
  }

  {
    BatchFactory factory(/*dp_size=*/1);
    BatchGroup batches = factory.create_batches({&keep, &cancel}, {1, 1});
    pool.transfer_blocks(batches);
    EXPECT_EQ(batches[0].batch_id(), transfer->batch_id());
  }
  ASSERT_EQ(transfer->dispatch_count(), 1u);
  const auto& mappings = transfer->dispatched_infos();
  ASSERT_EQ(mappings.size(), 2u);
  EXPECT_EQ(mappings[0].dst_block_id,
            keep.kv_state().blocks(BlockType::KV)[0].id());
  EXPECT_EQ(mappings[1].dst_block_id,
            cancel.kv_state().blocks(BlockType::KV)[0].id());

  pool.deallocate(&cancel);
  // The forward batch and the cancelled sequence have both released their
  // references. The in-flight copy still owns its Host and device blocks.
  EXPECT_EQ(host->evict_prefix_cache(3), 0u);
  EXPECT_TRUE(device->allocate_shared(keep_tokens).empty());
  EXPECT_TRUE(device->allocate_shared(cancel_tokens).empty());
  const size_t held = device->num_used_blocks();
  transfer->complete(true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(device->num_used_blocks() + 1, held);
  EXPECT_EQ(host->evict_prefix_cache(3), 1u);
  auto restored = device->allocate_shared(keep_tokens);
  ASSERT_EQ(restored.size(), 1u);
  EXPECT_EQ(restored.front().id(),
            keep.kv_state().blocks(BlockType::KV)[0].id());
  EXPECT_TRUE(device->allocate_shared(cancel_tokens).empty());
  EXPECT_TRUE(device->allocate_shared(later_tokens).empty());
  Block::release(std::move(restored));

  {
    BatchGroup next(1);
    next[0].add(&later, /*allowed_max_token=*/1);
    pool.transfer_blocks(next);
  }
  ASSERT_EQ(transfer->dispatch_count(), 2u);
  ASSERT_EQ(transfer->dispatched_infos().size(), 1u);
  EXPECT_EQ(transfer->dispatched_infos()[0].dst_block_id,
            later.kv_state().blocks(BlockType::KV)[0].id());
  transfer->complete(true, /*copy_index=*/1);
  pool.scheduler_tasks()->run_ready();
  pool.deallocate_without_cache(&keep);
  pool.deallocate_without_cache(&later);
}

TEST_F(CacheTierManagerTest, HostRestorePlanRetiresOnceAndCanOutliveItsBatch) {
  auto transfers = std::make_shared<RecordingHostRestoreCoordinator>(true);
  KVCacheManager pool(make_flat_kv_options(),
                      1,
                      nullptr,
                      std::nullopt,
                      std::nullopt,
                      transfers);
  std::vector<int32_t> tokens(129, 37);
  auto* host = CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  seed_host_prefix(host, tokens);
  Sequence sequence = make_test_sequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  auto& connector = CacheTierTestPeer::host_connector(pool);
  KVConnector::Plan abandoned;
  {
    auto batches = BatchFactory(1).create_batches({&sequence}, {1});
    abandoned = CacheTierTestPeer::build_restore(connector, batches[0]);
    ASSERT_NE(abandoned, nullptr);
  }
  size_t notifications = 0;
  auto on_done = [&](const KVConnector::Result& result) {
    ++notifications;
    EXPECT_EQ(result.outcome, KVConnector::Outcome::CANCELLED);
  };
  ASSERT_TRUE(
      CacheTierTestPeer::submit_restore(connector, abandoned, on_done).ok());
  EXPECT_FALSE(
      CacheTierTestPeer::submit_restore(connector, abandoned, on_done).ok());
  EXPECT_EQ(transfers->dispatch_count(), 0u);
  EXPECT_EQ(notifications, 0u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(notifications, 1u);
  abandoned.reset();
  auto batches = BatchFactory(1).create_batches({&sequence}, {1});
  pool.transfer_blocks(batches);
  EXPECT_EQ(transfers->dispatch_count(), 1u);
  transfers->complete(true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(notifications, 1u);
  pool.deallocate_without_cache(&sequence);
}

TEST_F(CacheTierManagerTest,
       CancelledCopyCannotPublishTheNextRestoreOfTheSameSequence) {
  auto coordinator = std::make_shared<RecordingHostRestoreCoordinator>(
      /*deferred=*/true);
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  const std::vector<int32_t> tokens(513, 73);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  seed_host_prefix(host, tokens);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  BatchGroup first(/*dp_size=*/1);
  first[0].add(&sequence, /*allowed_max_token=*/1);
  pool.transfer_blocks(first);
  const int32_t cancelled_destination =
      sequence.kv_state().blocks(BlockType::KV).front().id();
  pool.deallocate_without_cache(&sequence);

  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  EXPECT_NE(sequence.kv_state().blocks(BlockType::KV).front().id(),
            cancelled_destination);
  BatchGroup second(/*dp_size=*/1);
  second[0].add(&sequence, /*allowed_max_token=*/1);
  pool.transfer_blocks(second);
  coordinator->complete(/*success=*/true, /*copy_index=*/0);
  pool.scheduler_tasks()->run_ready();
  pool.publish_prefix(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_TRUE(pool.has_pending_async_block_release());

  coordinator->complete(/*success=*/true, /*copy_index=*/1);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 4u);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, VmmRestoreCompletionPublishesOnlyRestoredTokens) {
  HostOffloadPageAllocator allocator(/*max_pages=*/2);
  auto coordinator = std::make_shared<RecordingHostRestoreCoordinator>(
      /*deferred=*/true);
  KVCacheManager pool(make_vmm_host_offload_options(),
                      /*dp_size=*/1,
                      &allocator,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  pool.reserve_virtual_memory_padding_blocks();
  BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                  ->leaf_entries()
                                  .at(BlockType::KV)
                                  .leaf;
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(25, 67);
  seed_host_prefix(host_leaf, std::vector<int32_t>(17, 67));
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 16u);
  {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&sequence, /*allowed_max_token=*/8);
    pool.transfer_blocks(batches);
  }

  // ForwardInputBuilder advances this cursor before the queued forward runs.
  // An overlapping schedule can drain H2D completion during that forward.
  sequence.kv_state().set_kv_cache_tokens_num(24);
  coordinator->complete(/*success=*/true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 24u);
  EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 4u);

  pool.publish_prefix(&sequence, /*num_tokens=*/24);
  EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 6u);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       VmmCancelledUndispatchedRestoreIsNotCachedOrTransferred) {
  HostOffloadPageAllocator allocator(/*max_pages=*/4);
  auto coordinator = std::make_shared<RecordingHostRestoreCoordinator>();
  KVCacheManager::Options options = make_vmm_host_offload_options();
  options.num_blocks(16).model_id("cancelled-host-restore");
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      &allocator,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  pool.reserve_virtual_memory_padding_blocks();
  BlockManager* device_leaf = CacheTierTestPeer::device_composite(pool)
                                  ->leaf_entries()
                                  .at(BlockType::KV)
                                  .leaf;
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(25, 59);
  seed_host_prefix(host_leaf, tokens);

  Sequence cancelled = make_test_sequence(/*index=*/0, tokens);
  Sequence scheduled = make_test_sequence(/*index=*/1, tokens);
  ASSERT_TRUE(pool.allocate(&cancelled, tokens.size()));
  ASSERT_TRUE(pool.allocate(&scheduled, tokens.size()));
  std::unordered_set<int32_t> cancelled_destination_ids;
  for (const Block& block : cancelled.kv_state().blocks(BlockType::KV)) {
    cancelled_destination_ids.insert(block.id());
  }
  std::unordered_set<int32_t> scheduled_destination_ids;
  for (const Block& block : scheduled.kv_state().blocks(BlockType::KV)) {
    scheduled_destination_ids.insert(block.id());
  }
  ASSERT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(), 12u);

  pool.deallocate(&cancelled);
  EXPECT_EQ(device_leaf->num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
  const std::vector<BlockTransferInfo> pending =
      CacheTierTestPeer::pending_load_infos(pool);
  ASSERT_EQ(pending.size(), 6u);
  for (const BlockTransferInfo& info : pending) {
    EXPECT_TRUE(scheduled_destination_ids.contains(info.dst_block_id));
    EXPECT_FALSE(cancelled_destination_ids.contains(info.dst_block_id));
  }

  {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&scheduled, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
  }
  ASSERT_EQ(coordinator->dispatched_infos().size(), 6u);
  for (const BlockTransferInfo& info : coordinator->dispatched_infos()) {
    EXPECT_TRUE(scheduled_destination_ids.contains(info.dst_block_id));
  }
  pool.deallocate(&scheduled);
}

TEST_F(CacheTierManagerTest, VmmChunkGrowthOffloadsEachCompletedBlockOnce) {
  HostOffloadPageAllocator allocator(/*max_pages=*/2);
  {
    auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
    KVCacheManager pool(make_vmm_host_offload_options(),
                        /*dp_size=*/1,
                        &allocator,
                        std::nullopt,
                        std::nullopt,
                        coordinator);
    pool.reserve_virtual_memory_padding_blocks();
    const std::vector<int32_t> tokens(13, 53);
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/4));
    EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
    for (size_t completed_tokens : {4u, 8u, 12u}) {
      sequence.kv_state().set_kv_cache_tokens_num(completed_tokens);
      ASSERT_TRUE(pool.allocate(&sequence,
                                std::min(tokens.size(), completed_tokens + 4)));
      EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool),
                completed_tokens / 4);
    }
    pool.deallocate(&sequence);
    EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 3u);
    pool.transfer_blocks();
    coordinator->finish_worker(0, true);
    pool.scheduler_tasks()->run_ready();
    EXPECT_FALSE(pool.has_pending_async_block_release());
    EXPECT_EQ(CacheTierTestPeer::host_leaves(pool)
                  .at(BlockType::KV)
                  .leaf->num_blocks_in_prefix_cache(),
              3u);
  }
  EXPECT_EQ(allocator.mapped_pages(), 0u);
  EXPECT_EQ(allocator.mapping_count(), allocator.unmapping_count());
}

TEST_F(CacheTierManagerTest, KvEventsPublishHostOnlyAfterSuccessfulCopy) {
  for (bool disagg_pd : {false, true}) {
    SCOPED_TRACE(disagg_pd);
    for (bool success : {false, true}) {
      auto journal = std::make_shared<KVCacheEventJournal>();
      auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
      KVCacheManager::Options options = make_flat_kv_options();
      options.event_journal(journal).enable_disagg_pd(disagg_pd);
      KVCacheManager pool(options,
                          /*dp_size=*/1,
                          /*page_allocator=*/nullptr,
                          std::nullopt,
                          std::nullopt,
                          coordinator);
      std::vector<int32_t> tokens(512, 17);
      Sequence sequence = make_test_sequence(/*index=*/0, tokens);
      ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
      sequence.kv_state().set_kv_cache_tokens_num(tokens.size());
      pool.deallocate(&sequence);
      auto host_count = [&]() {
        const nlohmann::json state = journal->read("", 0);
        return static_cast<size_t>(std::count_if(
            state["events"].begin(),
            state["events"].end(),
            [](const auto& event) { return event["medium"] == "cpu"; }));
      };
      EXPECT_EQ(host_count(), 0);
      EXPECT_EQ(journal->read("", 0)["events"].size(), 4);
      pool.transfer_blocks();
      EXPECT_EQ(host_count(), 0);
      coordinator->finish_worker(/*index=*/0, success);
      EXPECT_EQ(host_count(), 0);
      pool.scheduler_tasks()->run_ready();
      EXPECT_EQ(host_count(), success ? 4 : 0);
      EXPECT_FALSE(pool.has_pending_async_block_release());
      evict_device_prefix_cache(pool);
      EXPECT_EQ(journal->read("", 0)["events"].size(), success ? 4 : 0);
    }
  }
}

TEST_F(CacheTierManagerTest,
       HostEventsCarryMetadataBeforeDeviceProducerCompletes) {
  for (bool layerwise : {false, true}) {
    SCOPED_TRACE(layerwise);
    auto journal = std::make_shared<KVCacheEventJournal>();
    const auto initial = journal->read("", 0);
    auto coordinator =
        std::make_shared<DeferredOffloadCoordinator>(/*worker_count=*/2);
    KVCacheManager::Options options = make_flat_kv_options();
    options.block_size(4).layerwise_host_offload(layerwise).event_journal(
        journal);
    KVCacheManager pool(options,
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        coordinator);
    const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/8));
    auto producer = std::make_shared<PrefixCacheProducer>(
        PrefixCacheProducer::new_domain(), /*step=*/1);
    sequence.kv_state().set_prefix_producer(producer);
    BatchGroup batch = BatchFactory(1).create_batches({&sequence}, {8});
    if (layerwise) {
      pool.transfer_blocks(batch);
    }
    sequence.kv_state().set_kv_cache_tokens_num(8);
    pool.publish_prefix(&sequence);
    producer->submit();
    EXPECT_TRUE(journal->read("", 0)["events"].empty());
    if (layerwise) {
      // Exercise receipt completion independently of the producer callback:
      // confirmed Host bytes need no published Device event to be advertised.
      const auto transfers = batch[0].bind_kv_transfers().lock();
      ASSERT_NE(transfers, nullptr);
      transfers->complete();
    } else {
      CacheTierTestPeer::collect_offload_pairs(pool, &sequence);
      pool.transfer_blocks();
    }
    if (layerwise) {
      coordinator->finish_writeback(/*index=*/0);
    } else {
      coordinator->finish_worker(/*index=*/0, /*success=*/true);
    }
    pool.scheduler_tasks()->run_ready();
    EXPECT_TRUE(journal->read("", 0)["events"].empty());
    if (layerwise) {
      coordinator->finish_writeback(/*index=*/1);
    } else {
      coordinator->finish_worker(/*index=*/1, /*success=*/true);
    }
    pool.scheduler_tasks()->run_ready();
    const nlohmann::json host =
        journal->read(initial["epoch"], initial["cursor"])["events"];
    ASSERT_TRUE(journal->enabled());
    ASSERT_EQ(host.size(), 2u);
    EXPECT_EQ(host[0]["medium"], "cpu");
    EXPECT_EQ(host[0]["token_ids"], (std::vector<int32_t>{1, 2, 3, 4}));
    EXPECT_EQ(host[0]["block_index"], 0u);
    EXPECT_EQ(host[0]["parent_hash"], "");
    EXPECT_EQ(host[1]["medium"], "cpu");
    EXPECT_EQ(host[1]["token_ids"], (std::vector<int32_t>{5, 6, 7, 8}));
    EXPECT_EQ(host[1]["block_index"], 1u);
    EXPECT_EQ(host[1]["parent_hash"], host[0]["block_hash"]);

    producer->complete();
    const nlohmann::json both =
        journal->read(initial["epoch"], initial["cursor"])["events"];
    ASSERT_TRUE(journal->enabled());
    ASSERT_EQ(both.size(), 4u);
    for (const auto& event : both) {
      const size_t index = event["block_index"].get<size_t>();
      EXPECT_EQ(event["block_hash"], host[index]["block_hash"]);
      EXPECT_EQ(event["parent_hash"], host[index]["parent_hash"]);
      EXPECT_EQ(event["token_ids"], host[index]["token_ids"]);
    }
    pool.deallocate_without_cache(&sequence);
  }
}

TEST_F(CacheTierManagerTest,
       FailedHostCopyDoesNotPublishPendingDeviceMetadata) {
  auto journal = std::make_shared<KVCacheEventJournal>();
  auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
  KVCacheManager::Options options = make_flat_kv_options();
  options.block_size(4).event_journal(journal);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  const std::vector<int32_t> tokens{1, 2, 3, 4, 5};
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/4));
  auto producer = std::make_shared<PrefixCacheProducer>(
      PrefixCacheProducer::new_domain(), /*step=*/1);
  sequence.kv_state().set_prefix_producer(producer);
  sequence.kv_state().set_kv_cache_tokens_num(4);
  pool.publish_prefix(&sequence);
  CacheTierTestPeer::collect_offload_pairs(pool, &sequence);
  pool.transfer_blocks();
  coordinator->finish_worker(/*index=*/0, /*success=*/false);
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
  producer->complete();
  const nlohmann::json events = journal->read("", 0)["events"];
  ASSERT_TRUE(journal->enabled());
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0]["medium"], "gpu");
  pool.deallocate_without_cache(&sequence);
}

TEST_F(CacheTierManagerTest, EmptyCopyResultsDoNotAdvertiseHostResidency) {
  auto journal = std::make_shared<KVCacheEventJournal>();
  auto coordinator = std::make_shared<DeferredOffloadCoordinator>(
      /*worker_count=*/1, /*empty_results=*/true);
  KVCacheManager::Options options = make_flat_kv_options();
  options.event_journal(journal);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  std::vector<int32_t> tokens(256, 23);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(tokens.size());
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  pool.scheduler_tasks()->run_ready();
  const nlohmann::json state = journal->read("", 0);
  ASSERT_EQ(state["events"].size(), 2);
  for (const auto& event : state["events"]) {
    EXPECT_EQ(event["medium"], "gpu");
  }
  EXPECT_FALSE(pool.has_pending_async_block_release());
  evict_device_prefix_cache(pool);
  EXPECT_TRUE(journal->read("", 0)["events"].empty());
}

// A typed SWA/C4/C128 layout creates matching Host leaves with the expected
// block_size and count. num_total_blocks() reports one less than the raw
// count because block id 0 is reserved as a sentinel by BlockManagerImpl and
// SlidingWindowBlockManager (a subclass).
TEST_F(CacheTierManagerTest, TypedLayoutHasSwaC4C128HostLeaves) {
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  const auto& per_dp = CacheTierTestPeer::host_block_managers(pool);
  ASSERT_EQ(per_dp.size(), 1u);
  const auto& per_type = per_dp.front()->leaf_entries();
  ASSERT_EQ(per_type.size(), 3u);

  // SWA: gap-tolerant leaf with the base block size.
  ASSERT_TRUE(per_type.count(BlockType::SWA) == 1);
  EXPECT_EQ(per_type.at(BlockType::SWA).leaf->block_size(), 128);
  EXPECT_EQ(per_type.at(BlockType::SWA).leaf->num_total_blocks(), 511u);

  // C4: block_size = base * 4.
  ASSERT_TRUE(per_type.count(BlockType::C4) == 1);
  EXPECT_EQ(per_type.at(BlockType::C4).leaf->block_size(), 128 * 4);
  EXPECT_EQ(per_type.at(BlockType::C4).leaf->num_total_blocks(), 127u);

  // C128: block_size = base * 128.
  ASSERT_TRUE(per_type.count(BlockType::C128) == 1);
  EXPECT_EQ(per_type.at(BlockType::C128).leaf->block_size(), 128 * 128);
  EXPECT_EQ(per_type.at(BlockType::C128).leaf->num_total_blocks(), 15u);
}

// Multi-DP: each DP rank owns its own host leaf triplet with fresh block-id
// spaces.
TEST_F(CacheTierManagerTest, TypedLayoutHasPerDpRankLeaves) {
  constexpr int32_t kDpSize = 2;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/kDpSize,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  const auto& per_dp = CacheTierTestPeer::host_block_managers(pool);
  ASSERT_EQ(per_dp.size(), static_cast<size_t>(kDpSize));
  for (const auto& composite : per_dp) {
    const auto& per_type = composite->leaf_entries();
    EXPECT_EQ(per_type.size(), 3u);
    EXPECT_TRUE(per_type.count(BlockType::SWA) == 1);
    EXPECT_TRUE(per_type.count(BlockType::C4) == 1);
    EXPECT_TRUE(per_type.count(BlockType::C128) == 1);
  }
}

TEST_F(CacheTierManagerTest, DecodeTypedLayoutKeepsSwaHostLeafForOffloadOnly) {
  KVCacheManager::Options options = make_typed_cache_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);

  const auto& per_type = CacheTierTestPeer::host_leaves(pool);
  ASSERT_EQ(per_type.size(), 3u);
  ASSERT_TRUE(per_type.count(BlockType::SWA) == 1);
  ASSERT_TRUE(per_type.count(BlockType::C4) == 1);
  ASSERT_TRUE(per_type.count(BlockType::C128) == 1);

  // Decode never probes or restores Host SWA, but it still needs an SWA Host
  // destination so completed decode blocks can be offloaded. Compressed leaves
  // continue to participate in prefix matching.
  EXPECT_FALSE(per_type.at(BlockType::SWA).supports_prefix_cache);
  EXPECT_TRUE(per_type.at(BlockType::C4).supports_prefix_cache);
  EXPECT_TRUE(per_type.at(BlockType::C128).supports_prefix_cache);
}

TEST_F(CacheTierManagerTest, DecodeTypedLayoutProbesOnlyDeviceC4C128) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager::Options options = make_typed_cache_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 83);

  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(device->leaf_entries().at(BlockType::C4).leaf, tokens);
  seed_host_prefix(device->leaf_entries().at(BlockType::C128).leaf, tokens);
  seed_host_prefix(host.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  sequence.kv_state().set_kv_cache_tokens_num(kPromptTokens);
  ASSERT_EQ(sequence.stage(), SequenceStage::DECODE);
  EXPECT_TRUE(pool.needs_shared_reprobe(&sequence));
  pool.allocate_shared(&sequence);

  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::SWA), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C4), 32u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C128), 1u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 16384u);
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest,
       DecodeTypedLayoutOffloadsNonPrefixSwaAndCompressedLeaves) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager::Options options = make_typed_cache_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 89);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  sequence.kv_state().set_kv_cache_tokens_num(kPromptTokens);
  ASSERT_TRUE(pool.allocate(&sequence, kPromptTokens));
  sequence.kv_state().set_kv_cache_tokens_num(kPromptTokens);
  pool.deallocate(&sequence);

  // The active SWA window crosses the previous complete block and the partial
  // tail block. Offload the complete SWA block together with the complete C128
  // cache unit (32 C4 blocks plus one C128 checkpoint).
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 34u);
}

TEST_F(CacheTierManagerTest, AllocateSharedMountsMatchesWithoutH2d) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 5);
  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);

  EXPECT_EQ(sequence.kv_cache_tokens_num(), 16384u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 1u);
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_TRUE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest, AllocateSharedAdvertisesC128AlignedCopyUnits) {
  constexpr size_t kPromptTokens = 65537;
  KVCacheManager::Options options = make_typed_cache_options();
  options.host_num_blocks_by_type(
      {{BlockType::SWA, 640}, {BlockType::C4, 160}, {BlockType::C128, 8}});
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 6);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);

  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 65536u);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::SWA), 512u);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::C4), 128u);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::C128), 4u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 65536u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 4u);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/3);
  EXPECT_EQ(selected.restore_target_tokens, 49152u);
  EXPECT_EQ(selected.copy_units, 3u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  pool.trim_host_cache(&sequence, selected);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 49152u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 49152u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::SWA), 512u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C4), 128u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C128), 4u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::SWA), 384u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::C4), 96u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::C128), 3u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       V41RestoresOffloadedSourceCheckpointAndCancelsLoad) {
  const auto options = make_v41_cache_options();
  auto transfers = std::make_shared<DeferredOffloadCoordinator>();
  KVCacheManager pool(
      options, 1, nullptr, std::nullopt, std::nullopt, transfers);
  const std::vector<int32_t> tokens(769, 19);
  Sequence producer = make_test_sequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&producer, 512));
  producer.kv_state().set_kv_cache_tokens_num(512);
  pool.deallocate(&producer);
  // Two checkpoints, each with two C1 pages, one C2 page and one window.
  ASSERT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 8u);
  pool.transfer_blocks();
  transfers->finish_worker(0, true);
  pool.scheduler_tasks()->run_ready();
  ASSERT_TRUE(pool.evict_device_prefix_cache());

  Sequence first = make_test_sequence(1, tokens);
  Sequence second = make_test_sequence(2, tokens);
  pool.allocate_shared(&first);
  pool.allocate_shared(&second);
  ASSERT_EQ(first.host_kv_state().kv_cache_tokens_num(), 512u);
  EXPECT_FALSE(first.host_kv_state().swa_replay_start());
  PrefillRestoreEstimate estimate;
  EXPECT_EQ(pool.estimate_host_cache_restore(&first, estimate).copy_units, 2u);
  EXPECT_EQ(pool.estimate_host_cache_restore(&second, estimate).copy_units, 0u);
  pool.deallocate(&second);

  ASSERT_TRUE(pool.allocate(&first, 640));
  const auto& decoder = options.cache_tables()->decoder_window()->partition_id;
  EXPECT_EQ(first.host_kv_state().num_blocks(decoder), 0u);
  EXPECT_EQ(first.kv_state().view(decoder).resident_blocks, 1u);
  EXPECT_EQ(first.kv_state().kv_cache_tokens_num(), 512u);
  const auto copies = CacheTierTestPeer::pending_load_infos(pool);
  EXPECT_EQ(
      std::ranges::count(copies, BlockType::C1, &BlockTransferInfo::block_type),
      4);
  EXPECT_EQ(
      std::ranges::count(copies, BlockType::C2, &BlockTransferInfo::block_type),
      2);
  EXPECT_EQ(std::ranges::count(
                copies, BlockType::SWA, &BlockTransferInfo::block_type),
            1);
  pool.deallocate(&first);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_FALSE(pool.has_pending_async_block_release());
  Sequence retry = make_test_sequence(3, tokens);
  pool.allocate_shared(&retry);
  EXPECT_EQ(retry.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(retry.host_kv_state().kv_cache_tokens_num(), 512u);
  pool.deallocate(&retry);
}

TEST_F(CacheTierManagerTest, V41RequiresBothHistoriesAndTheSelectedWindow) {
  const auto options = make_v41_cache_options();
  KVCacheManager pool(options);
  const std::vector<int32_t> tokens(1409, 13);
  const auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::C1).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C2).leaf, std::vector<int32_t>(1024, 13));
  // At 1280 the C2 history is incomplete. Both 1024 and the copy-budget
  // boundary at 512 lack a window, so each selection must step back.
  auto* window = host.at(BlockType::SWA).leaf;
  auto blocks = window->allocate(3);
  ASSERT_EQ(blocks.size(), 3u);
  std::vector<Block> sparse(10);
  sparse[1] = std::move(blocks[0]);
  sparse[5] = std::move(blocks[1]);
  sparse[9] = std::move(blocks[2]);
  window->cache(tokens, sparse);
  window->deallocate(sparse);

  Sequence sequence = make_test_sequence(0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 768u);
  const auto selected = pool.select_host_cache_restore(&sequence, 2);
  EXPECT_EQ(selected.restore_target_tokens, 256u);
  EXPECT_EQ(selected.copy_units, 1u);
  pool.trim_host_cache(&sequence, selected);
  ASSERT_TRUE(pool.allocate(&sequence, 384));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 256u);
  EXPECT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(), 4u);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, SuccessfulAllocateBuildsTypedC128AlignedH2dPlan) {
  constexpr size_t kPromptTokens = 20001;
  constexpr size_t kSafeHitTokens = 16384;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 7);

  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool,
      &sequence,
      /*num_tokens=*/kPromptTokens,
      /*max_copy_units=*/std::numeric_limits<size_t>::max()));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), kSafeHitTokens);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kSafeHitTokens);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::SWA), 128u);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::C4), 32u);
  EXPECT_EQ(sequence.host_kv_state().shared_blocks_num(BlockType::C128), 1u);

  const std::vector<BlockTransferInfo> infos =
      CacheTierTestPeer::pending_load_infos(pool);
  size_t swa_count = 0;
  size_t c4_count = 0;
  size_t c128_count = 0;
  for (const BlockTransferInfo& info : infos) {
    EXPECT_EQ(info.transfer_type, TransferType::H2D);
    const Slice<Block> host_blocks =
        sequence.host_kv_state().blocks(info.block_type);
    const Slice<Block> hbm_blocks = sequence.kv_state().blocks(info.block_type);
    const auto host_it = std::find_if(
        host_blocks.begin(), host_blocks.end(), [&](const Block& b) {
          return b.id() == info.src_block_id;
        });
    const auto hbm_it =
        std::find_if(hbm_blocks.begin(), hbm_blocks.end(), [&](const Block& b) {
          return b.id() == info.dst_block_id;
        });
    ASSERT_NE(host_it, host_blocks.end());
    ASSERT_NE(hbm_it, hbm_blocks.end());
    const XXH3Key hbm_hash(hbm_it->get_immutable_hash_value());
    EXPECT_TRUE(XXH3Key(host_it->get_immutable_hash_value()) == hbm_hash);
    EXPECT_TRUE(XXH3Key(info.hash_key) == hbm_hash);
    switch (info.block_type) {
      case BlockType::SWA:
        ++swa_count;
        break;
      case BlockType::C4:
        ++c4_count;
        break;
      case BlockType::C128:
        ++c128_count;
        break;
      default:
        ADD_FAILURE() << "Unexpected H2D block type: "
                      << static_cast<int32_t>(info.block_type);
    }
  }
  EXPECT_EQ(swa_count, 1u);
  EXPECT_EQ(c4_count, 32u);
  EXPECT_EQ(c128_count, 1u);
}

TEST_F(CacheTierManagerTest, MissingHostHistoryDisablesPartialPrefixRestore) {
  auto options = make_typed_cache_options();
  options.host_num_blocks_by_type(
      {{BlockType::SWA, 512}, {BlockType::C128, 16}});
  KVCacheManager pool(options, /*dp_size=*/1);
  const std::vector<int32_t> tokens(16385, 17);
  const auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 0u);
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest, IncompleteTiersDoNotCombineIntoHostRestore) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 17);

  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(device->leaf_entries().at(BlockType::C4).leaf, tokens);
  seed_host_prefix(device->leaf_entries().at(BlockType::C128).leaf, tokens);
  seed_host_prefix(host.at(BlockType::SWA).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 0u);

  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool,
      &sequence,
      /*num_tokens=*/kPromptTokens,
      /*max_copy_units=*/std::numeric_limits<size_t>::max()));

  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_GE(sequence.kv_state().current_max_tokens_capacity(), kPromptTokens);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_GE(sequence.host_kv_state().current_max_tokens_capacity(),
            kPromptTokens);
  const std::vector<BlockTransferInfo> infos =
      CacheTierTestPeer::pending_load_infos(pool);
  EXPECT_TRUE(infos.empty());
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       PartialDsv4PrefillDoesNotReprobeAnUnmatchedHostTier) {
  constexpr size_t kPromptTokens = 20001;
  constexpr size_t kSharedTokens = 16384;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 41);
  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  // Model an HBM prefix retained after a failed allocation, while the released
  // Host tier still needs a fresh probe. Every typed leaf must cover the same
  // C128-aligned prefix for the shared-token cursor to be meaningful.
  auto& device_leaves = device->leaf_entries();
  sequence.kv_state().mount_composite_shared(
      BlockType::SWA,
      device_leaves.at(BlockType::SWA).leaf->allocate(kSharedTokens / 128));
  sequence.kv_state().mount_composite_shared(
      BlockType::C4,
      device_leaves.at(BlockType::C4).leaf->allocate(kSharedTokens / 512));
  sequence.kv_state().mount_composite_shared(
      BlockType::C128,
      device_leaves.at(BlockType::C128).leaf->allocate(kSharedTokens / 16384));
  sequence.kv_state().set_kv_cache_tokens_num(kSharedTokens);
  sequence.kv_state().set_prefix_cache_matched();
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), kSharedTokens);
  ASSERT_EQ(sequence.kv_state().shared_tokens_num(), kSharedTokens);

  sequence.host_kv_state().set_prefix_cache_matched();
  EXPECT_FALSE(pool.needs_shared_reprobe(&sequence));
  sequence.host_kv_state().set_prefix_cache_matched(false);
  EXPECT_TRUE(pool.needs_shared_reprobe(&sequence));

  sequence.kv_state().set_kv_cache_tokens_num(kSharedTokens + 1);
  EXPECT_FALSE(pool.needs_shared_reprobe(&sequence));

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, FlatKvRestoreBudgetRemainsBlockLinear) {
  constexpr size_t kPromptTokens = 1025;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  std::vector<int32_t> tokens(kPromptTokens, 23);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 1024u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 8u);

  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &sequence, /*num_tokens=*/kPromptTokens, /*max_copy_units=*/4));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 512u);
  const std::vector<BlockTransferInfo> infos =
      CacheTierTestPeer::pending_load_infos(pool);
  ASSERT_EQ(infos.size(), 4u);
  for (const BlockTransferInfo& info : infos) {
    EXPECT_EQ(info.transfer_type, TransferType::H2D);
    EXPECT_EQ(info.block_type, BlockType::KV);
  }

  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/kPromptTokens));
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, ZeroCopyRestoreTargetDoesNotReprobeHostCache) {
  constexpr size_t kPromptTokens = 1025;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 67);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/0);
  ASSERT_EQ(selected.restore_target_tokens, 0u);
  ASSERT_EQ(selected.copy_units, 0u);

  pool.trim_host_cache(&sequence, selected);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/1));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, FailedHostGrowthStillRestoresExistingPrefix) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.host_num_blocks(3);
  KVCacheManager pool(options,
                      1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  std::vector<int32_t> tokens(257, 23);
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  seed_host_prefix(host_leaf, tokens);
  Sequence sequence = make_test_sequence(0, tokens);

  ASSERT_TRUE(allocate_with_host_cache_budget(&pool, &sequence, 257, 2));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 256u);
  EXPECT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(), 2u);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, EmptyHostConfigurationKeepsDeviceAllocation) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.host_num_blocks(0).host_num_blocks_by_type({});
  KVCacheManager pool(options,
                      1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      nullptr);
  EXPECT_EQ(CacheTierTestPeer::host_block_managers(pool).front(), nullptr);
  Sequence sequence = make_test_sequence(0, std::vector<int32_t>(257, 23));
  ASSERT_TRUE(pool.allocate(&sequence, 257));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, FailedHbmAllocationDoesNotQueueH2d) {
  constexpr size_t kPromptTokens = 1025;
  KVCacheManager::Options options = make_flat_kv_options();
  options.num_blocks(8);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 29);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_TRUE(sequence.host_kv_state().has_any_blocks());
  const std::vector<size_t> used_before = pool.num_used_blocks();

  EXPECT_FALSE(allocate_with_host_cache_budget(
      &pool, &sequence, /*num_tokens=*/kPromptTokens, /*max_copy_units=*/4));
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_EQ(pool.num_used_blocks(), used_before);
}

TEST_F(CacheTierManagerTest, ExistingBlocksSkipHostCacheRematch) {
  constexpr size_t kPromptTokens = 4097;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  std::vector<int32_t> tokens(kPromptTokens, 31);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &sequence, /*num_tokens=*/1024, /*max_copy_units=*/4));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 512u);
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/1024);
  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  pool.publish_prefix(&sequence);

  pool.allocate_shared(&sequence);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/8);
  ASSERT_EQ(selected.restore_target_tokens, 1024u);
  ASSERT_EQ(selected.copy_units, 0u);

  pool.trim_host_cache(&sequence, selected);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/2304));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 1024u);
  EXPECT_GE(sequence.kv_state().current_max_tokens_capacity(), 2304u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, ExistingHostBlocksSkipPrefixRematch) {
  constexpr size_t kPromptTokens = 1025;
  constexpr size_t kInitialCachedTokens = 128;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 43);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf,
                   std::vector<int32_t>(tokens.begin(),
                                        tokens.begin() + kInitialCachedTokens));

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_FALSE(sequence.kv_state().has_any_blocks());
  ASSERT_TRUE(sequence.host_kv_state().has_any_blocks());
  ASSERT_EQ(sequence.kv_cache_tokens_num(), kInitialCachedTokens);

  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), kInitialCachedTokens);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 1u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, ExistingBlocksSkipHbmPrefixRematch) {
  constexpr size_t kPromptTokens = 2305;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 47);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/1024));
  sequence.kv_state().set_kv_cache_tokens_num(/*num=*/768);

  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  seed_host_prefix(device->leaf_entries().at(BlockType::KV).leaf,
                   std::vector<int32_t>(tokens.begin(), tokens.begin() + 1280));

  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 768u);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/1536));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 768u);
  EXPECT_GE(sequence.kv_state().current_max_tokens_capacity(), 1536u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, HbmAllocationFailureDoesNotQueueH2d) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 11);
  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, tokens);

  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  std::vector<Block> exhausted_c128 =
      device->leaf_of(/*type=*/BlockType::C128)->allocate(/*num_blocks=*/31);
  ASSERT_EQ(exhausted_c128.size(), 31u);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  EXPECT_FALSE(allocate_with_host_cache_budget(
      &pool,
      &sequence,
      /*num_tokens=*/kPromptTokens,
      /*max_copy_units=*/std::numeric_limits<size_t>::max()));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  Block::release(std::move(exhausted_c128));
}

TEST_F(CacheTierManagerTest, HostAllocationFailureDoesNotRejectHbmAllocation) {
  KVCacheManager::Options options = make_flat_kv_options();
  // BlockManagerImpl reserves block id 0, leaving only one usable Host block.
  // HBM has enough capacity for both blocks requested below.
  options.host_num_blocks(2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);

  std::vector<int32_t> tokens(257, 71);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));

  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_GE(sequence.kv_state().current_max_tokens_capacity(), 256u);
  EXPECT_FALSE(sequence.host_kv_state().has_any_blocks());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  sequence.kv_state().set_kv_cache_tokens_num(128);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       FlatKvChunkGrowthOffloadsCompletedBlocksIncrementally) {
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(385, 73);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/128));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  sequence.kv_state().set_kv_cache_tokens_num(128);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 1u);
  EXPECT_TRUE(sequence.kv_state().blocks(BlockType::KV)[0].is_valid());
  EXPECT_FALSE(sequence.host_kv_state().blocks(BlockType::KV)[0].is_valid());

  sequence.kv_state().set_kv_cache_tokens_num(256);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/384));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 2u);
  EXPECT_FALSE(sequence.host_kv_state().blocks(BlockType::KV)[1].is_valid());

  pool.deallocate(&sequence);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 2u);
}

TEST_F(CacheTierManagerTest, D2hUsesHbmProgressInsteadOfRestoreTarget) {
  constexpr size_t kBlockSize = 16;
  constexpr size_t kRestoreTokens = 64;
  for (const size_t completed_tokens : {0u, 15u, 16u, 17u, 48u, 63u, 64u}) {
    SCOPED_TRACE(completed_tokens);
    auto options = make_flat_kv_options();
    options.block_size(kBlockSize).num_lookahead_tokens(/*value=*/1);
    KVCacheManager pool(options,
                        1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        nullptr);
    const std::vector<int32_t> tokens(kRestoreTokens + 1, 83);
    auto request = make_test_request(tokens);
    Sequence* sequence = request->sequences().front().get();
    ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
    sequence->kv_state().set_kv_cache_tokens_num(completed_tokens);
    sequence->set_host_cache_match(kRestoreTokens, kRestoreTokens / kBlockSize);
    ASSERT_EQ(sequence->kv_cache_tokens_num(), kRestoreTokens);
    ASSERT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

    pool.deallocate(sequence);

    EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool),
              completed_tokens / kBlockSize);
    EXPECT_FALSE(sequence->has_any_blocks());
  }
}

TEST_F(CacheTierManagerTest, D2hUsesSequenceDpRank) {
  auto options = make_flat_kv_options();
  options.block_size(/*value=*/16).num_lookahead_tokens(/*value=*/1);
  KVCacheManager pool(options,
                      2,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      nullptr);
  const std::vector<int32_t> tokens(49, 89);
  auto request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(sequence, 32));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  sequence->kv_state().set_kv_cache_tokens_num(17);
  ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool, 0), 0u);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool, 1), 1u);
  EXPECT_FALSE(sequence->host_kv_state().blocks(BlockType::KV)[0].is_valid());
  EXPECT_TRUE(sequence->host_kv_state().blocks(BlockType::KV)[1].is_valid());
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());

  sequence->kv_state().set_kv_cache_tokens_num(32);
  pool.deallocate(sequence);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool, 0), 0u);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool, 1), 2u);
  EXPECT_FALSE(sequence->has_any_blocks());
}

TEST_F(CacheTierManagerTest, Dsv4ChunkGrowthOffloadsAllCompletedCacheGroups) {
  constexpr size_t kFirstChunkTokens = 16384;
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 79);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  ASSERT_TRUE(pool.allocate(&sequence, kFirstChunkTokens));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  sequence.kv_state().set_kv_cache_tokens_num(kFirstChunkTokens);
  ASSERT_TRUE(pool.allocate(&sequence, kPromptTokens));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 34u);

  const size_t swa_checkpoint = kFirstChunkTokens / 128 - 1;
  EXPECT_FALSE(sequence.host_kv_state()
                   .blocks(BlockType::SWA)[swa_checkpoint]
                   .is_valid());
  EXPECT_FALSE(sequence.host_kv_state().blocks(BlockType::C4)[31].is_valid());
  EXPECT_TRUE(sequence.host_kv_state().blocks(BlockType::C4)[32].is_valid());
  EXPECT_FALSE(sequence.host_kv_state().blocks(BlockType::C128)[0].is_valid());
  EXPECT_TRUE(sequence.host_kv_state().blocks(BlockType::C128)[1].is_valid());
}

TEST_F(CacheTierManagerTest,
       Dsv4OneMillionTokensReuseHostBlocksWithSmallChunks) {
  constexpr size_t kChunkTokens = 4096;
  constexpr size_t kUnitTokens = 16384;
  constexpr size_t kContextTokens = 1024 * 1024;
  constexpr size_t kFinalTokens = kContextTokens + kChunkTokens;

  KVCacheManager::Options options = make_typed_cache_options();
  options.num_blocks(16384)
      .swa_num_blocks(36)
      .max_tokens_per_batch(kChunkTokens)
      .max_seqs_per_batch(1)
      .host_num_blocks_by_type(
          {{BlockType::SWA, 144}, {BlockType::C4, 64}, {BlockType::C128, 4}});
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kFinalTokens + 1, 83);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  size_t offloaded_units = 0;

  for (size_t target_tokens = kChunkTokens; target_tokens <= kFinalTokens;
       target_tokens += kChunkTokens) {
    ASSERT_TRUE(pool.allocate(&sequence, target_tokens)) << target_tokens;
    const size_t completed_tokens = sequence.kv_state().kv_cache_tokens_num();
    if (completed_tokens > 0 && completed_tokens % kUnitTokens == 0) {
      EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 34u);
      CacheTierTestPeer::release_pending_offload_pairs(pool);
      ++offloaded_units;
    } else {
      EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
    }
    sequence.kv_state().set_kv_cache_tokens_num(target_tokens);
  }

  EXPECT_EQ(count_valid_blocks(sequence.host_kv_state().blocks(BlockType::SWA)),
            kChunkTokens / 128);
  EXPECT_EQ(count_valid_blocks(sequence.host_kv_state().blocks(BlockType::C4)),
            kChunkTokens / 512);
  EXPECT_EQ(
      count_valid_blocks(sequence.host_kv_state().blocks(BlockType::C128)), 1u);
  EXPECT_EQ(offloaded_units, kContextTokens / kUnitTokens);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, H2dRestoreIsPublishedOnlyAfterCopyCompletion) {
  constexpr size_t kPromptTokens = 20001;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  std::vector<int32_t> tokens(kPromptTokens, 13);
  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, tokens);

  Sequence restored = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool,
      &restored,
      /*num_tokens=*/kPromptTokens,
      /*max_copy_units=*/std::numeric_limits<size_t>::max()));
  ASSERT_FALSE(CacheTierTestPeer::pending_load_infos(pool).empty());
  CacheTierTestPeer::dispatch_pending_h2d(pool, restored);

  Sequence replay = make_test_sequence(/*index=*/1, tokens);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool,
      &replay,
      /*num_tokens=*/kPromptTokens,
      /*max_copy_units=*/std::numeric_limits<size_t>::max()));
  EXPECT_EQ(replay.kv_state().kv_cache_tokens_num(), 16384u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest,
       Dsv4HostRestoreAllocatesOnlySwaTailWindowAndCurrentChunk) {
  constexpr size_t kRestoreTokens = 65536;
  constexpr size_t kChunkTokens = 16384;
  constexpr size_t kTargetTokens = kRestoreTokens + kChunkTokens;
  constexpr size_t kPromptTokens = kTargetTokens + 1;
  constexpr size_t kSwaPhysicalBlocks = 132;

  KVCacheManager::Options options = make_typed_cache_options();
  options.swa_num_blocks(kSwaPhysicalBlocks)
      .max_tokens_per_batch(kChunkTokens)
      .max_seqs_per_batch(1)
      .host_num_blocks_by_type({{BlockType::SWA, 1024},
                                {BlockType::C4, 256},
                                {BlockType::C128, 16}});
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 47);
  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/4);
  ASSERT_EQ(selected.restore_target_tokens, kRestoreTokens);
  pool.trim_host_cache(&sequence, selected);

  ASSERT_TRUE(pool.allocate(&sequence, kTargetTokens));

  const auto* device = CacheTierTestPeer::device_composite(pool);
  const BlockManager* swa_leaf = device->leaf_entries().at(BlockType::SWA).leaf;
  const size_t blocks_per_window = swa_leaf->options().swa_blocks_per_seq();
  const size_t chunk_blocks = kChunkTokens / swa_leaf->block_size();
  EXPECT_EQ(count_valid_blocks(sequence.kv_state().blocks(BlockType::SWA)),
            blocks_per_window + chunk_blocks);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::SWA),
            kTargetTokens / swa_leaf->block_size());
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C4), 160u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::C128), 5u);
  EXPECT_GE(sequence.kv_state().current_max_tokens_capacity(), kTargetTokens);

  size_t swa_h2d_blocks = 0;
  size_t c4_h2d_blocks = 0;
  size_t c128_h2d_blocks = 0;
  for (const BlockTransferInfo& info :
       CacheTierTestPeer::pending_load_infos(pool)) {
    switch (info.block_type) {
      case BlockType::SWA:
        ++swa_h2d_blocks;
        break;
      case BlockType::C4:
        ++c4_h2d_blocks;
        break;
      case BlockType::C128:
        ++c128_h2d_blocks;
        break;
      default:
        break;
    }
  }
  EXPECT_EQ(swa_h2d_blocks, blocks_per_window);
  EXPECT_EQ(c4_h2d_blocks, 128u);
  EXPECT_EQ(c128_h2d_blocks, 4u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       H2dRestoreDescriptionsRemainOwnedByPoolUntilDispatch) {
  constexpr size_t kPromptTokens = 1025;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      std::make_shared<RecordingHostRestoreCoordinator>());
  std::vector<int32_t> tokens(kPromptTokens, 37);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &sequence, /*num_tokens=*/kPromptTokens, /*max_copy_units=*/4));
  ASSERT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(), 4u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);

  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 4u);
}

TEST_F(CacheTierManagerTest, H2dPreservesPublishedPrefixUntilCopyCompletion) {
  constexpr size_t kBlockSize = 16;
  constexpr size_t kHostCachedTokens = 48;
  constexpr size_t kPromptTokens = 65;
  for (size_t initial_hbm_tokens : {0u, 16u, 17u, 32u, 48u, 64u}) {
    SCOPED_TRACE(initial_hbm_tokens);
    auto options = make_flat_kv_options();
    options.block_size(kBlockSize).num_lookahead_tokens(/*value=*/1);
    KVCacheManager pool(options,
                        1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        std::make_shared<RecordingHostRestoreCoordinator>());
    const std::vector<int32_t> tokens(kPromptTokens, 41);
    const auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
    seed_host_prefix(
        host_leaves.at(BlockType::KV).leaf,
        std::vector<int32_t>(tokens.begin(),
                             tokens.begin() + kHostCachedTokens + 1));

    auto request = make_test_request(tokens);
    Sequence* sequence = request->sequences().front().get();
    sequence->set_dp_rank(0);
    CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
    ASSERT_TRUE(device->allocate_sequence(sequence, initial_hbm_tokens));
    KVCacheState& hbm_state = sequence->kv_state();
    hbm_state.set_kv_cache_tokens_num(initial_hbm_tokens);
    hbm_state.set_prefix_cache_matched();
    device->publish_prefix(sequence);

    KVCacheState& host_state = sequence->host_kv_state();
    CompositeBlockManager* host_manager =
        CacheTierTestPeer::host_block_managers(pool).front().get();
    host_manager->allocate_shared_for_sequence(sequence);
    ASSERT_EQ(host_state.kv_cache_tokens_num(), kHostCachedTokens);
    ASSERT_TRUE(pool.allocate(sequence, kPromptTokens));

    const size_t host_blocks = kHostCachedTokens / kBlockSize;
    const size_t begin_block =
        std::min(initial_hbm_tokens / kBlockSize, host_blocks);
    const auto transfers = CacheTierTestPeer::pending_load_infos(pool);
    ASSERT_EQ(transfers.size(), host_blocks - begin_block);
    for (size_t block_index = begin_block; block_index < host_blocks;
         ++block_index) {
      const BlockTransferInfo& transfer = transfers[block_index - begin_block];
      EXPECT_EQ(transfer.transfer_type, TransferType::H2D);
      EXPECT_EQ(transfer.block_type, BlockType::KV);
      EXPECT_EQ(transfer.src_block_id,
                host_state.blocks(BlockType::KV)[block_index].id());
      EXPECT_EQ(transfer.dst_block_id,
                hbm_state.blocks(BlockType::KV)[block_index].id());
    }
    const size_t restore_tokens =
        std::max(initial_hbm_tokens, kHostCachedTokens);
    EXPECT_EQ(hbm_state.kv_cache_tokens_num(), restore_tokens);
    EXPECT_EQ(host_state.num_blocks(BlockType::KV),
              (kPromptTokens + kBlockSize - 1) / kBlockSize);
    EXPECT_EQ(host_state.kv_cache_tokens_num(), kHostCachedTokens);
    ASSERT_TRUE(pool.allocate(sequence, kPromptTokens));
    EXPECT_EQ(CacheTierTestPeer::pending_load_infos(pool).size(),
              transfers.size());
    if (!transfers.empty()) {
      CacheTierTestPeer::dispatch_pending_h2d(pool, *sequence);
    }
    EXPECT_EQ(hbm_state.num_cached_blocks(BlockType::KV),
              restore_tokens / kBlockSize);
    pool.deallocate(sequence);
  }
}

TEST_F(CacheTierManagerTest, H2dUsesSequenceDpRank) {
  constexpr size_t kPromptTokens = 65;
  constexpr size_t kPrefixBlocks = 4;
  auto options = make_flat_kv_options();
  options.block_size(/*value=*/16).num_lookahead_tokens(/*value=*/1);
  KVCacheManager pool(options,
                      2,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      nullptr);
  const std::vector<int32_t> tokens(kPromptTokens, 43);
  const auto& host_leaves = CacheTierTestPeer::host_leaves(pool, 1);
  seed_host_prefix(host_leaves.at(BlockType::KV).leaf, tokens);

  auto request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(sequence, kPromptTokens));
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool, 0).empty());
  const auto& transfers = CacheTierTestPeer::pending_load_infos(pool, 1);
  ASSERT_EQ(transfers.size(), kPrefixBlocks);
  for (size_t block_index = 0; block_index < kPrefixBlocks; ++block_index) {
    const BlockTransferInfo& transfer = transfers[block_index];
    EXPECT_EQ(transfer.transfer_type, TransferType::H2D);
    EXPECT_EQ(transfer.block_type, BlockType::KV);
    EXPECT_EQ(
        transfer.src_block_id,
        sequence->host_kv_state().blocks(BlockType::KV)[block_index].id());
    EXPECT_EQ(transfer.dst_block_id,
              sequence->kv_state().blocks(BlockType::KV)[block_index].id());
  }
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest,
       SharedHostPrefixRestoresAndGrowsEveryInBatchSequence) {
  constexpr size_t kPromptTokens = 20017;
  constexpr size_t kStepTargetTokens = 17447;
  constexpr size_t kCopyUnits = 257;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);

  std::vector<int32_t> first_tokens(kPromptTokens, 41);
  std::vector<int32_t> second_tokens = first_tokens;
  second_tokens.back() = 43;
  auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host_leaves.at(BlockType::SWA).leaf, first_tokens);
  seed_host_prefix(host_leaves.at(BlockType::C4).leaf, first_tokens);
  seed_host_prefix(host_leaves.at(BlockType::C128).leaf, first_tokens);

  Sequence first = make_test_sequence(/*index=*/0, first_tokens);
  Sequence second = make_test_sequence(/*index=*/1, second_tokens);
  pool.allocate_shared(&first);
  pool.allocate_shared(&second);

  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &first, kStepTargetTokens, /*max_copy_units=*/kCopyUnits));
  pool.publish_prefix(&first, kStepTargetTokens);
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &second, kStepTargetTokens, /*max_copy_units=*/kCopyUnits));

  EXPECT_GE(first.kv_state().current_max_tokens_capacity(), kStepTargetTokens);
  EXPECT_GE(second.kv_state().current_max_tokens_capacity(), kStepTargetTokens);

  pool.deallocate(&first);
  pool.deallocate(&second);
}

TEST_F(CacheTierManagerTest, IncompleteDevicePrefixRequiresFullHostCopyUnit) {
  constexpr size_t kPromptTokens = 32769;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 53);
  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  auto& host = CacheTierTestPeer::host_leaves(pool);

  seed_host_prefix(
      device->leaf_entries().at(BlockType::SWA).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 16384));
  seed_host_prefix(
      device->leaf_entries().at(BlockType::C4).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 31 * 512));
  seed_host_prefix(
      device->leaf_entries().at(BlockType::C128).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 16384));
  seed_host_prefix(
      host.at(BlockType::SWA).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 16384));
  seed_host_prefix(
      host.at(BlockType::C4).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 33 * 512));
  seed_host_prefix(
      host.at(BlockType::C128).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 32768));

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);

  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C4), 0u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C128), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C4), 32u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C128), 1u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 16384u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 1u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest,
       CompleteHostPrefixDoesNotDiscountIncompleteDeviceUnits) {
  constexpr size_t kPromptTokens = 33793;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kPromptTokens, 59);
  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  auto& host = CacheTierTestPeer::host_leaves(pool);

  seed_host_prefix(
      device->leaf_entries().at(BlockType::SWA).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 16384));
  seed_host_prefix(
      device->leaf_entries().at(BlockType::C4).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 31 * 512));
  seed_host_prefix(
      device->leaf_entries().at(BlockType::C128).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 16384));
  seed_host_prefix(
      host.at(BlockType::SWA).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 32768));
  seed_host_prefix(
      host.at(BlockType::C4).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 65 * 512));
  seed_host_prefix(
      host.at(BlockType::C128).leaf,
      std::vector<int32_t>(tokens.begin(), tokens.begin() + 32768));

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);

  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 32768u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::SWA), 0u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C4), 0u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::C128), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::SWA), 256u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::C4), 64u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::C128), 2u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C4), 64u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::C128), 2u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 32768u);
  EXPECT_EQ(sequence.host_cache_copy_units(), 2u);
  const HostCacheRestorePoint zero_budget =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/0);
  EXPECT_EQ(zero_budget.restore_target_tokens, 0u);
  EXPECT_EQ(zero_budget.copy_units, 0u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
}

TEST_F(CacheTierManagerTest,
       CopyBudgetDoesNotUseDeviceToFillMissingHostWindow) {
  constexpr size_t kRestoreTokens = 65536;
  constexpr size_t kInitialBudgetBoundary = 49152;
  constexpr size_t kExpectedBoundary = 32768;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kRestoreTokens + 1, 61);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);

  auto& host = CacheTierTestPeer::host_leaves(pool);
  BlockManager* swa_leaf = host.at(BlockType::SWA).leaf;
  const size_t block_size = swa_leaf->block_size();
  const size_t tail_blocks = swa_leaf->options().swa_blocks_per_seq();
  ASSERT_GT(tail_blocks, 0u);
  ASSERT_EQ(kRestoreTokens % block_size, 0u);
  ASSERT_EQ(kInitialBudgetBoundary % block_size, 0u);
  ASSERT_EQ(kExpectedBoundary % block_size, 0u);

  std::vector<Block> allocated = swa_leaf->allocate(tail_blocks * 2);
  ASSERT_EQ(allocated.size(), tail_blocks * 2);
  std::vector<Block> sparse_swa(kRestoreTokens / block_size);
  const size_t expected_end = kExpectedBoundary / block_size;
  const size_t restore_end = kRestoreTokens / block_size;
  for (size_t i = 0; i < tail_blocks; ++i) {
    sparse_swa[expected_end - tail_blocks + i] = std::move(allocated[i]);
    sparse_swa[restore_end - tail_blocks + i] =
        std::move(allocated[tail_blocks + i]);
  }
  sequence.host_kv_state().replace_composite_blocks(
      BlockType::SWA,
      std::move(sparse_swa),
      /*num_shared_blocks=*/restore_end,
      /*num_cached_blocks=*/restore_end);
  sequence.set_host_cache_match(kRestoreTokens, /*copy_units=*/4);

  BlockManager* device_swa = CacheTierTestPeer::device_composite(pool)
                                 ->leaf_entries()
                                 .at(BlockType::SWA)
                                 .leaf;
  std::vector<Block> device_window = device_swa->allocate(tail_blocks);
  ASSERT_EQ(device_window.size(), tail_blocks);
  const size_t incomplete_boundary = kInitialBudgetBoundary / block_size;
  std::vector<Block> device_blocks(incomplete_boundary);
  for (size_t index = 0; index < tail_blocks; ++index) {
    device_blocks[incomplete_boundary - tail_blocks + index] =
        std::move(device_window[index]);
  }
  sequence.kv_state().replace_composite_blocks(
      BlockType::SWA, std::move(device_blocks), 0, 0);

  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/3);
  EXPECT_EQ(selected.restore_target_tokens, kExpectedBoundary);
  EXPECT_EQ(selected.copy_units, 2u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       GroupedCopyBudgetRetainsDevicePrefixWithoutItsHostWindow) {
  constexpr size_t kResidentTokens = 16384;
  constexpr size_t kHostTokens = 3 * kResidentTokens;
  KVCacheManager pool(make_typed_cache_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  const std::vector<int32_t> tokens(kHostTokens + 1, 67);
  auto* device = CacheTierTestPeer::device_composite(pool);
  const std::vector<int32_t> resident(tokens.begin(),
                                      tokens.begin() + kResidentTokens + 1);
  for (const BlockType type :
       {BlockType::SWA, BlockType::C4, BlockType::C128}) {
    seed_host_prefix(device->leaf_of(type), resident);
  }
  auto& host = CacheTierTestPeer::host_leaves(pool);
  for (const BlockType type : {BlockType::C4, BlockType::C128}) {
    seed_host_prefix(host.at(type).leaf, tokens);
  }
  BlockManager* swa = host.at(BlockType::SWA).leaf;
  std::vector<Block> sparse(kHostTokens / swa->block_size());
  std::vector<Block> checkpoint = swa->allocate(/*num_blocks=*/1);
  ASSERT_EQ(checkpoint.size(), 1u);
  sparse.back() = std::move(checkpoint.front());
  swa->cache(tokens, sparse);
  swa->deallocate(sparse);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), kResidentTokens);
  ASSERT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kHostTokens);
  const int32_t resident_id =
      sequence.kv_state().blocks(BlockType::C128)[0].id();
  for (const size_t budget : {0u, 1u}) {
    const HostCacheRestorePoint selected =
        pool.select_host_cache_restore(&sequence, budget);
    EXPECT_EQ(selected.restore_target_tokens, kResidentTokens);
    EXPECT_EQ(selected.copy_units, 0u);
    EXPECT_EQ(sequence.kv_state().blocks(BlockType::C128)[0].id(), resident_id);
  }
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/2);
  EXPECT_EQ(selected.restore_target_tokens, kHostTokens);
  EXPECT_EQ(selected.copy_units, 2u);
  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, ExistingHostPrefixSkipsDuplicateD2h) {
  constexpr size_t kCachedTokens = 1024;
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(kCachedTokens + 1, 19);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  sequence.set_dp_rank(0);
  CompositeBlockManager* device = CacheTierTestPeer::device_composite(pool);
  ASSERT_TRUE(device->allocate_sequence(&sequence, kCachedTokens));
  sequence.kv_state().set_kv_cache_tokens_num(kCachedTokens);
  device->publish_prefix(&sequence);

  CacheTierTestPeer::collect_offload_pairs(pool, &sequence);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);

  device->deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST_F(CacheTierManagerTest,
       OffloadCompletionOwnsBlocksAndPublishesOnlyAfterAllWorkersSucceed) {
  for (const bool typed : {false, true}) {
    for (const bool copy_ok : {false, true}) {
      SCOPED_TRACE(typed);
      SCOPED_TRACE(copy_ok);
      auto coordinator = std::make_shared<DeferredOffloadCoordinator>(
          /*worker_count=*/2);
      const auto options =
          typed ? make_typed_cache_options() : make_flat_kv_options();
      KVCacheManager pool(options,
                          /*dp_size=*/1,
                          /*page_allocator=*/nullptr,
                          std::nullopt,
                          std::nullopt,
                          coordinator);
      const size_t completed_tokens = typed ? 16384 : 256;
      const std::vector<int32_t> tokens(completed_tokens + 1, 19);
      const auto& host_leaves = CacheTierTestPeer::host_leaves(pool);
      const auto& device_leaves =
          CacheTierTestPeer::device_composite(pool)->leaf_entries();
      {
        Sequence sequence = make_test_sequence(0, tokens);
        ASSERT_TRUE(pool.allocate(&sequence, completed_tokens));
        sequence.kv_state().set_kv_cache_tokens_num(completed_tokens);
        pool.deallocate(&sequence);
        EXPECT_FALSE(sequence.has_any_blocks());
      }
      const size_t transfer_count =
          CacheTierTestPeer::pending_offload_pair_count(pool);
      EXPECT_EQ(transfer_count, typed ? 34u : 2u);
      for (const auto& [type, entry] : host_leaves) {
        EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
        EXPECT_GT(entry.leaf->num_used_blocks(), 0u);
      }

      pool.transfer_blocks();
      EXPECT_TRUE(pool.has_pending_async_block_release());
      coordinator->finish_worker(/*index=*/0, /*success=*/copy_ok);
      EXPECT_TRUE(pool.has_pending_async_block_release());
      for (const auto& [type, entry] : host_leaves) {
        EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
      }
      coordinator->finish_worker(/*index=*/1, /*success=*/true);
      EXPECT_TRUE(pool.has_pending_async_block_release());
      for (const auto& [type, entry] : host_leaves) {
        EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
      }
      const auto commit_start = std::chrono::steady_clock::now();
      pool.scheduler_tasks()->run_ready();
      const int64_t commit_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - commit_start)
              .count();
      // Record scheduler-thread publication cost separately from physical DMA.
      RecordProperty(
          typed ? "grouped_offload_commit_us" : "dense_offload_commit_us",
          std::to_string(commit_us));
      EXPECT_FALSE(pool.has_pending_async_block_release());
      for (const auto& [type, entry] : host_leaves) {
        EXPECT_EQ(entry.leaf->num_used_blocks(), 0u);
        EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache() > 0, copy_ok);
      }
      for (const auto& [type, entry] : device_leaves) {
        EXPECT_EQ(entry.leaf->num_used_blocks(), 0u);
      }

      Sequence hit = make_test_sequence(1, tokens);
      pool.allocate_shared(&hit);
      EXPECT_EQ(hit.host_kv_state().kv_cache_tokens_num(),
                copy_ok ? completed_tokens : 0u);
      pool.deallocate(&hit);
    }
  }
}

TEST_F(CacheTierManagerTest,
       OffloadWorkerCompletionWaitsForSchedulerPublication) {
  auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(257, 79);
  {
    Sequence sequence = make_test_sequence(/*index=*/0, tokens);
    ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
    sequence.kv_state().set_kv_cache_tokens_num(256);
    pool.deallocate(&sequence);
  }
  pool.transfer_blocks();
  std::thread worker([&] { coordinator->finish_worker(0, true); });
  worker.join();
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(host->num_used_blocks(), 2u);
  EXPECT_TRUE(pool.has_pending_async_block_release());
  size_t notifications = 0;
  pool.scheduler_tasks()->set_wakeup([&] { ++notifications; });
  EXPECT_EQ(notifications, 1u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(host->num_used_blocks(), 0u);
  EXPECT_FALSE(pool.has_pending_async_block_release());
}

TEST_F(CacheTierManagerTest,
       OffloadLeaseRetiresBeforeTheFinalIndependentAlias) {
  auto coordinator = std::make_shared<DeferredOffloadCoordinator>();
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  Sequence sequence = make_test_sequence(0, std::vector<int32_t>(257, 83));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/128));
  sequence.kv_state().set_kv_cache_tokens_num(128);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
  std::vector<Block> alias{sequence.kv_state().blocks(BlockType::KV).front()};
  BlockManager* device =
      CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
  pool.deallocate_without_cache(&sequence);
  pool.transfer_blocks();
  coordinator->finish_worker(0, true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_FALSE(pool.has_pending_async_block_release());
  EXPECT_EQ(device->num_used_blocks(), 1u);
  Block::release(std::move(alias));
  EXPECT_EQ(device->num_used_blocks(), 0u);
}

TEST_F(CacheTierManagerTest, HostKVConnectorSavesAndLoadsAcrossDeviceReuse) {
  auto transfer = std::make_shared<test::PrefixCopyRecorder>();
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      transfer);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  BlockManager* device =
      CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
  const std::vector<int32_t> tokens(257, 89);
  Sequence source = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&source, /*num_tokens=*/256));
  EXPECT_EQ(source.kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_EQ(source.host_kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  EXPECT_TRUE(transfer->loads().empty());
  source.kv_state().set_kv_cache_tokens_num(256);
  pool.deallocate(&source);
  pool.transfer_blocks();
  ASSERT_EQ(transfer->writes().size(), 2u);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 2u);

  evict_device_prefix_cache(pool);
  ASSERT_EQ(device->num_blocks_in_prefix_cache(), 0u);
  Sequence consumer = make_test_sequence(/*index=*/1, tokens);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(consumer.host_kv_state().kv_cache_tokens_num(), 256u);
  ASSERT_TRUE(pool.allocate(&consumer, tokens.size()));
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
  {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(&consumer, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
  }
  ASSERT_EQ(transfer->loads().size(), 2u);
  for (size_t index = 0; index < transfer->loads().size(); ++index) {
    EXPECT_EQ(transfer->loads()[index].src_block_id,
              transfer->writes()[index].dst_block_id);
  }
  EXPECT_EQ(device->num_blocks_in_prefix_cache(), 0u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(device->num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 2u);
  pool.deallocate(&consumer);
  EXPECT_EQ(CacheTierTestPeer::pending_offload_pair_count(pool), 0u);
}

TEST_F(CacheTierManagerTest,
       SharedHostSlotSurvivesCrossDpRestoreUntilLastReader) {
  auto transfer =
      std::make_shared<test::PrefixCopyRecorder>(/*delay_load=*/true);
  auto options = make_flat_kv_options();
  auto journal = std::make_shared<KVCacheEventJournal>();
  // Slot zero is reserved, so the shared Host pool has one usable slot.
  options.share_fabric_host_storage(true).host_num_blocks(2).event_journal(
      journal);
  KVCacheManager pool(
      options, 2, nullptr, std::nullopt, std::nullopt, transfer);
  ASSERT_EQ(CacheTierTestPeer::host_block_managers(pool).size(), 1u);
  auto* host = CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  ASSERT_EQ(host->num_total_blocks(), 1u);
  const std::vector<int32_t> tokens(129, 71);
  Sequence source = make_test_sequence(0, tokens);
  source.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&source, 128));
  source.kv_state().set_kv_cache_tokens_num(128);
  pool.deallocate(&source);
  pool.transfer_blocks();
  ASSERT_EQ(transfer->writes().size(), 1u);
  EXPECT_EQ(transfer->write_dp, 1);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
  pool.scheduler_tasks()->run_ready();

  std::vector<int32_t> advertised;
  const auto snapshot = journal->read("", 0, 8, "cpu");
  for (const auto& event : snapshot.at("events")) {
    advertised.push_back(event.at("dp_rank").get<int32_t>());
  }
  std::sort(advertised.begin(), advertised.end());
  EXPECT_EQ(advertised, (std::vector<int32_t>{0, 1}));
  Sequence consumer = make_test_sequence(1, tokens);
  consumer.set_dp_rank(0);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(consumer.host_kv_state().kv_cache_tokens_num(), 128u);
  ASSERT_TRUE(pool.allocate(&consumer, 128));
  {
    BatchGroup batches(2);
    batches[0].add(&consumer, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
  }
  pool.deallocate_without_cache(&consumer);
  EXPECT_EQ(transfer->load_dp, 0);
  EXPECT_EQ(host->evict_prefix_cache(1), 0u);
  EXPECT_TRUE(host->allocate(1).empty());
  transfer->finish_load();
  pool.scheduler_tasks()->run_ready();
  ASSERT_EQ(transfer->loads().size(), 1u);
  EXPECT_EQ(transfer->loads()[0].src_block_id,
            transfer->writes()[0].dst_block_id);
  EXPECT_EQ(host->evict_prefix_cache(1), 1u);
  EXPECT_TRUE(journal->read("", 0, 8, "cpu").at("events").empty());
  auto next = host->allocate(1);
  ASSERT_EQ(next.size(), 1u);
  EXPECT_EQ(next[0].id(), transfer->loads()[0].src_block_id);
  Block::release(std::move(next));
}

TEST_F(CacheTierManagerTest,
       HostKVConnectorShutdownDiscardsLateLoadsForRetiredSequences) {
  auto transfer = std::make_shared<RecordingHostRestoreCoordinator>(
      /*deferred=*/true);
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      transfer);
  BlockManager* device =
      CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(257, 103);
  seed_host_prefix(host, std::vector<int32_t>(256, 103));

  alignas(Sequence) std::byte storage[sizeof(Sequence)];
  Sequence* sequence = new (storage) Sequence(make_test_sequence(0, tokens));
  SCOPE_GUARD([&] { std::destroy_at(sequence); });
  ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
  {
    BatchGroup batches(/*dp_size=*/1);
    batches[0].add(sequence, /*allowed_max_token=*/1);
    pool.transfer_blocks(batches);
  }
  EXPECT_EQ(transfer->dispatched_infos().size(), 2u);
  auto owner = CacheTierTestPeer::take_host_connector(pool);
  std::destroy_at(sequence);

  // Reusing the retired request's address makes stale publication observable
  // without depending on an allocator or sanitizer catching a dangling read.
  sequence = new (storage)
      Sequence(make_test_sequence(1, std::vector<int32_t>(257, 107)));
  EXPECT_TRUE(pool.allocate(sequence, /*num_tokens=*/256));
  sequence->kv_state().set_kv_cache_tokens_num(256);
  EXPECT_EQ(device->num_blocks_in_prefix_cache(), 0u);

  std::promise<void> started;
  auto ready = started.get_future();
  auto shutdown = std::async(std::launch::async,
                             [cache = std::move(owner), &started]() mutable {
                               started.set_value();
                               cache.reset();
                             });
  ready.wait();
  EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(20)),
            std::future_status::timeout);
  transfer->complete(/*success=*/true);
  shutdown.get();

  EXPECT_EQ(device->num_blocks_in_prefix_cache(), 0u);
  pool.deallocate_without_cache(sequence);
  EXPECT_EQ(device->num_used_blocks(), 0u);
}

TEST_F(CacheTierManagerTest, HostKVConnectorShutdownWaitsForSubmittedWrites) {
  for (const bool success : {false, true}) {
    SCOPED_TRACE(success);
    auto transfer = std::make_shared<DeferredOffloadCoordinator>();
    KVCacheManager pool(make_flat_kv_options(),
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        transfer);
    Sequence sequence = make_test_sequence(0, std::vector<int32_t>(257, 89));
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
    sequence.kv_state().set_kv_cache_tokens_num(256);
    pool.deallocate(&sequence);
    pool.transfer_blocks();
    BlockManager* host =
        CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
    BlockManager* device =
        CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
    auto owner = CacheTierTestPeer::take_host_connector(pool);
    std::promise<void> started;
    auto ready = started.get_future();
    auto shutdown =
        std::async(std::launch::async,
                   [coordinator = std::move(owner), &started]() mutable {
                     started.set_value();
                     coordinator.reset();
                   });
    ready.wait();
    EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(20)),
              std::future_status::timeout);
    EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
    EXPECT_GT(host->num_used_blocks(), 0u);
    EXPECT_GT(device->num_used_blocks(), 0u);
    transfer->finish_worker(0, success);
    shutdown.get();
    EXPECT_EQ(device->num_used_blocks(), 0u);
  }
}

TEST_F(CacheTierManagerTest, OffloadLostReceiptCannotReleasePagesStillInUse) {
  EXPECT_DEATH(
      {
        auto transfer = std::make_shared<DeferredOffloadCoordinator>(
            /*worker_count=*/2);
        KVCacheManager pool(make_flat_kv_options(),
                            /*dp_size=*/1,
                            /*page_allocator=*/nullptr,
                            std::nullopt,
                            std::nullopt,
                            transfer);
        Sequence sequence =
            make_test_sequence(0, std::vector<int32_t>(257, 101));
        ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
        sequence.kv_state().set_kv_cache_tokens_num(256);
        pool.deallocate(&sequence);
        pool.transfer_blocks();
        transfer->fail_worker(/*index=*/0);
        EXPECT_TRUE(pool.has_pending_async_block_release());
        transfer->finish_worker(/*index=*/1, /*success=*/true);
      },
      "Unconfirmed Host KV worker completion");
}

TEST_F(CacheTierManagerTest, HostKVConnectorShutdownDiscardsUnsubmittedWrites) {
  KVCacheManager pool(make_flat_kv_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      nullptr);
  Sequence sequence = make_test_sequence(0, std::vector<int32_t>(257, 97));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
  sequence.kv_state().set_kv_cache_tokens_num(256);
  pool.deallocate(&sequence);
  BlockManager* device =
      CacheTierTestPeer::device_composite(pool)->leaf_of(BlockType::KV);
  auto owner = CacheTierTestPeer::take_host_connector(pool);
  ASSERT_TRUE(owner->has_pending_hbm_release());
  owner.reset();
  EXPECT_EQ(device->num_used_blocks(), 0u);
}

namespace {

StoragePrefetchRequest make_gated_prefetch_request(
    size_t unit_count,
    bool include_linear = false) {
  StoragePrefetchRequest request;
  request.units.reserve(unit_count);
  request.transfer_infos.reserve(unit_count * (include_linear ? 2 : 1));
  for (size_t unit_index = 0; unit_index < unit_count; ++unit_index) {
    BlockTransferInfo gated(/*src_block_id=*/-1,
                            /*dst_block_id=*/static_cast<int32_t>(unit_index));
    gated.transfer_type = TransferType::G2H;
    gated.block_type = BlockType::KV;
    request.transfer_infos.emplace_back(gated);
    PrefetchUnit unit;
    unit.gated_end = static_cast<uint32_t>(request.transfer_infos.size());
    if (include_linear) {
      BlockTransferInfo non_gated(
          /*src_block_id=*/-1,
          /*dst_block_id=*/static_cast<int32_t>(unit_index + unit_count));
      non_gated.transfer_type = TransferType::G2H;
      non_gated.block_type = BlockType::LINEAR;
      request.transfer_infos.emplace_back(non_gated);
      unit.has_non_gated = true;
      unit.end = unit.gated_end + 1;
    } else {
      unit.end = unit.gated_end;
    }
    request.units.emplace_back(unit);
  }
  return request;
}

size_t contiguous_gated_prefix(const PrefetchSummary& summary) {
  size_t prefix = 0;
  while (prefix < summary.gated_hits.size() && summary.gated_hits[prefix]) {
    ++prefix;
  }
  return prefix;
}

}  // namespace

TEST(PrefetchResultTest, UsesMinimumContiguousUnitPrefixAcrossWorkers) {
  size_t common_hit_units = std::numeric_limits<size_t>::max();
  StoragePrefetchRequest request =
      make_gated_prefetch_request(/*unit_count=*/5);
  PrefetchResult result(
      /*worker_count=*/2,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&common_hit_units](PrefetchSummary summary, bool workers_quiescent) {
        EXPECT_TRUE(workers_quiescent);
        common_hit_units = contiguous_gated_prefix(summary);
      });

  std::optional<PrefetchControl> control = result.record_batch_result(
      /*worker_index=*/0,
      /*gated_hits=*/{1, 1},
      /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control = result.record_batch_result(/*worker_index=*/1,
                                       /*gated_hits=*/{1, 1},
                                       /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);

  control = result.record_batch_result(/*worker_index=*/0,
                                       /*gated_hits=*/{1, 0},
                                       /*non_gated_hits=*/{1, 0});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  EXPECT_EQ(common_hit_units, std::numeric_limits<size_t>::max());

  control = result.record_batch_result(/*worker_index=*/1,
                                       /*gated_hits=*/{1, 1},
                                       /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  // Worker 0 has already observed the shared gate miss, so worker 1 closes
  // after its current batch even though that batch itself is a hit.
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);

  EXPECT_EQ(common_hit_units, 3u);

  size_t failed_hit_units = std::numeric_limits<size_t>::max();
  PrefetchResult failed_result(
      /*worker_count=*/2,
      make_gated_prefetch_request(/*unit_count=*/2),
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&failed_hit_units](PrefetchSummary summary, bool workers_quiescent) {
        EXPECT_FALSE(workers_quiescent);
        failed_hit_units = contiguous_gated_prefix(summary);
      });
  control = failed_result.record_batch_result(/*worker_index=*/0,
                                              /*gated_hits=*/{1, 1},
                                              /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  failed_result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/false, /*worker_quiescent=*/false);
  control = failed_result.record_batch_result(/*worker_index=*/1,
                                              /*gated_hits=*/{1, 1},
                                              /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  failed_result.mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);
  EXPECT_EQ(failed_hit_units, 0u);

  for (bool close_before_reply : {false, true}) {
    size_t callback_count = 0;
    PrefetchResult rejected_result(
        /*worker_count=*/1,
        make_gated_prefetch_request(/*unit_count=*/2),
        /*batch_size=*/2,
        /*timeout_ms=*/-1,
        [] { return false; },
        [&callback_count](PrefetchSummary summary, bool workers_quiescent) {
          EXPECT_EQ(contiguous_gated_prefix(summary), 0u);
          EXPECT_TRUE(workers_quiescent);
          ++callback_count;
        });
    rejected_result.begin_worker_rpc(/*worker_index=*/0);
    if (close_before_reply) {
      rejected_result.mark_worker_ended(
          /*worker_index=*/0, /*worker_ok=*/false, /*worker_quiescent=*/false);
      EXPECT_EQ(callback_count, 0u);
    }
    rejected_result.complete_worker_rpc(
        /*worker_index=*/0, /*rejected_before_start=*/true);
    EXPECT_EQ(callback_count, 1u);
    rejected_result.mark_worker_ended(
        /*worker_index=*/0, /*worker_ok=*/false, /*worker_quiescent=*/false);
    EXPECT_EQ(callback_count, 1u);
  }

  size_t ambiguous_callback_count = 0;
  PrefetchResult ambiguous_result(
      /*worker_count=*/1,
      make_gated_prefetch_request(/*unit_count=*/2),
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&ambiguous_callback_count](PrefetchSummary summary,
                                  bool workers_quiescent) {
        EXPECT_EQ(contiguous_gated_prefix(summary), 0u);
        EXPECT_FALSE(workers_quiescent);
        ++ambiguous_callback_count;
      });
  ambiguous_result.begin_worker_rpc(/*worker_index=*/0);
  ambiguous_result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/false, /*worker_quiescent=*/false);
  EXPECT_EQ(ambiguous_callback_count, 0u);
  ambiguous_result.complete_worker_rpc(
      /*worker_index=*/0, /*rejected_before_start=*/false);
  EXPECT_EQ(ambiguous_callback_count, 1u);
}

TEST(PrefetchResultTest, WorkersAdvanceIndependently) {
  StoragePrefetchRequest request =
      make_gated_prefetch_request(/*unit_count=*/4);
  PrefetchResult result(
      /*worker_count=*/2,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [](PrefetchSummary /*summary*/, bool /*workers_quiescent*/) {});
  const std::vector<uint8_t> hits = {1, 1};

  std::optional<PrefetchControl> control =
      result.record_batch_result(/*worker_index=*/0, hits, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control = result.record_batch_result(/*worker_index=*/0, hits, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);

  control = result.record_batch_result(/*worker_index=*/1, hits, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control = result.record_batch_result(/*worker_index=*/1, hits, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  result.mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);
}

TEST(PrefetchResultTest, OptionalMissDoesNotStopGatePrefix) {
  StoragePrefetchRequest request = make_gated_prefetch_request(
      /*unit_count=*/2, /*include_linear=*/true);

  PrefetchSummary summary;
  PrefetchResult result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&summary](PrefetchSummary value, bool /*workers_quiescent*/) {
        summary = std::move(value);
      });
  const std::optional<PrefetchControl> control = result.record_batch_result(
      /*worker_index=*/0,
      /*gated_hits=*/std::vector<uint8_t>{1, 1},
      /*non_gated_hits=*/std::vector<uint8_t>{0, 0});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);

  EXPECT_EQ(summary.gated_hits, (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(summary.non_gated_hits, (std::vector<uint8_t>{0, 0}));
}

TEST(PrefetchResultTest, LogicalHitsAreAndedAcrossWorkers) {
  StoragePrefetchRequest request = make_gated_prefetch_request(
      /*unit_count=*/2, /*include_linear=*/true);

  PrefetchSummary summary;
  PrefetchResult result(
      /*worker_count=*/2,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&summary](PrefetchSummary value, bool /*workers_quiescent*/) {
        summary = std::move(value);
      });
  const std::vector<uint8_t> worker_zero_gated = {1, 1};
  const std::vector<uint8_t> worker_zero_non_gated = {0, 1};
  const std::vector<uint8_t> worker_one_gated = {1, 1};
  const std::vector<uint8_t> worker_one_non_gated = {1, 0};
  ASSERT_TRUE(
      result.record_batch_result(0, worker_zero_gated, worker_zero_non_gated)
          .has_value());
  result.mark_worker_ended(0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  ASSERT_TRUE(
      result.record_batch_result(1, worker_one_gated, worker_one_non_gated)
          .has_value());
  result.mark_worker_ended(1, /*worker_ok=*/true, /*worker_quiescent=*/true);

  EXPECT_EQ(summary.gated_hits, (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(summary.non_gated_hits, (std::vector<uint8_t>{0, 0}));
}

TEST(PrefetchResultTest, WorkerFailureMarksSummaryUnsuccessful) {
  StoragePrefetchRequest request;
  BlockTransferInfo info(/*src_block_id=*/-1, /*dst_block_id=*/0);
  info.transfer_type = TransferType::G2H;
  info.block_type = BlockType::KV;
  request.transfer_infos.emplace_back(info);
  PrefetchUnit unit;
  unit.gated_end = 1;
  unit.end = 1;
  request.units.emplace_back(unit);

  PrefetchSummary summary;
  PrefetchResult result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/1,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&summary](PrefetchSummary value, bool /*workers_quiescent*/) {
        summary = std::move(value);
      });
  ASSERT_TRUE(result
                  .record_batch_result(
                      0, std::vector<uint8_t>{1}, std::vector<uint8_t>{1})
                  .has_value());
  result.mark_worker_ended(0, /*worker_ok=*/false, /*worker_quiescent=*/false);

  EXPECT_TRUE(summary.gated_hits.empty());
}

TEST(PrefetchResultTest, StopsAfterCancellationOrTimeout) {
  bool cancelled = false;
  size_t common_hit_units = 0;
  StoragePrefetchRequest request =
      make_gated_prefetch_request(/*unit_count=*/4);
  PrefetchResult cancelled_result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [&cancelled] { return cancelled; },
      [&common_hit_units](PrefetchSummary summary, bool workers_quiescent) {
        EXPECT_TRUE(workers_quiescent);
        common_hit_units = contiguous_gated_prefix(summary);
      });
  cancelled = true;
  std::optional<PrefetchControl> control = cancelled_result.record_batch_result(
      /*worker_index=*/0,
      /*gated_hits=*/{1, 1},
      /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  EXPECT_FALSE(cancelled_result
                   .record_batch_result(/*worker_index=*/0,
                                        /*gated_hits=*/{1, 1},
                                        /*non_gated_hits=*/{1, 1})
                   .has_value());
  cancelled_result.mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  EXPECT_EQ(common_hit_units, 2u);

  PrefetchResult timed_out_result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/1,
      [] { return false; },
      [](PrefetchSummary /*summary*/, bool /*workers_quiescent*/) {});
  EXPECT_EQ(timed_out_result.stream_idle_timeout_ms(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  control = timed_out_result.record_batch_result(/*worker_index=*/0,
                                                 /*gated_hits=*/{1, 1},
                                                 /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
}

TEST_F(CacheTierManagerTest, DeviceOnlyManagerAdmitsWithoutStoreOrHostWork) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_host_offload(false);
  KVCacheManager pool(options);
  EXPECT_FALSE(pool.supports_host_cache_restore());
  EXPECT_FALSE(pool.has_storage_prefetch());
  const std::vector<int32_t> tokens(257, 37);
  auto request = make_test_request(tokens);
  bool admitted = false;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> ready) {
    EXPECT_EQ(ready, request);
    admitted = true;
  });
  EXPECT_TRUE(admitted);
  Sequence* sequence = request->sequences().front().get();
  EXPECT_EQ(sequence->dp_rank(), -1);
  EXPECT_TRUE(pool.allocate(sequence));
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest, RejectedStoreSnapshotReleasesCachedHostPages) {
  KVCacheManager manager(make_flat_kv_options());
  auto* host = CacheTierTestPeer::host_leaves(manager).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(256, 31);
  seed_host_prefix(host, tokens);
  const size_t used = host->num_used_blocks();
  auto snapshot = host->allocate_shared(tokens);
  ASSERT_FALSE(snapshot.empty());
  EXPECT_GT(host->num_used_blocks(), used);

  auto workers = std::make_shared<RecordingHostRestoreCoordinator>();
  GlobalKVConnector store(*manager.scheduler_tasks(), std::move(workers));
  const auto status = store.write_snapshot(
      /*dp_rank=*/0, std::move(snapshot), /*mappings=*/{});
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(host->num_used_blocks(), used);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 2u);
}

TEST_F(CacheTierManagerTest, HostHitIsAdmittedWhileGlobalSnapshotIsPending) {
  for (const bool layerwise : {false, true}) {
    SCOPED_TRACE(layerwise);
    auto options = make_flat_kv_options();
    options.enable_kvcache_store(true).layerwise_host_offload(layerwise);
    auto transfers = std::make_shared<DeferredOffloadCoordinator>();
    KVCacheManager manager(
        options, 1, nullptr, std::nullopt, std::nullopt, transfers);
    std::vector<int32_t> tokens(257, 23);
    auto source = make_test_sequence(0, tokens);
    ASSERT_TRUE(manager.allocate(&source, tokens.size()));
    if (layerwise) {
      BatchGroup batch = BatchFactory(1).create_batches({&source}, {257});
      manager.transfer_blocks(batch);
      source.kv_state().set_kv_cache_tokens_num(tokens.size());
      batch[0].process_sample_output(RawForwardOutput{},
                                     BatchOutputAction::RESERVE_PENDING);
      manager.scheduler_tasks()->run_ready();
      EXPECT_NE(transfers->last_direction, TransferType::H2G);
      batch[0].process_sample_output(RawForwardOutput{},
                                     BatchOutputAction::COMMIT_PENDING);
      manager.deallocate(&source);
      manager.scheduler_tasks()->run_ready();
      EXPECT_NE(transfers->last_direction, TransferType::H2G);
      transfers->finish_writeback(0);
    } else {
      source.kv_state().set_kv_cache_tokens_num(tokens.size());
      manager.deallocate(&source);
      manager.transfer_blocks();
      EXPECT_EQ(transfers->last_direction, TransferType::D2H);
      transfers->finish_worker(0, true);
    }
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(transfers->last_direction, TransferType::H2G);

    evict_device_prefix_cache(manager);
    auto request = make_test_request(tokens);
    bool admitted = false;
    manager.prefetch_from_storage(
        request, [&](auto ready) { admitted = ready == request; });
    manager.scheduler_tasks()->run_ready();
    EXPECT_TRUE(admitted);
    EXPECT_EQ(
        request->sequences().front()->host_kv_state().kv_cache_tokens_num(),
        256u);
    EXPECT_FALSE(manager.has_pending_async_block_release());
    auto* replay = request->sequences().front().get();
    EXPECT_TRUE(manager.allocate(replay, tokens.size()));
    CacheTierTestPeer::dispatch_pending_h2d(manager, *replay);
    EXPECT_EQ(transfers->restored_blocks, 2u);
    transfers->finish_worker(0, true);
    manager.scheduler_tasks()->run_ready();
    EXPECT_FALSE(manager.has_pending_async_block_release());
    manager.deallocate(request.get());
  }
}

TEST_F(CacheTierManagerTest, StoreLocalHitQueuesCompletionWithoutTransfer) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  KVCacheManager pool(options);
  const std::vector<int32_t> tokens(257, 71);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  seed_host_prefix(host,
                   std::vector<int32_t>(tokens.begin(), tokens.end() - 1));
  auto request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  size_t admissions = 0;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> ready) {
    EXPECT_EQ(ready, request);
    ++admissions;
  });
  EXPECT_EQ(admissions, 0u);
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());
  size_t notifications = 0;
  pool.scheduler_tasks()->set_wakeup([&] { ++notifications; });
  EXPECT_EQ(notifications, 1u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 1u);
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 256u);
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest, StorePrefixIncludesOnlyImagesSeenSoFar) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  KVCacheManager manager(options);
  auto& host = CacheTierTestPeer::host_connector(manager);
  host.require_store_prefix(true);
  const auto snapshot = [this, &host](uint8_t first, uint8_t second) {
    Sequence sequence =
        make_test_sequence(/*index=*/0, std::vector<int32_t>(513, 7));
    sequence.set_dp_rank(0);
    const auto add_image = [&sequence](int32_t offset, uint8_t key) {
      auto& image = sequence.mutable_mm_data().add(MMType::IMAGE);
      image.mutable_state().mutable_token_pos() = {offset, 1};
      image.mutable_state().mutable_schedule_data().key.data[0] = key;
    };
    if (first) {
      add_image(/*offset=*/128, first);
      add_image(/*offset=*/260, second);
      add_image(/*offset=*/512, /*key=*/3);  // Outside the snapshot.
    }
    auto probe = host.store_prefix_keys(sequence, /*base_tokens=*/0);
    return probe.keys.transfer_infos.at(0).store_prefix;
  };
  const auto text = snapshot(/*first=*/0, /*second=*/0);
  const auto original = snapshot(/*first=*/1, /*second=*/2);
  const auto new_first = snapshot(/*first=*/4, /*second=*/2);
  const auto new_second = snapshot(/*first=*/1, /*second=*/5);
  ASSERT_EQ(original->multimodal_salts_size(), 2);
  EXPECT_EQ(original->cache_salt(), text->cache_salt());
  EXPECT_EQ(original->multimodal_salts(0).offset(), 128u);
  EXPECT_EQ(original->multimodal_salts(1).offset(), 260u);
  EXPECT_EQ(original->multimodal_salts(0).cache_salt(),
            new_second->multimodal_salts(0).cache_salt());
  EXPECT_NE(original->multimodal_salts(1).cache_salt(),
            new_second->multimodal_salts(1).cache_salt());
  EXPECT_NE(original->multimodal_salts(1).cache_salt(),
            new_first->multimodal_salts(1).cache_salt());
}

TEST_F(CacheTierManagerTest, LookupDeadlineIncludesExecutorQueue) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  KVCacheManager manager(options);
  auto metadata = std::make_unique<test::StoreMetadata>();
  metadata->set_prefix_layouts({{{BlockType::KV, {"kv"}}}});
  // If a queued lookup reaches the backend, the completion reports an error.
  metadata->error = true;
  manager.configure_store({std::move(metadata), /*timeout_ms=*/1});
  const std::vector<int32_t> tokens(257, 73);
  auto* host = CacheTierTestPeer::host_leaves(manager).at(BlockType::KV).leaf;
  seed_host_prefix(host, std::vector<int32_t>(128, 73));
  auto request = make_test_request(tokens);
  auto& sequence = *request->sequences().front();
  sequence.set_dp_rank(0);
  folly::ManualExecutor io;
  std::optional<Status> status;
  CacheTierTestPeer::hierarchy(manager).prefetch(
      request,
      [&status](std::shared_ptr<Request> /*unused*/, Status result) {
        status = std::move(result);
      },
      &io);
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  io.drain();
  manager.scheduler_tasks()->run_ready();
  ASSERT_TRUE(status.has_value());
  EXPECT_TRUE(status->ok());
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 128u);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 1u);
  manager.deallocate(request.get());
}

TEST_F(CacheTierManagerTest, StoreOnlyFillsMissingHostPagesAndCheckpoint) {
  for (bool missing_checkpoint : {true, false}) {
    SCOPED_TRACE(missing_checkpoint);
    auto options = make_flat_kv_linear_options();
    options.enable_kvcache_store(true);
    auto workers = std::make_shared<FakePrefetchCoordinator>(2);
    KVCacheManager manager(
        options, 1, nullptr, std::nullopt, std::nullopt, workers);
    auto& metadata =
        test::StoreMetadata::attach(manager, /*dp_size=*/1, /*shards=*/2);
    // Only one logical page should reach metadata, across its two shards.
    metadata.hits = {1, 1};
    const std::vector<int32_t> tokens(257, 83);
    auto request = make_test_request(tokens);
    auto* sequence = request->sequences().front().get();
    const auto& host = CacheTierTestPeer::host_leaves(manager);
    auto* dense = host.at(BlockType::KV).leaf;
    auto* linear = host.at(BlockType::LINEAR).leaf;
    seed_host_prefix(dense, tokens);
    seed_host_prefix(
        linear,
        std::vector<int32_t>(
            tokens.begin(), tokens.begin() + (missing_checkpoint ? 128 : 256)));
    if (!missing_checkpoint) {
      ASSERT_TRUE(dense->evict_cached_block(sequence->block_hashes(16)[10]));
    }
    const auto free_dense = dense->num_free_blocks();
    const auto free_linear = linear->num_free_blocks();
    size_t admissions = 0;
    manager.prefetch_from_storage(request, [&](auto) { ++admissions; });
    manager.scheduler_tasks()->run_ready();
    ASSERT_NE(workers->result(), nullptr);
    const auto& plan = workers->request();
    ASSERT_EQ(plan.transfer_infos.size(), 1u);
    const auto& page = plan.transfer_infos.front();
    EXPECT_EQ(page.block_type,
              missing_checkpoint ? BlockType::LINEAR : BlockType::KV);
    EXPECT_EQ(page.store_page, missing_checkpoint ? 1u : 10u);
    EXPECT_EQ(dense->num_free_blocks(), free_dense - !missing_checkpoint);
    EXPECT_EQ(linear->num_free_blocks(), free_linear - missing_checkpoint);
    workers->finish_worker(0, 1);
    EXPECT_EQ(admissions, 0u);
    workers->finish_worker(1, 1);
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(admissions, 1u);
    EXPECT_EQ(sequence->kv_cache_tokens_num(), 256u);
    EXPECT_EQ(sequence->host_kv_state().num_cached_blocks(BlockType::KV), 16u);
    EXPECT_EQ(
        count_valid_blocks(sequence->host_kv_state().blocks(BlockType::LINEAR)),
        1u);
    manager.deallocate(request.get());
  }
}

TEST_F(CacheTierManagerTest,
       CheckpointShortageAndCancellationReleaseStoreTargets) {
  auto options = make_flat_kv_linear_options();
  options.enable_kvcache_store(true).host_num_blocks_by_type(
      {{BlockType::KV, 17}, {BlockType::LINEAR, 3}});
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
  test::StoreMetadata::attach(manager);
  const auto& host = CacheTierTestPeer::host_leaves(manager);
  auto* dense = host.at(BlockType::KV).leaf;
  auto* linear = host.at(BlockType::LINEAR).leaf;
  const std::vector<int32_t> prefix(128, 83);
  seed_host_prefix(dense, prefix);
  seed_host_prefix(linear, prefix);

  // The mounted checkpoint must survive a failure to reserve its successor.
  auto held = linear->allocate(/*num_blocks=*/1);
  ASSERT_EQ(held.size(), 1u);
  const std::vector<int32_t> tokens(257, 83);
  auto request = make_test_request(tokens);
  size_t admissions = 0;
  manager.prefetch_from_storage(request, [&](auto) { ++admissions; });
  manager.scheduler_tasks()->run_ready();
  EXPECT_EQ(workers->result(), nullptr);
  EXPECT_EQ(admissions, 1u);
  const auto& base = request->sequences().front()->host_kv_state();
  EXPECT_EQ(base.kv_cache_tokens_num(), prefix.size());
  EXPECT_EQ(base.num_blocks(BlockType::KV), 8u);
  EXPECT_EQ(base.num_cached_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(dense->num_free_blocks(), 8u);
  manager.deallocate(request.get());
  Block::release(std::move(held));

  auto retry = make_test_request(tokens);
  manager.prefetch_from_storage(retry, [&](auto) { ++admissions; });
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  EXPECT_EQ(workers->request().units.size(), 1u);
  EXPECT_EQ(dense->num_free_blocks(), 0u);
  EXPECT_EQ(linear->num_free_blocks(), 0u);
  retry->set_cancel();
  workers->finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  manager.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 2u);
  EXPECT_FALSE(retry->sequences().front()->has_any_blocks());
  EXPECT_EQ(dense->num_free_blocks(), 8u);
  EXPECT_EQ(linear->num_free_blocks(), 1u);
  EXPECT_EQ(dense->num_used_blocks(), 0u);
  EXPECT_EQ(linear->num_used_blocks(), 0u);
  EXPECT_EQ(dense->num_blocks_in_prefix_cache(), 8u);
  EXPECT_EQ(linear->num_blocks_in_prefix_cache(), 1u);
}

TEST_F(CacheTierManagerTest, StoreLookupReservesOnlyTheSelectedHostRange) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto workers = std::make_shared<FakePrefetchCoordinator>(1);
  KVCacheManager manager(
      options, 1, nullptr, std::nullopt, std::nullopt, workers);
  auto& metadata =
      test::StoreMetadata::attach(manager, /*dp_size=*/1, /*shards=*/2);
  // Only one shard of the third logical page is absent.
  metadata.hits = {1, 1, 1, 1, 1, 0, 1, 1};
  auto request = make_test_request(std::vector<int32_t>(513, 73));
  auto* host = CacheTierTestPeer::host_leaves(manager).at(BlockType::KV).leaf;
  const auto available = host->num_free_blocks();
  size_t admissions = 0;
  manager.prefetch_from_storage(request, [&](auto) { ++admissions; });
  EXPECT_EQ(host->num_free_blocks(), available);
  EXPECT_EQ(workers->result(), nullptr);
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  ASSERT_EQ(workers->request().units.size(), 2u);
  EXPECT_EQ(host->num_free_blocks() + 2, available);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
  workers->finish_worker(0, 2);
  manager.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 1u);
  EXPECT_EQ(request->sequences().front()->kv_cache_tokens_num(), 256u);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 2u);
  manager.deallocate(request.get());
}

TEST_F(CacheTierManagerTest,
       LookupAndReadErrorsPreserveOnlyExistingHostPrefix) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto workers = std::make_shared<FakePrefetchCoordinator>(1);
  KVCacheManager manager(
      options, 1, nullptr, std::nullopt, std::nullopt, workers);
  auto& metadata = test::StoreMetadata::attach(manager);
  auto* host = CacheTierTestPeer::host_leaves(manager).at(BlockType::KV).leaf;
  const std::vector<int32_t> tokens(641, 73);
  seed_host_prefix(host,
                   std::vector<int32_t>(tokens.begin(), tokens.begin() + 128));
  const size_t available = host->num_free_blocks();

  for (const bool lookup_error : {true, false}) {
    SCOPED_TRACE(lookup_error);
    metadata.error = lookup_error;
    auto request = make_test_request(tokens);
    auto& sequence = *request->sequences().front();
    sequence.set_dp_rank(0);
    std::optional<Status> status;
    CacheTierTestPeer::hierarchy(manager).prefetch(
        request, [&](auto, Status result) { status = std::move(result); }, {});
    manager.scheduler_tasks()->run_ready();
    if (lookup_error) {
      EXPECT_EQ(workers->result(), nullptr);
    } else {
      ASSERT_NE(workers->result(), nullptr);
      ASSERT_FALSE(status.has_value());
      ASSERT_EQ(workers->result()->record_batch_result(0, {1, 1}, {1, 1}),
                PrefetchControl::CONTINUE);
      workers->result()->mark_worker_failed();
      workers->result()->mark_worker_ended(0, true, true);
      manager.scheduler_tasks()->run_ready();
    }
    ASSERT_TRUE(status.has_value());
    EXPECT_EQ(status->code(), StatusCode::UNAVAILABLE);
    EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 128u);
    EXPECT_EQ(host->num_blocks_in_prefix_cache(), 1u);
    manager.deallocate(request.get());
    EXPECT_EQ(host->num_free_blocks(), available);
  }
}

TEST_F(CacheTierManagerTest, StoreReadWaitsForLastRpcAndLeaseRelease) {
  for (const bool released : {true, false}) {
    SCOPED_TRACE(released);
    auto options = make_flat_kv_options();
    options.enable_kvcache_store(true);
    auto workers =
        std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
    KVCacheManager manager(
        options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
    auto metadata = std::make_unique<LeasedStoreMetadata>();
    auto& store = *metadata;
    manager.configure_store({std::move(metadata)});
    auto* host = CacheTierTestPeer::host_leaves(manager).at(BlockType::KV).leaf;
    const size_t available = host->num_free_blocks();
    auto request = make_test_request(std::vector<int32_t>(257, 73));
    request->sequences().front()->set_dp_rank(/*dp_rank=*/0);
    std::weak_ptr<Request> pending = request;
    const auto scheduler = std::this_thread::get_id();
    size_t completions = 0;
    CacheTierTestPeer::hierarchy(manager).prefetch(
        std::move(request),
        [&manager, &completions, pending, scheduler, released](
            std::shared_ptr<Request> ready, Status status) {
          ++completions;
          EXPECT_EQ(std::this_thread::get_id(), scheduler);
          EXPECT_EQ(ready, pending.lock());
          EXPECT_EQ(status.code(),
                    released ? StatusCode::OK : StatusCode::UNAVAILABLE);
          EXPECT_EQ(
              ready->sequences().front()->host_kv_state().kv_cache_tokens_num(),
              released ? 256u : 0u);
          manager.deallocate(ready.get());
        },
        {});
    manager.scheduler_tasks()->run_ready();
    const auto& result = workers->result();
    EXPECT_NE(result, nullptr);
    if (result) {
      result->begin_worker_rpc(/*worker_index=*/0);
      workers->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
      EXPECT_EQ(store.release_count, 0u);
      result->complete_worker_rpc(/*worker_index=*/0,
                                  /*rejected_before_start=*/false);
    }
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(store.release_count, 1u);
    EXPECT_EQ(completions, 0u);
    EXPECT_FALSE(pending.expired());
    EXPECT_EQ(host->num_free_blocks() + 2, available);
    EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);

    std::thread io([&store, released] { store.release.setValue(released); });
    io.join();
    EXPECT_EQ(completions, 0u);
    EXPECT_FALSE(pending.expired());
    EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(completions, 1u);
    EXPECT_TRUE(pending.expired());
    EXPECT_EQ(host->num_blocks_in_prefix_cache(), released ? 2u : 0u);
    EXPECT_EQ(host->num_free_blocks(), released ? available - 2 : available);
  }
}

TEST_F(CacheTierManagerTest, CancelledLookupReleasesLeaseWithoutHostTargets) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
  auto metadata = std::make_unique<LeasedStoreMetadata>();
  auto& store = *metadata;
  manager.configure_store({std::move(metadata)});
  auto request = make_test_request(std::vector<int32_t>(257, 73));
  size_t completions = 0;
  manager.prefetch_from_storage(
      request,
      [&completions](std::shared_ptr<Request> /*unused*/) { ++completions; });
  request->set_cancel();
  manager.scheduler_tasks()->run_ready();
  if (workers->result()) {
    ADD_FAILURE() << "Cancelled lookup dispatched a Store read";
    workers->finish_worker(/*worker_index=*/0, /*hit_units=*/0);
  }
  EXPECT_EQ(store.release_count, 1u);
  EXPECT_EQ(completions, 0u);
  EXPECT_FALSE(request->sequences().front()->has_any_blocks());
  store.release.setValue(/*value=*/true);
  manager.shutdown_storage_prefetch();
  EXPECT_EQ(completions, 1u);
}

TEST_F(CacheTierManagerTest, StoreDuplicateWorkerEndAdmitsRequestOnce) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  auto request = make_test_request(std::vector<int32_t>(257, 73));
  size_t admissions = 0;
  pool.prefetch_from_storage(request,
                             [&](std::shared_ptr<Request>) { ++admissions; });
  pool.scheduler_tasks()->run_ready();
  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  coordinator->result()->mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 0u);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/2);
  coordinator->result()->mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 1u);
  coordinator->result()->mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 1u);
  pool.deallocate(request->sequences().front().get());
}

TEST_F(CacheTierManagerTest, StoreMultiSequenceRequestWaitsForEveryRank) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager pool(options,
                      /*dp_size=*/2,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool, /*dp_size=*/2);
  auto request = make_test_request(std::vector<int32_t>(257, 79), 2);
  ASSERT_TRUE(request->expand_sequences(/*share_prefix=*/false));
  ASSERT_EQ(request->sequences().size(), 2u);
  request->sequences()[0]->set_dp_rank(0);
  request->sequences()[1]->set_dp_rank(1);
  // DP 0 completes locally; DP 1 still needs a Store read.
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool, 0).at(BlockType::KV).leaf;
  seed_host_prefix(host, std::vector<int32_t>(256, 79));
  size_t admissions = 0;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> ready) {
    EXPECT_EQ(ready, request);
    ++admissions;
  });
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(coordinator->dp_rank(), 1u);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 0u);
  EXPECT_TRUE(request->sequences()[0]->host_kv_state().prefix_cache_matched());
  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(admissions, 1u);
  EXPECT_TRUE(request->sequences()[1]->host_kv_state().prefix_cache_matched());
  pool.deallocate(request.get());
}

TEST_F(CacheTierManagerTest, StoreShutdownWaitsForWritesAndReleasesTargets) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  BlockManager* host =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const size_t free_before = host->num_free_blocks();
  auto request = make_test_request(std::vector<int32_t>(257, 83));
  size_t admissions = 0;
  pool.prefetch_from_storage(request,
                             [&](std::shared_ptr<Request>) { ++admissions; });
  pool.scheduler_tasks()->run_ready();
  std::promise<void> destroying;
  auto teardown = std::async(std::launch::async, [&] {
    destroying.set_value();
    pool.shutdown_storage_prefetch();
  });
  destroying.get_future().wait();
  EXPECT_EQ(teardown.wait_for(std::chrono::milliseconds(10)),
            std::future_status::timeout);
  EXPECT_LT(host->num_free_blocks(), free_before);
  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/2);
  teardown.get();
  EXPECT_EQ(admissions, 1u);
  EXPECT_EQ(host->num_free_blocks(), free_before);
  EXPECT_EQ(host->num_blocks_in_prefix_cache(), 0u);
  EXPECT_FALSE(request->sequences().front()->host_kv_state().has_any_blocks());
}

TEST_F(CacheTierManagerTest, StoragePrefetchTimeoutWaitsForWorkersToEnd) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator = std::make_shared<FakePrefetchCoordinator>(
      /*worker_count=*/2, /*timeout_ms=*/1);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(1025, 83);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  int32_t completion_notifications = 0;
  pool.scheduler_tasks()->set_wakeup(
      [&completion_notifications] { ++completion_notifications; });

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_NE(coordinator->result(), nullptr);
  EXPECT_EQ(coordinator->request().units.size(), 8u);
  EXPECT_EQ(coordinator->request().batch_count(2), 4u);
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  std::optional<PrefetchControl> control =
      coordinator->result()->record_batch_result(/*worker_index=*/0,
                                                 /*gated_hits=*/{1, 1},
                                                 /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  coordinator->result()->mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  EXPECT_FALSE(completed);
  EXPECT_EQ(completion_notifications, 1);
  control =
      coordinator->result()->record_batch_result(/*worker_index=*/1,
                                                 /*gated_hits=*/{1, 1},
                                                 /*non_gated_hits=*/{1, 1});
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  coordinator->result()->mark_worker_ended(
      /*worker_index=*/1, /*worker_ok=*/true, /*worker_quiescent=*/true);

  EXPECT_FALSE(completed);
  EXPECT_EQ(completion_notifications, 2);
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 256u);
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest, StoragePrefetchPublishesOnlyAfterAllTpWorkersEnd) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(1025, 73);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_EQ(coordinator->dp_rank(), 0u);
  ASSERT_EQ(coordinator->request().units.size(), 8u);
  ASSERT_NE(coordinator->result(), nullptr);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());

  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/8);
  EXPECT_FALSE(completed);
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());
  std::thread worker([coordinator] {
    coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/8);
  });
  worker.join();

  EXPECT_FALSE(completed);
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->kv_state().prefix_cache_matched());
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  pool.allocate_shared(sequence);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::KV), 8u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 1024u);
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest, CancelledStoragePrefetchReleasesReservedBlocks) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(1025);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(i / 128);
  }
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const std::vector<int32_t> cached_tokens(tokens.begin(),
                                           tokens.begin() + 512);
  seed_host_prefix(host_leaf, cached_tokens);
  const size_t free_blocks_before = host_leaf->num_free_blocks();
  const size_t cached_blocks_before = host_leaf->num_blocks_in_prefix_cache();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_NE(coordinator->result(), nullptr);
  ASSERT_LT(host_leaf->num_free_blocks(), free_blocks_before);
  request->set_cancel();

  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  EXPECT_FALSE(completed);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/2);

  EXPECT_FALSE(completed);
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  EXPECT_EQ(host_leaf->num_free_blocks(), free_blocks_before);
  EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), cached_blocks_before);
  EXPECT_EQ(host_leaf->num_used_blocks(), 0u);
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());

  // Cancellation after completed writes releases reservations. A stream close
  // during an unconfirmed write must instead keep block ids out of circulation.
  request = make_test_request(tokens);
  sequence = request->sequences().front().get();
  completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  const size_t free_blocks_during_write = host_leaf->num_free_blocks();
  ASSERT_LT(free_blocks_during_write, free_blocks_before);
  coordinator->finish_worker(/*worker_index=*/0,
                             /*hit_units=*/2,
                             /*worker_ok=*/false,
                             /*worker_quiescent=*/false);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/2);
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  EXPECT_EQ(host_leaf->num_free_blocks(), free_blocks_during_write);

  const auto last_read = coordinator->result();
  request = make_test_request(tokens);
  completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  const auto& local = request->sequences().front()->host_kv_state();
  EXPECT_TRUE(local.prefix_cache_matched());
  EXPECT_EQ(local.kv_cache_tokens_num(), cached_tokens.size());
  EXPECT_EQ(last_read, coordinator->result());
  EXPECT_EQ(host_leaf->num_free_blocks(), free_blocks_during_write);
}

TEST_F(CacheTierManagerTest, FailedStoragePrefetchDoesNotPublishHostPrefix) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  auto engine = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      engine);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(1025, 41);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  BlockManager* host_leaf =
      CacheTierTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_NE(engine->result(), nullptr);
  engine->finish_worker(/*worker_index=*/0,
                        /*hit_units=*/0,
                        /*worker_ok=*/false);
  pool.scheduler_tasks()->run_ready();

  EXPECT_TRUE(completed);
  EXPECT_EQ(host_leaf->num_used_blocks(), 0u);
  EXPECT_EQ(host_leaf->num_blocks_in_prefix_cache(), 0u);
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());
}

TEST_F(CacheTierManagerTest,
       TypedStoragePrefetchRetainsLongestPrefixWithinHostCapacity) {
  constexpr size_t kPromptTokens = 32769;
  KVCacheManager::Options options = make_typed_cache_options();
  options.enable_kvcache_store(true).host_num_blocks_by_type(
      {{BlockType::SWA, 129}, {BlockType::C4, 33}, {BlockType::C128, 2}});
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(kPromptTokens, 79);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_NE(coordinator->result(), nullptr);
  EXPECT_EQ(coordinator->request().units.size(), 1u);
  EXPECT_EQ(coordinator->request().units[0].end, 34u);

  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  EXPECT_FALSE(completed);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/1);
  EXPECT_FALSE(completed);
  pool.scheduler_tasks()->run_ready();
  ASSERT_TRUE(completed);

  pool.allocate_shared(sequence);
  const Slice<Block> swa_blocks =
      sequence->host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(swa_blocks.size(), 128u);
  for (size_t i = 0; i + 1 < swa_blocks.size(); ++i) {
    EXPECT_FALSE(swa_blocks[i].is_valid());
  }
  EXPECT_TRUE(swa_blocks.back().is_valid());
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::C4), 32u);
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::C128), 1u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 16384u);
  pool.deallocate(sequence);
}

TEST_F(CacheTierManagerTest, TypedStoragePrefetchStopsAtFirstIncompleteUnit) {
  constexpr size_t kPromptTokens = 32769;
  KVCacheManager::Options options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  auto coordinator =
      std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      coordinator);
  test::StoreMetadata::attach(pool);
  std::vector<int32_t> tokens(kPromptTokens, 79);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  pool.scheduler_tasks()->run_ready();
  ASSERT_NE(coordinator->result(), nullptr);
  ASSERT_EQ(coordinator->request().units.size(), 2u);
  EXPECT_EQ(coordinator->request().units[1].end, 68u);

  coordinator->finish_worker(/*worker_index=*/0, /*hit_units=*/0);
  EXPECT_FALSE(completed);
  coordinator->finish_worker(/*worker_index=*/1, /*hit_units=*/2);

  EXPECT_FALSE(completed);
  pool.scheduler_tasks()->run_ready();
  EXPECT_TRUE(completed);
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
}

TEST_F(CacheTierManagerTest, StorePublishesWindowOnlyAfterAllHistoryWriters) {
  for (const bool complete : {false, true}) {
    SCOPED_TRACE(complete);
    SchedulerTaskQueue scheduler;
    auto workers = std::make_shared<DeferredOffloadCoordinator>(
        /*worker_count=*/2);
    GlobalKVConnector store(scheduler, workers);
    Block source(/*id=*/0, /*allocator=*/nullptr);
    std::vector<BlockTransferInfo> mappings;
    mappings.reserve(4);
    for (const auto type :
         {BlockType::C1, BlockType::SWA, BlockType::C2, BlockType::C1}) {
      mappings.emplace_back(source.id(),
                            -1,
                            source.get_immutable_hash_value(),
                            TransferType::H2G,
                            type);
    }
    ASSERT_TRUE(store
                    .write_snapshot(/*dp_rank=*/0,
                                    std::vector<Block>(4, source),
                                    std::move(mappings))
                    .ok());
    workers->finish_worker(/*index=*/1, /*success=*/true);
    EXPECT_EQ(workers->store_writes,
              (std::vector<std::vector<BlockType>>{
                  {BlockType::C1, BlockType::C2, BlockType::C1}}));
    workers->finish_worker(/*index=*/0, complete);
    EXPECT_EQ(workers->store_writes.size(), complete ? 2u : 1u);
    if (workers->store_writes.size() == 2u) {
      EXPECT_EQ(workers->store_writes.back(),
                (std::vector<BlockType>{BlockType::SWA}));
      workers->finish_worker(/*index=*/1, /*success=*/true);
      scheduler.run_ready();
      EXPECT_TRUE(source.is_shared());
      workers->finish_worker(/*index=*/0, /*success=*/true);
    }
    scheduler.run_ready();
    EXPECT_FALSE(source.is_shared());
  }
}

TEST_F(CacheTierManagerTest,
       V41StoreWritesKeepSequenceAndCheckpointBoundaries) {
  for (const bool layerwise : {false, true}) {
    SCOPED_TRACE(layerwise);
    auto options = make_v41_cache_options();
    options.enable_kvcache_store(true).layerwise_host_offload(layerwise);
    auto transfers = std::make_shared<DeferredOffloadCoordinator>();
    KVCacheManager manager(
        options, 1, nullptr, std::nullopt, std::nullopt, transfers);
    std::vector<std::vector<BlockTransferInfo>> snapshots;
    snapshots.reserve(2);
    CacheTierTestPeer::host_connector(manager).set_snapshot_callback(
        [&](int32_t /*dp_rank*/,
            std::vector<Block> blocks,
            std::vector<BlockTransferInfo> mappings) {
          snapshots.emplace_back(std::move(mappings));
          Block::release(std::move(blocks));
        });
    auto first = make_test_sequence(0, std::vector<int32_t>(769, 19));
    auto second = make_test_sequence(1, std::vector<int32_t>(769, 23));
    ASSERT_TRUE(manager.allocate(&first, 512));
    ASSERT_TRUE(manager.allocate(&second, 512));
    if (layerwise) {
      BatchGroup batch =
          BatchFactory(1).create_batches({&first, &second}, {512, 512});
      manager.transfer_blocks(batch);
      batch[0].bind_kv_transfers().lock()->complete();
      transfers->finish_writeback(/*index=*/0);
    } else {
      for (auto* sequence : {&first, &second}) {
        sequence->kv_state().set_kv_cache_tokens_num(512);
        manager.deallocate(sequence);
      }
      manager.transfer_blocks();
      transfers->finish_worker(/*index=*/0, /*success=*/true);
    }
    manager.scheduler_tasks()->run_ready();
    ASSERT_EQ(snapshots.size(), 2u);
    for (const auto& pages : snapshots) {
      ASSERT_EQ(pages.size(), 8u);
      std::map<BlockType, std::vector<uint32_t>> positions;
      for (const auto& page : pages) {
        EXPECT_EQ(page.transfer_type, TransferType::H2G);
        positions[page.block_type].emplace_back(page.store_page);
      }
      EXPECT_EQ(positions[BlockType::C1], (std::vector<uint32_t>{0, 1, 2, 3}));
      EXPECT_EQ(positions[BlockType::C2], (std::vector<uint32_t>{0, 1}));
      EXPECT_EQ(positions[BlockType::SWA], (std::vector<uint32_t>{1, 3}));
    }
    if (layerwise) {
      manager.deallocate_without_cache(&first);
      manager.deallocate_without_cache(&second);
    }
  }
}

TEST_F(CacheTierManagerTest, V41StoreRequiresAllShardsAndRoomForTheDecoder) {
  for (const BlockType missing :
       {BlockType::C1, BlockType::C2, BlockType::SWA}) {
    SCOPED_TRACE(static_cast<int32_t>(missing));
    auto options = make_v41_cache_options();
    options.enable_kvcache_store(true);
    auto workers =
        std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/2);
    KVCacheManager manager(
        options, 1, nullptr, std::nullopt, std::nullopt, workers);
    auto& metadata =
        test::StoreMetadata::attach(manager, /*dp_size=*/1, /*shards=*/2);
    // The last token alone cannot rebuild the decoder. Of the two earlier
    // checkpoints, the second lacks one shard of a required component.
    metadata.hits.assign(16, 1);
    const size_t page = missing == BlockType::C1   ? 5
                        : missing == BlockType::C2 ? 6
                                                   : 7;
    metadata.hits[2 * page + 1] = 0;
    auto request = make_test_request(std::vector<int32_t>(769, 19));
    auto& sequence = *request->sequences().front();
    auto& state = sequence.host_kv_state();
    manager.prefetch_from_storage(request, [](auto /*unused*/) {});
    manager.scheduler_tasks()->run_ready();
    ASSERT_NE(workers->result(), nullptr);
    const auto& plan = workers->request();
    ASSERT_EQ(plan.units.size(), 1u);
    EXPECT_EQ(plan.transfer_infos.size(), 4u);
    workers->finish_worker(/*worker_index=*/0, /*hit_units=*/1);
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(state.kv_cache_tokens_num(), 0u);
    workers->finish_worker(/*worker_index=*/1, /*hit_units=*/1);
    manager.scheduler_tasks()->run_ready();
    EXPECT_EQ(state.kv_cache_tokens_num(), 256u);
    EXPECT_EQ(state.num_blocks(BlockType::C1), 2u);
    EXPECT_EQ(state.num_blocks(BlockType::C2), 1u);
    EXPECT_EQ(count_valid_blocks(state.blocks(BlockType::SWA)), 1u);
    EXPECT_EQ(state.num_blocks(
                  options.cache_tables()->decoder_window()->partition_id),
              0u);
    ASSERT_TRUE(manager.allocate(&sequence, 384));
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 256u);
    EXPECT_EQ(CacheTierTestPeer::pending_load_infos(manager).size(), 4u);
    manager.deallocate(request.get());
  }
}

TEST_F(CacheTierManagerTest, CancelledV41StoreReadDoesNotPublishAnyPartition) {
  auto options = make_v41_cache_options();
  options.enable_kvcache_store(true);
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, 1, nullptr, std::nullopt, std::nullopt, workers);
  test::StoreMetadata::attach(manager);
  auto request = make_test_request(std::vector<int32_t>(769, 19));
  manager.prefetch_from_storage(request, [](auto /*unused*/) {});
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  const auto& state = request->sequences().front()->host_kv_state();
  ASSERT_EQ(workers->request().units.size(), 2u);
  EXPECT_EQ(state.num_blocks(BlockType::C1), 4u);
  EXPECT_EQ(state.num_blocks(BlockType::C2), 2u);
  EXPECT_EQ(count_valid_blocks(state.blocks(BlockType::SWA)), 2u);
  request->set_cancel();
  workers->finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  manager.scheduler_tasks()->run_ready();
  EXPECT_FALSE(state.has_any_blocks());
  for (const auto& [type, entry] : CacheTierTestPeer::host_leaves(manager)) {
    EXPECT_EQ(entry.leaf->num_used_blocks(), 0u);
    EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
  }
}

TEST_F(CacheTierManagerTest, StoreWindowMissRetainsOnlyTheLastCompleteUnit) {
  auto options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
  test::StoreMetadata::attach(manager);
  auto request = make_test_request(std::vector<int32_t>(32769, 79));
  const auto& state = request->sequences().front()->host_kv_state();
  bool completed = false;
  manager.prefetch_from_storage(request, [&](auto) { completed = true; });
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  const auto& plan = workers->request();
  ASSERT_EQ(plan.units.size(), 2u);
  EXPECT_FALSE(completed);
  EXPECT_EQ(state.num_cached_blocks(BlockType::SWA), 0u);
  EXPECT_EQ(state.kv_cache_tokens_num(), 0u);

  // Both compressed units hit, but the second window tail was not restored.
  ASSERT_EQ(
      workers->result()->record_batch_result(
          /*worker_index=*/0, /*gated_hits=*/{1, 1}, /*non_gated_hits=*/{1, 0}),
      PrefetchControl::STOP);
  workers->result()->mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  manager.scheduler_tasks()->run_ready();
  ASSERT_TRUE(completed);
  EXPECT_EQ(state.kv_cache_tokens_num(), 16384u);
  EXPECT_EQ(state.num_cached_blocks(BlockType::SWA), 128u);
  const auto window = state.blocks(BlockType::SWA);
  ASSERT_EQ(window.size(), 128u);
  EXPECT_EQ(count_valid_blocks(window), 1u);
  EXPECT_EQ(window.back().id(),
            plan.transfer_infos.at(plan.units.front().gated_end).dst_block_id);
  const auto& host = CacheTierTestPeer::host_leaves(manager);
  for (const BlockType type :
       {BlockType::SWA, BlockType::C4, BlockType::C128}) {
    auto* leaf = host.at(type).leaf;
    const size_t kept = type == BlockType::C4 ? 32u : 1u;
    EXPECT_EQ(leaf->num_blocks_in_prefix_cache(), kept);
    EXPECT_EQ(leaf->num_free_blocks() + kept, leaf->num_total_blocks());
  }
  manager.deallocate(request.get());
}

TEST_F(CacheTierManagerTest, RejectsAmbiguousHostAndStoreSlotsBeforeTransfer) {
  auto options = make_typed_cache_options();
  options.grouped_partitions(test::grouped_cache_partitions(
      /*block_size=*/128, /*window_size=*/128, {{4, true}, {4, true}}));
  for (const bool store : {false, true}) {
    SCOPED_TRACE(store);
    options.enable_host_offload(!store).enable_kvcache_store(store);
    EXPECT_DEATH(
        { KVCacheManager manager(options); },
        "partition-aware transfer protocols");
  }
}

TEST_F(CacheTierManagerTest, StoreKeysFollowWorkerSlotsAcrossPartitionLayouts) {
  auto options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  const std::vector<int32_t> tokens(16385, 91);
  KVCacheManager original(options);
  Sequence source = make_test_sequence(0, tokens);
  source.set_dp_rank(0);
  const auto probe =
      CacheTierTestPeer::host_connector(original).store_prefix_keys(
          source, /*base_tokens=*/0);
  const CachePartitionId window{"target", 44};
  const CachePartitionId fine{"target", 99};
  const CachePartitionId coarse{"target", 7};
  const std::vector<CacheComponent> components = {
      {CacheComponentRole::KEY, CacheScalarType::BFLOAT16, {0}}};
  options.grouped_partitions(
      {PagedCachePartition(coarse, 16384, true, components, 128),
       PagedCachePartition(window, 128, true, components, 1, 128),
       PagedCachePartition(fine, 512, true, components, 4)});
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
  test::StoreMetadata::attach(manager);
  auto request = make_test_request(tokens);
  manager.prefetch_from_storage(request, [](auto /*unused*/) {});
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  const auto& pages = workers->request().transfer_infos;
  auto& sequence = *request->sequences().front();
  const auto& state = sequence.host_kv_state();
  workers->finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  manager.scheduler_tasks()->run_ready();
  ASSERT_EQ(pages.size(), 34u);
  ASSERT_EQ(pages.size(), probe.keys.transfer_infos.size());
  for (size_t i = 0; i < pages.size(); ++i) {
    const auto& page = pages[i];
    const auto& expected = probe.keys.transfer_infos[i];
    EXPECT_EQ(page.block_type, expected.block_type);
    EXPECT_EQ(page.store_page, expected.store_page);
    EXPECT_EQ(make_store_object_key("prefix", page),
              make_store_object_key("prefix", expected));
  }
  // Check ownership as the same numeric block ID can occur in several pools.
  ASSERT_EQ(state.num_blocks(fine), 32u);
  ASSERT_EQ(state.num_blocks(coarse), 1u);
  ASSERT_EQ(state.num_blocks(window), 128u);
  EXPECT_TRUE(state.blocks(fine).back().manager()->partition_id() == fine);
  EXPECT_TRUE(state.blocks(coarse).front().manager()->partition_id() == coarse);
  EXPECT_TRUE(state.blocks(window).back().manager()->partition_id() == window);
  EXPECT_EQ(state.blocks(fine).back().id(), pages[31].dst_block_id);
  EXPECT_EQ(state.blocks(coarse).front().id(), pages[32].dst_block_id);
  EXPECT_EQ(state.blocks(window).back().id(), pages[33].dst_block_id);
  manager.deallocate(request.get());

  // A late lookup for the original layout must not reserve the new model's
  // pages.
  auto& connector = CacheTierTestPeer::host_connector(manager);
  Sequence replacement = make_test_sequence(1, tokens);
  replacement.set_dp_rank(0);
  EXPECT_EQ(connector.reserve_store_read(replacement, probe, probe.keys),
            nullptr);
  EXPECT_FALSE(replacement.host_kv_state().has_any_blocks());
}

TEST_F(CacheTierManagerTest, StoreSkipsAbsentWindowWhenReservingSparseTargets) {
  auto options = make_typed_cache_options();
  // Only the second unit has a window in Store. One Host slot is sufficient.
  options.enable_kvcache_store(true).host_num_blocks_by_type(
      {{BlockType::SWA, 2}, {BlockType::C4, 65}, {BlockType::C128, 3}});
  auto workers = std::make_shared<FakePrefetchCoordinator>(/*worker_count=*/1);
  KVCacheManager manager(
      options, /*dp_size=*/1, nullptr, std::nullopt, std::nullopt, workers);
  auto& metadata = test::StoreMetadata::attach(manager);
  constexpr size_t kPagesPerUnit = 32 + 1 + 1;  // C4, C128, then SWA.
  metadata.hits.assign(2 * kPagesPerUnit, 1);
  metadata.hits[kPagesPerUnit - 1] = 0;
  auto request = make_test_request(std::vector<int32_t>(32769, 81));
  auto& state = request->sequences().front()->host_kv_state();
  bool completed = false;
  manager.prefetch_from_storage(request, [&](auto) { completed = true; });
  manager.scheduler_tasks()->run_ready();
  ASSERT_NE(workers->result(), nullptr);
  const auto& plan = workers->request();
  ASSERT_EQ(plan.units.size(), 2u);
  ASSERT_EQ(plan.transfer_infos.back().block_type, BlockType::SWA);
  EXPECT_EQ(plan.transfer_infos.back().store_page, 255u);
  const auto reserved = state.blocks(BlockType::SWA);
  ASSERT_EQ(reserved.size(), 256u);
  EXPECT_FALSE(reserved[127].is_valid());
  EXPECT_EQ(reserved.back().id(), plan.transfer_infos.back().dst_block_id);
  ASSERT_EQ(
      workers->result()->record_batch_result(
          /*worker_index=*/0, /*gated_hits=*/{1, 1}, /*non_gated_hits=*/{0, 1}),
      PrefetchControl::STOP);
  workers->result()->mark_worker_ended(
      /*worker_index=*/0, /*worker_ok=*/true, /*worker_quiescent=*/true);
  manager.scheduler_tasks()->run_ready();
  ASSERT_TRUE(completed);
  EXPECT_EQ(state.kv_cache_tokens_num(), 32768u);
  EXPECT_EQ(state.num_cached_blocks(BlockType::SWA), 256u);
  EXPECT_EQ(count_valid_blocks(state.blocks(BlockType::SWA)), 1u);
  manager.deallocate(request.get());
}

TEST_F(CacheTierManagerTest, TypedLayoutSupportsStoragePrefetch) {
  KVCacheManager::Options options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  EXPECT_EQ(CacheTierTestPeer::host_leaves(pool).size(), 3u);
}

namespace {

enum class HostRestoreStrategy : uint8_t {
  DENSE,
  RECURRENT,
  GROUPED,
};

class CacheRestoreLifecycleTest
    : public CacheTierManagerTest,
      public ::testing::WithParamInterface<HostRestoreStrategy> {};

TEST_P(CacheRestoreLifecycleTest,
       CancelledRestoreRetiresBeforeReplacementPrefixBecomesReusable) {
  const HostRestoreStrategy strategy = GetParam();
  KVCacheManager::Options options;
  size_t restore_tokens = 256;
  switch (strategy) {
    case HostRestoreStrategy::DENSE:
      options = make_flat_kv_options();
      break;
    case HostRestoreStrategy::RECURRENT:
      options = make_flat_kv_linear_options();
      break;
    case HostRestoreStrategy::GROUPED:
      options = make_typed_cache_options();
      restore_tokens = 16384;
      break;
  }
  auto transfers = std::make_shared<RecordingHostRestoreCoordinator>(
      /*deferred=*/true);
  KVCacheManager pool(options,
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      transfers);
  auto* device = CacheTierTestPeer::device_composite(pool);
  const auto& host = CacheTierTestPeer::host_leaves(pool);
  std::unordered_map<BlockType, size_t> device_free;
  std::unordered_map<BlockType, size_t> host_free;
  const size_t reuse_tokens =
      strategy == HostRestoreStrategy::RECURRENT ? 384 : restore_tokens;
  const std::vector<int32_t> tokens(reuse_tokens + 1, 101);
  const std::vector<int32_t> host_tokens(restore_tokens + 1, 101);
  for (const auto& [type, entry] : device->leaf_entries()) {
    device_free.emplace(type, entry.leaf->num_free_blocks());
    host_free.emplace(type, host.at(type).leaf->num_free_blocks());
    seed_host_prefix(host.at(type).leaf, host_tokens);
  }
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  size_t completed_copies = 0;
  ScopeGuard finish_copies([&] {
    for (; completed_copies < transfers->dispatch_count(); ++completed_copies) {
      transfers->complete(/*success=*/true, completed_copies);
    }
    pool.scheduler_tasks()->run_ready();
  });
  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &sequence, tokens.size(), std::numeric_limits<size_t>::max()));
  ASSERT_FALSE(CacheTierTestPeer::pending_load_infos(pool).empty());
  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  ASSERT_EQ(transfers->dispatch_count(), 1u);
  std::unordered_map<BlockType, std::unordered_set<int32_t>>
      retired_destinations;
  for (const auto& info : transfers->dispatched_infos()) {
    retired_destinations[info.block_type].insert(info.dst_block_id);
  }
  ASSERT_EQ(retired_destinations.size(), device->leaf_entries().size());
  pool.deallocate_without_cache(&sequence);
  EXPECT_FALSE(sequence.has_any_blocks());
  EXPECT_TRUE(pool.has_pending_async_block_release());
  for (const auto& [type, entry] : device->leaf_entries()) {
    SCOPED_TRACE(static_cast<int32_t>(type));
    EXPECT_GT(entry.leaf->num_used_blocks(), 0u);
    EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
  }

  ASSERT_TRUE(allocate_with_host_cache_budget(
      &pool, &sequence, tokens.size(), std::numeric_limits<size_t>::max()));
  CacheTierTestPeer::dispatch_pending_h2d(pool, sequence);
  ASSERT_EQ(transfers->dispatch_count(), 2u);
  for (const auto& info : transfers->dispatched_infos()) {
    SCOPED_TRACE(static_cast<int32_t>(info.block_type));
    EXPECT_FALSE(
        retired_destinations.at(info.block_type).contains(info.dst_block_id));
  }
  transfers->complete(/*success=*/true, /*copy_index=*/0);
  ++completed_copies;
  pool.scheduler_tasks()->run_ready();
  pool.publish_prefix(&sequence);
  for (const auto& [type, entry] : device->leaf_entries()) {
    SCOPED_TRACE(static_cast<int32_t>(type));
    EXPECT_EQ(entry.leaf->num_blocks_in_prefix_cache(), 0u);
  }

  transfers->complete(/*success=*/true, /*copy_index=*/1);
  ++completed_copies;
  pool.scheduler_tasks()->run_ready();
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), restore_tokens);
  EXPECT_FALSE(pool.has_pending_async_block_release());
  if (strategy == HostRestoreStrategy::RECURRENT) {
    // A restored state remains writable. Forward must reach a new checkpoint
    // before the next growth can publish a reusable recurrent prefix.
    sequence.kv_state().set_kv_cache_tokens_num(reuse_tokens);
    ASSERT_TRUE(device->allocate_sequence(&sequence, tokens.size()));
  }
  Sequence reused = make_test_sequence(/*index=*/1, tokens);
  pool.allocate_shared(&reused);
  EXPECT_EQ(reused.kv_state().kv_cache_tokens_num(), reuse_tokens);
  EXPECT_TRUE(CacheTierTestPeer::pending_load_infos(pool).empty());
  for (const auto& [type, entry] : device->leaf_entries()) {
    SCOPED_TRACE(static_cast<int32_t>(type));
    const Slice<Block> blocks = reused.kv_state().blocks(type);
    EXPECT_GT(count_valid_blocks(blocks), 0u);
    for (const Block& block : blocks) {
      if (!block.is_valid()) {
        continue;
      }
      EXPECT_FALSE(retired_destinations.at(type).contains(block.id()));
    }
  }
  pool.deallocate_without_cache(&reused);
  pool.deallocate_without_cache(&sequence);
  for (const auto& [type, entry] : device->leaf_entries()) {
    SCOPED_TRACE(static_cast<int32_t>(type));
    EXPECT_EQ(entry.leaf->num_used_blocks(), 0u);
    EXPECT_EQ(host.at(type).leaf->num_used_blocks(), 0u);
    entry.leaf->evict_prefix_cache(entry.leaf->num_blocks_in_prefix_cache());
    host.at(type).leaf->evict_prefix_cache(
        host.at(type).leaf->num_blocks_in_prefix_cache());
    EXPECT_EQ(entry.leaf->num_free_blocks(), device_free.at(type));
    EXPECT_EQ(host.at(type).leaf->num_free_blocks(), host_free.at(type));
  }
}

INSTANTIATE_TEST_SUITE_P(SupportedStrategies,
                         CacheRestoreLifecycleTest,
                         ::testing::Values(HostRestoreStrategy::DENSE,
                                           HostRestoreStrategy::RECURRENT,
                                           HostRestoreStrategy::GROUPED),
                         [](const auto& info) {
                           switch (info.param) {
                             case HostRestoreStrategy::DENSE:
                               return "Dense";
                             case HostRestoreStrategy::RECURRENT:
                               return "Recurrent";
                             case HostRestoreStrategy::GROUPED:
                               return "Grouped";
                           }
                           return "";
                         });

}  // namespace

TEST_F(CacheTierManagerTest, FlatKvLinearLayoutBuildsKvAndLinearHostLeaves) {
  KVCacheManager pool(make_flat_kv_linear_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  const auto& per_type = CacheTierTestPeer::host_leaves(pool);
  ASSERT_EQ(per_type.size(), 2u);
  ASSERT_TRUE(per_type.count(BlockType::KV) == 1);
  ASSERT_TRUE(per_type.count(BlockType::LINEAR) == 1);
  EXPECT_EQ(per_type.at(BlockType::LINEAR).leaf->block_size(), 128u);
  EXPECT_TRUE(per_type.at(BlockType::LINEAR).supports_prefix_cache);
  EXPECT_TRUE(per_type.at(BlockType::KV).supports_prefix_cache);
}

TEST_F(CacheTierManagerTest,
       LinearOffloadUsesCheckpointOrdinalAndImmutableHash) {
  KVCacheManager pool(make_flat_kv_linear_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(384, 41);
  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/128));
  sequence.kv_state().set_kv_cache_tokens_num(128);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/256));
  const auto first_pairs = CacheTierTestPeer::take_offload_pairs(pool);
  ASSERT_FALSE(first_pairs.empty());
  const int32_t next_host_destination_id =
      sequence.host_kv_state().blocks(BlockType::LINEAR)[1].id();
  sequence.kv_state().set_kv_cache_tokens_num(256);
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/384));

  const Slice<Block> hbm_linear = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(hbm_linear.size(), 2u);
  ASSERT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR), 2u);
  ASSERT_GE(sequence.linear_state_hashes().size(), 2u);
  EXPECT_EQ(XXH3Key(hbm_linear.front().get_immutable_hash_value()),
            XXH3Key(sequence.linear_state_hashes()[1]));

  const std::vector<HostPrefixWrite> pairs =
      CacheTierTestPeer::take_offload_pairs(pool);
  const auto linear_it =
      std::find_if(pairs.begin(), pairs.end(), [](const HostPrefixWrite& pair) {
        return pair.dst.manager()->cache_retention() ==
               CacheRetention::RECURRENT;
      });
  ASSERT_NE(linear_it, pairs.end());
  EXPECT_EQ(linear_it->src.id(), hbm_linear.front().id());
  EXPECT_EQ(linear_it->dst.id(), next_host_destination_id);
  EXPECT_EQ(XXH3Key(linear_it->dst.get_immutable_hash_value()),
            XXH3Key(hbm_linear.front().get_immutable_hash_value()));
  EXPECT_NE(linear_it->src.id(), hbm_linear.back().id());

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest, SparseHostCheckpointReplacesOlderDeviceState) {
  KVCacheManager pool(make_flat_kv_linear_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(385, 41);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);

  Sequence probe = make_test_sequence(/*index=*/0, tokens);
  probe.update_linear_state_hashes(/*chunk_stride=*/128);
  ASSERT_EQ(probe.linear_state_hashes().size(), 3u);
  BlockManager* host_linear = host.at(BlockType::LINEAR).leaf;
  {
    std::vector<Block> block = host_linear->allocate(1);
    ASSERT_EQ(block.size(), 1u);
    block[0].set_hash_value(probe.linear_state_hashes()[2].data);
    host_linear->cache(block);
    host_linear->deallocate(block);
  }
  auto* device = CacheTierTestPeer::device_composite(pool);
  seed_host_prefix(device->leaf_of(BlockType::KV),
                   std::vector<int32_t>(tokens.begin(), tokens.begin() + 129));
  BlockManager* device_linear = device->leaf_of(BlockType::LINEAR);
  int32_t old_state_id = -1;
  {
    std::vector<Block> blocks = device_linear->allocate(1);
    ASSERT_EQ(blocks.size(), 1u);
    old_state_id = blocks[0].id();
    blocks[0].set_hash_value(probe.linear_state_hashes()[0].data);
    device_linear->cache(blocks);
    device_linear->deallocate(blocks);
  }

  Sequence sequence = make_test_sequence(/*index=*/1, tokens);
  pool.allocate_shared(&sequence);
  const Slice<Block> host_linear_blocks =
      sequence.host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(host_linear_blocks.size(), 3u);
  EXPECT_FALSE(host_linear_blocks[0].is_valid());
  EXPECT_FALSE(host_linear_blocks[1].is_valid());
  EXPECT_TRUE(host_linear_blocks[2].is_valid());
  const int32_t host_state_id = host_linear_blocks[2].id();
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 128u);
  const HostCacheRestorePoint limited =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/15);
  EXPECT_EQ(limited.restore_target_tokens, 128u);
  EXPECT_EQ(limited.copy_units, 0u);
  EXPECT_EQ(sequence.get_linear_state_slot_id(), old_state_id);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/16);
  ASSERT_EQ(selected.restore_target_tokens, 384u);
  pool.trim_host_cache(&sequence, selected);
  ASSERT_TRUE(pool.allocate(&sequence, tokens.size()));
  const Slice<Block> restored = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(restored.size(), 1u);
  EXPECT_NE(restored[0].id(), old_state_id);
  const auto transfers = CacheTierTestPeer::pending_load_infos(pool);
  const auto linear = std::find_if(
      transfers.begin(), transfers.end(), [](const BlockTransferInfo& info) {
        return info.block_type == BlockType::LINEAR;
      });
  ASSERT_NE(linear, transfers.end());
  EXPECT_EQ(linear->src_block_id, host_state_id);
  EXPECT_EQ(linear->dst_block_id, restored[0].id());
  std::vector<Block> cached = device_linear->allocate_shared(
      tokens, {}, MMData(), probe.linear_state_hashes());
  ASSERT_EQ(cached.size(), 1u);
  EXPECT_EQ(cached[0].id(), old_state_id);
  device_linear->deallocate(cached);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       LinearRestoreBudgetAlignsToExactCheckpointBoundary) {
  KVCacheManager pool(make_flat_kv_linear_options(),
                      /*dp_size=*/1,
                      /*page_allocator=*/nullptr,
                      std::nullopt,
                      std::nullopt,
                      /*transfer_coordinator=*/nullptr);
  std::vector<int32_t> tokens(385, 41);
  auto& host = CacheTierTestPeer::host_leaves(pool);
  seed_host_prefix(host.at(BlockType::KV).leaf, tokens);
  seed_host_prefix(host.at(BlockType::LINEAR).leaf, tokens);

  Sequence sequence = make_test_sequence(/*index=*/0, tokens);
  pool.allocate_shared(&sequence);
  const HostCacheRestorePoint selected =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/1);
  EXPECT_EQ(selected.restore_target_tokens, 0u);
  EXPECT_EQ(selected.copy_units, 0u);

  const HostCacheRestorePoint below_checkpoint =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/23);
  EXPECT_EQ(below_checkpoint.restore_target_tokens, 0u);
  EXPECT_EQ(below_checkpoint.copy_units, 0u);
  const HostCacheRestorePoint at_checkpoint =
      pool.select_host_cache_restore(&sequence, /*max_copy_units=*/24);
  EXPECT_EQ(at_checkpoint.restore_target_tokens, 384u);
  EXPECT_EQ(at_checkpoint.copy_units, 24u);

  pool.deallocate(&sequence);
}

TEST_F(CacheTierManagerTest,
       GlobalReadUsesOneSlotForTheDeepestLinearCheckpoint) {
  KVCacheManager::Options options = make_flat_kv_options();
  options.enable_linear_state(true)
      .linear_state_chunk_stride(128)
      .linear_state_num_slots(64)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 2}})
      .enable_kvcache_store(true);

  // One usable Host checkpoint slot. The last case loses the selected
  // checkpoint between lookup and Get.
  for (const auto [deepest, get_hit] :
       {std::pair{4u, true}, {3u, true}, {0u, false}, {4u, false}}) {
    SCOPED_TRACE(::testing::Message() << deepest << ", Get hit=" << get_hit);
    auto engine = std::make_shared<FakePrefetchCoordinator>(
        /*worker_count=*/1, /*timeout_ms=*/-1, /*batch_size=*/4);
    KVCacheManager pool(options,
                        /*dp_size=*/1,
                        /*page_allocator=*/nullptr,
                        std::nullopt,
                        std::nullopt,
                        engine);
    auto& metadata = test::StoreMetadata::attach(pool);
    metadata.hits.assign(8, 1);
    for (size_t i = deepest; i < 4; ++i) {
      metadata.hits[2 * i + 1] = 0;
    }
    auto request = make_test_request(std::vector<int32_t>(513, 97));
    Sequence* sequence = request->sequences().front().get();
    bool completed = false;
    pool.prefetch_from_storage(
        request, [&](std::shared_ptr<Request>) { completed = true; });
    pool.scheduler_tasks()->run_ready();
    int32_t destination = -1;
    if (deepest != 0) {
      ASSERT_NE(engine->result(), nullptr);
      const auto& plan = engine->request();
      ASSERT_EQ(plan.units.size(), deepest);
      ASSERT_EQ(plan.transfer_infos.size(), deepest + 1);
      for (size_t i = 0; i < deepest; ++i) {
        EXPECT_EQ(plan.transfer_infos[i].block_type, BlockType::KV);
      }
      const auto& checkpoint = plan.transfer_infos.back();
      EXPECT_EQ(checkpoint.block_type, BlockType::LINEAR);
      EXPECT_EQ(std::memcmp(checkpoint.hash_key,
                            sequence->linear_state_hashes()[deepest - 1].data,
                            XXH3_128BITS_HASH_VALUE_LEN),
                0);
      destination = checkpoint.dst_block_id;
      EXPECT_GE(destination, 0);
      const std::vector<uint8_t> kv(4, 1);
      std::vector<uint8_t> linear(4, 0);
      linear[deepest - 1] = get_hit;
      ASSERT_EQ(engine->result()->record_batch_result(0, kv, linear),
                PrefetchControl::STOP);
      engine->result()->mark_worker_ended(0, true, true);
    } else {
      EXPECT_EQ(engine->result(), nullptr);
    }
    pool.scheduler_tasks()->run_ready();
    ASSERT_TRUE(completed);
    const size_t restored = get_hit ? deepest : 0;
    EXPECT_EQ(sequence->kv_cache_tokens_num(), restored * 128);
    const auto slots = sequence->host_kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(slots.size(), restored);
    if (restored != 0) {
      EXPECT_EQ(slots[restored - 1].id(), destination);
      for (size_t i = 0; i + 1 < restored; ++i) {
        EXPECT_FALSE(slots[i].is_valid());
      }
    }
    pool.deallocate(sequence);
  }
}

}  // namespace xllm
