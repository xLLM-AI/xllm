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

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "core/kv_cache/connector/kv_connector.h"
#include "core/kv_cache/layout/cache_capacity_snapshot.h"
#include "core/kv_cache/layout/cache_growth_requirements.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/transfer/pd_cache_transfer.h"
#include "framework/batch/batch_group.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"

namespace xllm {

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

// Request-cache coordination. Implementations own DP selection and translate
// framework sequence operations into partition allocation and cache transfers.
class KVCacheManager {
 public:
  using KVCacheReservation = std::pair<Sequence*, size_t>;

  using PrefetchDoneCallback = std::function<void(std::shared_ptr<Request>)>;
  using PrefetchCompletionCallback = std::function<void()>;

  virtual ~KVCacheManager() = default;

  virtual bool allocate(Sequence* sequence) = 0;
  virtual bool allocate(std::vector<Sequence*>& sequences) = 0;
  virtual bool allocate(Sequence* sequence, size_t num_tokens) = 0;
  // TOTAL_CAPACITY checks one request for a proven permanent bound. Live checks
  // judge the full targets selected in this scheduling round, across requests,
  // and return CAN_ATTEMPT or WAIT_FOR_CAPACITY. They never reserve resources,
  // bind DP ranks, match prefixes or guarantee a successful allocation.
  virtual CacheCapacityStatus check_cache_capacity(
      const std::vector<KVCacheReservation>& /*reservations*/,
      CacheCapacityCheck /*check*/) const {
    return CacheCapacityStatus::CAN_ATTEMPT;
  }
  virtual bool try_allocate(Sequence* sequence) = 0;

  // PD admission reserves destinations without certifying their KV contents.
  virtual bool reserve_pd_receive(Sequence* sequence) = 0;
  bool complete_pd_receive(
      Sequence* sequence,
      const std::shared_ptr<PDCacheTransfer>& expected_operation) {
    if (sequence->kv_state().pd_transfer() != expected_operation ||
        !expected_operation || !expected_operation->receiving() ||
        !expected_operation->complete()) {
      return false;
    }
    sequence->kv_state().set_kv_cache_tokens_num(
        expected_operation->target_tokens());
    sequence->kv_state().clear_pd_transfer();
    return true;
  }

  // Profiling grows device resources without scheduling Host restoration.
  virtual bool allocate_for_profiling(Sequence* sequence, size_t num_tokens) {
    return allocate(sequence, num_tokens);
  }
  // Discard resources without publishing their contents as reusable prefixes.
  virtual void deallocate_without_cache(Sequence* sequence) = 0;
  // A permanent PD rejection requires a proven bound for the active layout.
  virtual bool exceeds_decode_capacity(Sequence* sequence) const {
    return false;
  }
  virtual bool uses_virtual_memory() const { return false; }
  virtual const std::string& model_id() const = 0;

  virtual void transfer_blocks(BatchGroup& batches) {
    if (auto* transfers = connector()) {
      transfers->submit_for_batch(batches);
      transfers->submit_pending();
    }
  }
  virtual void transfer_blocks() {
    if (auto* transfers = connector()) {
      transfers->submit_pending();
    }
  }

  // Managers without storage prefetch admit directly to the ready queue.
  virtual bool has_storage_prefetch() const { return false; }

  virtual void prefetch_from_storage(std::shared_ptr<Request> request,
                                     PrefetchDoneCallback done) {
    done(std::move(request));
  }

  // Notify the scheduler when an asynchronous prefetch completion is ready
  // to be drained on the scheduler thread.
  virtual void set_prefetch_completion_callback(
      PrefetchCompletionCallback callback) {
    if (auto* transfers = connector()) {
      transfers->set_completion_callback(std::move(callback));
    }
  }

  // Apply completed prefetches on the scheduler thread before cache admission.
  virtual void drain_prefetch_completions() {
    if (auto* transfers = connector()) {
      transfers->drain_completions();
    }
  }

  // Stop Store reads and retire their callbacks before the admission owner
  // goes away. Waiting is restricted to shutdown, never a scheduling tick.
  virtual void shutdown_storage_prefetch() {}

  virtual void deallocate(Request* request) = 0;
  virtual void deallocate(std::vector<Sequence*>& sequences) = 0;
  virtual void deallocate(Sequence* sequence) = 0;

  // One scheduler owns this manager's ordered worker queues. Planning opens a
  // rank-local scope; binding transfers its cancellation/completion ownership.
  virtual void begin_prefix_batch() {}
  // Scheduler-only: an unrelated admission/RPC must not inherit this scope.
  virtual void prepare_prefix_consumer(Sequence* /*sequence*/) {}
  virtual void bind_prefix_batch(BatchGroup& /*batches*/) {}

  virtual void allocate_shared(Sequence* sequence) = 0;
  // Whether shared matching is needed before sizing the next prefill chunk.
  virtual bool needs_shared_reprobe(Sequence* sequence) const {
    return sequence->kv_state().num_blocks(BlockType::KV) == 0;
  }
  virtual bool supports_host_cache_restore() const { return false; }
  virtual bool has_pending_async_block_release() const {
    auto* transfers = connector();
    return transfers && transfers->has_pending();
  }
  virtual HostCacheRestorePoint select_host_cache_restore(
      Sequence* sequence,
      size_t max_copy_units,
      const PrefillRestoreSources* /*sources*/ = nullptr) {
    const size_t units = sequence->host_cache_copy_units();
    if (units && units <= max_copy_units) {
      return {sequence->kv_cache_tokens_num(), units};
    }
    return HostCacheRestorePoint{
        /*restore_target_tokens=*/sequence->kv_state().kv_cache_tokens_num(),
        /*copy_units=*/0};
  }
  virtual HostCacheRestorePoint estimate_host_cache_restore(
      Sequence* sequence,
      PrefillRestoreEstimate& estimate) {
    return select_host_cache_restore(sequence,
                                     std::numeric_limits<size_t>::max());
  }
  virtual void trim_host_cache(Sequence* sequence,
                               const HostCacheRestorePoint& selected_restore) {
    sequence->set_host_cache_restore(selected_restore.restore_target_tokens,
                                     selected_restore.copy_units);
  }
  // Publish reusable full prefix blocks from the sequence's completed KV.
  virtual void publish_prefix(Sequence* sequence) = 0;
  // Publish only the full blocks covered by the first `num_tokens` tokens. Used
  // by in-batch prefix cache to publish admitted prefill blocks before they are
  // deallocated, so later requests in the same batch can share them.
  virtual void publish_prefix(Sequence* sequence, size_t num_tokens) = 0;

  // Device-cache observations. Callers select a rank explicitly; queries do
  // not select DP, bind partitions, match prefixes, evict, or reserve
  // resources. Unknown implementations return no snapshot rather than a
  // synthetic bound.
  virtual std::optional<CacheGrowthRequirements> cache_growth_requirements(
      const Sequence& /*sequence*/,
      size_t /*num_tokens*/,
      int32_t /*dp_rank*/) const {
    return std::nullopt;
  }
  virtual std::optional<CacheCapacitySnapshot> capacity_snapshot(
      int32_t /*dp_rank*/) const {
    return std::nullopt;
  }

  virtual uint32_t num_blocks() const = 0;
  // Scheduler counters use the same resource units as free/used capacity.
  // Separate state pools do not consume token-KV capacity; a shared arena
  // overrides the cost for each resource it stores.
  virtual size_t block_resource_units(BlockType type, size_t count) const {
    return type == BlockType::KV ? count : 0;
  }
  size_t sequence_resource_units(size_t num_tokens) const {
    const size_t tokens_per_block = block_size();
    const size_t full_blocks =
        num_tokens / tokens_per_block + (num_tokens % tokens_per_block != 0);
    return block_resource_units(BlockType::KV, full_blocks) +
           block_resource_units(BlockType::LINEAR, 1);
  }
  // Advisory total capacity, including held blocks. Elastic caches may return
  // a stale physical-budget snapshot; a low value alone cannot prove that an
  // otherwise idle request will fail allocation. num_blocks() is the configured
  // limit, while allocate() validates the current backing capacity.
  virtual size_t admission_capacity(int32_t /*dp_rank*/) const {
    return num_blocks();
  }
  virtual int32_t block_size() const = 0;
  virtual std::vector<size_t> num_blocks_in_prefix_cache() const = 0;
  virtual std::vector<size_t> num_free_blocks() const = 0;
  virtual std::vector<size_t> num_used_blocks() const = 0;
  virtual double kv_cache_utilization() const = 0;
  // Metrics average ranks; admission uses the least-utilized eligible rank.
  virtual float average_cache_utilization() const {
    return static_cast<float>(kv_cache_utilization());
  }

  // Predict which DP rank a fresh sequence would be assigned to during
  // allocation. Uses the same effective-headroom metric and round-robin
  // tie-break as the real allocation path so callers can perform accurate
  // per-rank admission checks before allocation happens.
  // Returns 0 for single-rank or non-pool managers.
  virtual int32_t select_dp_rank() const { return 0; }

  // Reserve VirtualMemory padding blocks after KV tensors are created.
  virtual void reserve_virtual_memory_padding_blocks() {}

 protected:
  KVCacheManager() = default;
  virtual KVConnector* connector() const { return nullptr; }

 private:
  DISALLOW_COPY_AND_ASSIGN(KVCacheManager);
};

}  // namespace xllm
