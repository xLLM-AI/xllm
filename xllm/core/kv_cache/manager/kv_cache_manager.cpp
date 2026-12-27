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

#include "core/kv_cache/manager/kv_cache_manager.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <unordered_set>
#include <utility>

#include "core/common/scheduler_task_queue.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/connector/global_kv_connector.h"
#include "core/kv_cache/connector/hierarchy_cache_connector.h"
#include "core/kv_cache/connector/host_kv_connector.h"
#include "core/kv_cache/connector/prefill_restore_batch.h"
#include "core/kv_cache/events/kv_cache_event_publisher.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"
#include "framework/model/model_params.h"
#include "util/utils.h"

namespace xllm {

namespace {

size_t saturated_add(size_t lhs, size_t rhs) {
  return rhs > std::numeric_limits<size_t>::max() - lhs
             ? std::numeric_limits<size_t>::max()
             : lhs + rhs;
}

size_t saturated_multiply(size_t lhs, size_t rhs) {
  if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
    return std::numeric_limits<size_t>::max();
  }
  return lhs * rhs;
}

// Round only after all rows on this rank have been combined. Cache-only
// handles are already part of mapped_blocks and can be reclaimed in place.
size_t additional_physical_pages(const CacheVirtualPageCapacity& pages,
                                 size_t peak_blocks) {
  if (peak_blocks == 0) {
    return 0;
  }
  const size_t required =
      saturated_add(peak_blocks, pages.pending_padding_blocks);
  if (required <= pages.mapped_blocks) {
    return 0;
  }
  const size_t missing = required - pages.mapped_blocks;
  const size_t virtual_pages = missing / pages.blocks_per_virtual_page +
                               (missing % pages.blocks_per_virtual_page != 0);
  return saturated_multiply(
      virtual_pages - std::min(virtual_pages, pages.reserved_virtual_pages),
      pages.physical_pages_per_virtual_page);
}

class RankCacheBudget final {
 public:
  explicit RankCacheBudget(CacheCapacitySnapshot snapshot)
      : snapshot_(std::move(snapshot)), growth_(snapshot_.partitions.size()) {}

  bool add(const Sequence& sequence,
           const CachePartitionGrowthRequirements& row,
           size_t additional_blocks,
           bool deduplicate_held) {
    const auto& partitions = snapshot_.partitions;
    const auto capacity = std::ranges::find(
        partitions, row.partition_id, &CachePartitionCapacity::partition_id);
    if (capacity == partitions.end()) {
      return false;
    }
    auto& growth = growth_[std::distance(partitions.begin(), capacity)];
    growth.additional = saturated_add(growth.additional, additional_blocks);
    size_t held = row.current.resident_blocks;
    // Usage is sampled once per pool. Only decode protection needs to
    // distinguish blocks held by these rows from other active handles.
    if (deduplicate_held && held && row.retention != CacheRetention::WINDOW) {
      for (const auto& block : sequence.kv_state().blocks(row.partition_id)) {
        if (block.is_shared() && !growth.shared_ids.insert(block.id()).second) {
          --held;
        }
      }
    }
    growth.held = saturated_add(growth.held, held);
    return true;
  }

  bool fits(bool protect_decode) const {
    size_t shared_growth = 0;
    size_t shared_held = 0;
    size_t physical_pages = 0;
    size_t available_pages = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < growth_.size(); ++i) {
      const auto& partition = snapshot_.partitions[i];
      const auto& blocks = partition.blocks;
      const auto& growth = growth_[i];
      const size_t peak = peak_usage(
          blocks.used_blocks,
          growth.held,
          growth.additional,
          protect_decode && partition.retention != CacheRetention::WINDOW);
      if (peak > blocks.admission_blocks) {
        return false;
      }
      if (partition.shared_units_per_block) {
        const size_t units = *partition.shared_units_per_block;
        shared_growth = saturated_add(
            shared_growth, saturated_multiply(growth.additional, units));
        shared_held =
            saturated_add(shared_held, saturated_multiply(growth.held, units));
      }
      if (snapshot_.history_pages &&
          partition.retention == CacheRetention::HISTORY) {
        // Charge each tensor once for the rank's combined peak. This assumes
        // compact placement, including reclaimable prefixes. Actual reservation
        // rechecks the byte ranges of the selected IDs before state commit.
        const auto& history = *snapshot_.history_pages;
        available_pages = history.total_pages;
        physical_pages = saturated_add(
            physical_pages,
            history.layout->history_pages(
                partition.partition_id.ordinal, peak, history.page_size));
      }
      if (blocks.virtual_pages) {
        const auto& pages = *blocks.virtual_pages;
        // Each leaf samples the same rank budget. Use the tightest sample.
        available_pages =
            std::min(available_pages, pages.available_physical_pages);
        physical_pages = saturated_add(physical_pages,
                                       additional_physical_pages(pages, peak));
      }
    }
    if (physical_pages > available_pages) {
      return false;
    }
    const auto& pool = snapshot_.shared_pool;
    return !pool || peak_usage(pool->used_units,
                               shared_held,
                               shared_growth,
                               protect_decode) <= pool->total_units;
  }

 private:
  struct PartitionGrowth {
    size_t additional = 0;
    size_t held = 0;
    std::unordered_set<int32_t> shared_ids;
  };

  static size_t peak_usage(size_t used,
                           size_t held,
                           size_t additional,
                           bool protect_decode) {
    const size_t other = used - std::min(used, held);
    return saturated_add(saturated_add(used, additional),
                         protect_decode ? other / 10 : 0);
  }

  CacheCapacitySnapshot snapshot_;
  std::vector<PartitionGrowth> growth_;
};

size_t total_admission_blocks(const BlockManager& manager) {
  size_t total_blocks = manager.num_total_blocks();
  if (manager.block_type() == BlockType::KV &&
      manager.options().enable_vmm_kvcache() && total_blocks > 0) {
    // VMM includes the padding block in its configured total. Ordinary
    // BlockManagerImpl leaves already exclude that block.
    --total_blocks;
  }
  return total_blocks;
}

}  // namespace

KVCacheManager::KVCacheManager(
    const Options& options,
    int32_t dp_size,
    VmmKVPageAllocator* page_allocator,
    const std::optional<PagedCachePartition>& paged_partition,
    const std::optional<RecurrentCachePartition>& recurrent_partition,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : page_allocator_(page_allocator),
      options_(options),
      scheduler_tasks_(std::make_shared<SchedulerTaskQueue>()) {
  CHECK(dp_size > 0) << "dp_size must be greater than 0";
  if (paged_partition || recurrent_partition) {
    CHECK(options_.grouped_partitions().empty());
  }
  if (paged_partition) {
    // The manager construction adapter is the only partition-to-legacy-options
    // bridge. Remove it when all leaf constructors accept their own cache
    // descriptions.
    options_.block_size(paged_partition->token_stride())
        .enable_prefix_cache(paged_partition->enable_prefix_cache())
        .model_id(paged_partition->id().model_id);
  }
  if (recurrent_partition) {
    CHECK_EQ(recurrent_partition->enable_prefix_cache(),
             options_.enable_prefix_cache() && !options_.instance_is_decode());
    if (paged_partition.has_value()) {
      CHECK_EQ(recurrent_partition->id().model_id,
               paged_partition->id().model_id);
    }
    options_.enable_linear_state(true)
        .linear_state_chunk_stride(recurrent_partition->checkpoint_stride())
        .model_id(recurrent_partition->id().model_id);
  }
  const std::string& model_id = options_.model_id();
  const size_t num_lookahead_tokens = options_.num_lookahead_tokens();
  const std::string& event_config = options_.kv_events_config();
  if (!event_config.empty() || options_.event_journal()) {
    // Prefill publishes the same computed prefix and confirmed Host copies as
    // a colocated engine. Decode reserves blocks before remote KV arrives, so
    // its residency needs a separate observer at PD transfer completion.
    CHECK(!options_.enable_disagg_pd() || !options_.instance_is_decode())
        << "KV events in disaggregated PD require a PREFILL instance";
    CHECK(options_.enable_prefix_cache() && !options_.enable_vmm_kvcache() &&
          !options_.enable_linear_state() &&
          options_.grouped_partitions().empty() && num_lookahead_tokens == 0 &&
          !options_.enable_kvcache_store())
        << "KV events require a flat prefix cache with zero lookahead and "
           "no virtual memory or external KV store";
    if (!event_config.empty()) {
      options_.event_journal(KVCacheEventJournal::get_instance());
      event_publisher_ = std::make_unique<KVCacheEventPublisher>(
          options_.event_journal(),
          nlohmann::json::parse(event_config),
          model_id,
          dp_size);
    }
  }

  const uint32_t num_speculative_tokens = options_.num_speculative_tokens();
  BlockManager::Options block_options;
  block_options.num_blocks(options_.num_blocks())
      .event_journal(options_.event_journal())
      .block_size(options_.block_size())
      .partition_id(paged_partition.has_value()
                        ? std::optional(paged_partition->id())
                        : std::nullopt)
      .linear_partition_id(recurrent_partition.has_value()
                               ? std::optional(recurrent_partition->id())
                               : std::nullopt)
      .enable_prefix_cache(options_.enable_prefix_cache())
      .cache_tables(options_.cache_tables())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .enable_host_offload(options_.enable_host_offload())
      .swa_blocks_per_seq(options_.swa_blocks_per_seq())
      .swa_num_blocks(options_.swa_num_blocks())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .grouped_partitions(options_.grouped_partitions())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .num_lookahead_tokens(num_lookahead_tokens)
      .enable_vmm_kvcache(options_.enable_vmm_kvcache())
      .enable_shared_kv_cache(options_.enable_shared_kv_cache())
      .shared_linear_state_slots(options_.shared_linear_state_slots())
      .shared_layout(options_.shared_layout())
      .virtual_block_bytes(options_.virtual_block_bytes())
      .model_id(model_id)
      .enable_linear_state(options_.enable_linear_state())
      .linear_state_num_slots(options_.linear_state_num_slots())
      .linear_state_chunk_stride(options_.linear_state_chunk_stride())
      .num_speculative_tokens(num_speculative_tokens)
      .instance_is_decode(options_.instance_is_decode());

  device_blocks_ = std::make_unique<MultiDPGroupBlockManager>(
      dp_size,
      std::move(block_options),
      options_.num_embedding_blocks(),
      page_allocator);
  if (options_.enable_host_offload()) {
    auto host = std::make_unique<HostKVConnector>(
        *scheduler_tasks_, *device_blocks_, options_, transfer_coordinator);
    std::unique_ptr<GlobalKVConnector> global;
    if (options_.enable_kvcache_store() && options_.enable_prefix_cache()) {
      global = std::make_unique<GlobalKVConnector>(
          *scheduler_tasks_, std::move(transfer_coordinator));
    }
    hierarchy_connector_ = std::make_unique<HierarchyCacheConnector>(
        *scheduler_tasks_, std::move(host), std::move(global));
  }
}

KVCacheManager::~KVCacheManager() = default;

void KVCacheManager::transfer_blocks(BatchGroup& batches) {
  if (hierarchy_connector_) {
    hierarchy_connector_->bind_batch(&batches);
  }
}
void KVCacheManager::transfer_blocks() {
  if (hierarchy_connector_) {
    hierarchy_connector_->bind_batch(nullptr);
  }
}
bool KVCacheManager::submit_decode_restore(Sequence* sequence) {
  return hierarchy_connector_ &&
         hierarchy_connector_->submit_restore(*sequence);
}

bool KVCacheManager::has_pending_async_block_release() const {
  // A Global Put pins only Host memory. Device admission can proceed.
  return hierarchy_connector_ &&
         hierarchy_connector_->has_pending_hbm_release();
}

int32_t KVCacheManager::select_dp_rank() const {
  return device_blocks_->select_rank();
}

void KVCacheManager::deallocate(Request* request) {
  DCHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    deallocate(sequence.get());
  }
}

void KVCacheManager::deallocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    deallocate(sequence);
  }
}

void KVCacheManager::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  const auto& operation = sequence->kv_state().pd_transfer();
  if (operation && operation->receiving()) {
    sequence->reset();
    return;
  }
  int32_t dp_rank = device_blocks_->assign_rank(sequence);
  if (hierarchy_connector_) {
    hierarchy_connector_->release_sequence(sequence, [&] {
      device_blocks_->at(dp_rank).publish_prefix(sequence);
    });
    sequence->reset();
    return;
  }
  // The composite publishes the final prefix before resetting the sequence.
  device_blocks_->at(dp_rank).deallocate_for_sequence(sequence);
}

bool KVCacheManager::allocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  return allocate(sequence, sequence->num_tokens());
}

bool KVCacheManager::allocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    DCHECK(sequence != nullptr);
    if (!allocate(sequence, sequence->num_tokens())) {
      // should we guarantee the atomicity of the allocation? all or nothing?
      return false;
    }
  }
  return true;
}

bool KVCacheManager::allocate(Sequence* sequence, size_t num_tokens) {
  CHECK(sequence != nullptr);
  if (!hierarchy_connector_) {
    return allocate_device(sequence, num_tokens);
  }
  const int32_t dp_rank = device_blocks_->assign_rank(sequence);
  allocate_shared(sequence);
  const size_t restore_tokens = sequence->kv_cache_tokens_num();
  KVCacheState& device_state = sequence->kv_state();
  CHECK_LE(device_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, num_tokens);
  const std::map<BlockType, size_t> previous_cached_blocks =
      device_state.num_cached_blocks();
  const bool cache_prefix =
      !hierarchy_connector_->is_restoring(sequence) &&
      restore_tokens == device_state.kv_cache_tokens_num();
  auto* batch = restore_tokens > device_state.kv_cache_tokens_num()
                    ? restore_batch_for(*sequence)
                    : nullptr;
  auto& device = device_blocks_->at(dp_rank);
  const bool allocated =
      batch ? batch->allocate(*sequence, device, num_tokens)
            : device.allocate_sequence(sequence, num_tokens, cache_prefix);
  if (!allocated) {
    hierarchy_connector_->release_match(sequence);
    return false;
  }
  hierarchy_connector_->prepare_restore(
      sequence, num_tokens, restore_tokens, previous_cached_blocks, batch);
  return true;
}

bool KVCacheManager::allocate_device(Sequence* sequence, size_t num_tokens) {
  AUTO_COUNTER(allocate_blocks_latency_seconds);
  DCHECK(sequence != nullptr);
  int32_t dp_rank = device_blocks_->assign_rank(sequence);
  // "Started empty" = the sequence holds no cache-bearing blocks of ANY type
  // (KV / SWA / C4 / C128), not just KV. DSV4 sequences never hold KV, so a
  // KV-only check would treat every DSV4 grow as a fresh allocation and, on
  // failure, wrongly deallocate + reset the already-held SWA/C4/C128 blocks.
  const bool started_empty = !sequence->has_any_blocks();

  auto& composite = device_blocks_->at(dp_rank);
  if (started_empty) {
    composite.allocate_shared_for_sequence(sequence);
  }
  if (!composite.allocate_sequence(sequence, num_tokens)) {
    if (started_empty) {
      composite.deallocate_for_sequence(sequence);
    }
    return false;
  }
  return true;
}

bool KVCacheManager::exceeds_total_capacity(Sequence* sequence,
                                            size_t num_tokens) const {
  if (sequence == nullptr || device_blocks_->size() == 0) {
    return false;
  }
  const int32_t assigned_rank = sequence->dp_rank();
  if (assigned_rank >= 0 &&
      static_cast<size_t>(assigned_rank) >= device_blocks_->size()) {
    return false;
  }
  for (size_t dp_rank = 0; dp_rank < device_blocks_->size(); ++dp_rank) {
    if (assigned_rank >= 0 && dp_rank != static_cast<size_t>(assigned_rank)) {
      continue;
    }
    const auto& composite = device_blocks_->at(dp_rank);
    if (options_.enable_shared_kv_cache()) {
      const size_t full_blocks =
          num_tokens / block_size() + (num_tokens % block_size() != 0);
      const bool fits = options_.shared_layout()
                            ? options_.shared_layout()->can_fit(full_blocks, 1)
                            : sequence_resource_units(num_tokens) <=
                                  composite.admission_capacity();
      if (fits) {
        return false;
      }
      continue;
    }
    bool fits_rank = true;
    for (const auto& [id, entry] : composite.partition_entries()) {
      if (!entry.participates_in_admission) {
        continue;
      }
      const size_t block_size = entry.leaf->block_size();
      if (util::ceil_div(num_tokens, block_size) >
          total_admission_blocks(*entry.leaf)) {
        fits_rank = false;
        break;
      }
    }
    if (fits_rank) {
      return false;
    }
  }
  return true;
}

bool KVCacheManager::has_sliding_window() const {
  return std::ranges::any_of(options_.grouped_partitions(),
                             &PagedCachePartition::is_sliding_window);
}

bool KVCacheManager::exceeds_total_capacity(
    const std::vector<KVCacheReservation>& reservations) const {
  if (reservations.empty() || device_blocks_->size() == 0) {
    return false;
  }

  bool can_aggregate = !options_.enable_prefix_cache();
  for (const auto& reservation : reservations) {
    Sequence* sequence = reservation.sequence;
    const size_t num_tokens = reservation.target_tokens;
    if (sequence == nullptr) {
      return false;
    }
    if (exceeds_total_capacity(sequence, num_tokens)) {
      return true;
    }
    const int32_t assigned_rank = sequence->dp_rank();
    if (assigned_rank >= 0 &&
        static_cast<size_t>(assigned_rank) >= device_blocks_->size()) {
      return false;
    }
    // Prefix hits and preempted states can share physical blocks. Their
    // combined token footprint is not an exact physical reservation.
    can_aggregate = can_aggregate && !sequence->has_any_blocks();
  }
  if (reservations.size() == 1 || !can_aggregate) {
    return false;
  }

  const size_t num_tokens = reservations.front().target_tokens;
  if (std::any_of(reservations.begin(),
                  reservations.end(),
                  [num_tokens](const auto& reservation) {
                    return reservation.target_tokens != num_tokens;
                  })) {
    // Different footprints require an assignment strategy across DP ranks.
    // Preserve those requests when only individual bounds are known.
    return false;
  }

  // Fresh best_of sequences have identical, independent reservations. Count
  // how many whole reservations fit each rank without binding their ranks or
  // consulting transient usage by unrelated requests.
  std::vector<size_t> remaining_slots(device_blocks_->size(),
                                      std::numeric_limits<size_t>::max());
  for (size_t dp_rank = 0; dp_rank < device_blocks_->size(); ++dp_rank) {
    const auto& composite = device_blocks_->at(dp_rank);
    if (options_.enable_shared_kv_cache()) {
      remaining_slots[dp_rank] =
          composite.admission_capacity() / sequence_resource_units(num_tokens);
      if (options_.shared_layout()) {
        const StaticKVLayout& layout = *options_.shared_layout();
        const size_t full_blocks =
            num_tokens / block_size() + (num_tokens % block_size() != 0);
        size_t lower = 0;
        size_t upper =
            std::min(remaining_slots[dp_rank], layout.num_slots() - 1);
        if (full_blocks != 0) {
          upper = std::min(upper, (layout.num_slots() - 1) / full_blocks);
        }
        while (lower < upper) {
          const size_t middle = lower + (upper - lower + 1) / 2;
          if (layout.can_fit(full_blocks * middle, middle)) {
            lower = middle;
          } else {
            upper = middle - 1;
          }
        }
        remaining_slots[dp_rank] = lower;
      }
      continue;
    }
    for (const auto& [id, entry] : composite.partition_entries()) {
      if (!entry.participates_in_admission) {
        continue;
      }
      const size_t block_size = entry.leaf->block_size();
      const size_t required_blocks = util::ceil_div(num_tokens, block_size);
      if (required_blocks == 0) {
        continue;
      }
      const size_t capacity = total_admission_blocks(*entry.leaf);
      remaining_slots[dp_rank] =
          std::min(remaining_slots[dp_rank], capacity / required_blocks);
    }
  }

  size_t unassigned_sequences = 0;
  for (const auto& reservation : reservations) {
    const Sequence* sequence = reservation.sequence;
    const int32_t assigned_rank = sequence->dp_rank();
    if (assigned_rank < 0) {
      ++unassigned_sequences;
      continue;
    }
    size_t& slots = remaining_slots[static_cast<size_t>(assigned_rank)];
    if (slots == 0) {
      return true;
    }
    --slots;
  }
  for (const size_t slots : remaining_slots) {
    unassigned_sequences -= std::min(unassigned_sequences, slots);
  }
  return unassigned_sequences > 0;
}

CacheCapacityStatus KVCacheManager::check_cache_capacity(
    const std::vector<KVCacheReservation>& reservations,
    CacheCapacityCheck check) const {
  if (reservations.empty()) {
    return CacheCapacityStatus::CAN_ATTEMPT;
  }
  if (check == CacheCapacityCheck::TOTAL_CAPACITY) {
    return exceeds_total_capacity(reservations)
               ? CacheCapacityStatus::EXCEEDS_CAPACITY
               : CacheCapacityStatus::CAN_ATTEMPT;
  }

  const bool protect_decode =
      check == CacheCapacityCheck::PRESERVE_DECODE_HEADROOM;
  std::vector<std::optional<RankCacheBudget>> budgets(device_blocks_->size());
  for (const auto& reservation : reservations) {
    const Sequence* sequence = reservation.sequence;
    if (sequence == nullptr || sequence->dp_rank() < 0 ||
        static_cast<size_t>(sequence->dp_rank()) >= budgets.size()) {
      // An unassigned or invalid rank has no usable live observation.
      return CacheCapacityStatus::CAN_ATTEMPT;
    }
    const int32_t rank = sequence->dp_rank();
    auto& budget = budgets[rank];
    if (!budget) {
      auto snapshot = capacity_snapshot(rank);
      if (!snapshot) {
        return CacheCapacityStatus::CAN_ATTEMPT;
      }
      budget.emplace(std::move(*snapshot));
    }

    const auto requirements =
        cache_growth_requirements(*sequence,
                                  reservation.target_tokens,
                                  rank,
                                  reservation.chunk_end_tokens);
    if (!requirements) {
      return CacheCapacityStatus::CAN_ATTEMPT;
    }

    const auto* batch = restore_batch_for(*sequence);
    for (const auto& row : requirements->partitions) {
      if (row.retention == CacheRetention::WINDOW &&
          !reservation.chunk_end_tokens) {
        continue;
      }
      size_t additional =
          row.growth.additional_blocks - row.growth.recyclable_blocks;
      if (batch && additional) {
        const auto& entry =
            device_blocks_->at(rank).partition_entries().at(row.partition_id);
        const size_t shared =
            batch->shared_pages(*sequence,
                                *entry.leaf,
                                std::min(sequence->kv_cache_tokens_num(),
                                         reservation.target_tokens));
        additional -= std::min(additional, shared);
      }
      if (!budget->add(*sequence,
                       row,
                       additional,
                       protect_decode && reservations.size() > 1)) {
        return CacheCapacityStatus::CAN_ATTEMPT;
      }
    }
  }

  for (const auto& budget : budgets) {
    if (budget && !budget->fits(protect_decode)) {
      return CacheCapacityStatus::WAIT_FOR_CAPACITY;
    }
  }
  return CacheCapacityStatus::CAN_ATTEMPT;
}

bool KVCacheManager::reserve_pd_receive(Sequence* sequence) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = device_blocks_->assign_rank(sequence);
  auto& manager = device_blocks_->at(dp_rank);
  manager.allocate_shared_for_sequence(sequence);
  const size_t readable_tokens = sequence->kv_state().kv_cache_tokens_num();
  if (!manager.allocate_sequence(sequence, sequence->num_tokens())) {
    manager.deallocate_for_sequence(sequence);
    return false;
  }
  sequence->kv_state().start_pd_receive(sequence->num_tokens());
  sequence->kv_state().set_kv_cache_tokens_num(readable_tokens);
  return true;
}

void KVCacheManager::begin_prefix_batch() {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  CHECK(prefix_batch_leases_.empty());
  if (hierarchy_connector_) {
    prefill_restores_ = std::make_unique<PrefillRestoreBatch>();
  }
  prefix_batch_leases_.reserve(device_blocks_->size());
  for (size_t rank = 0; rank < device_blocks_->size(); ++rank) {
    prefix_batch_leases_.emplace_back(
        device_blocks_->at(rank).begin_prefix_batch());
  }
}

PrefillRestoreBatch* KVCacheManager::restore_batch_for(
    const Sequence& sequence) const {
  const auto& consumer = sequence.kv_state().prefix_consumer();
  if (!consumer || !prefill_restores_ ||
      consumer != prefix_batch_leases_[sequence.dp_rank()]->prefix_producer()) {
    return nullptr;
  }
  return prefill_restores_.get();
}

void KVCacheManager::prepare_prefix_consumer(Sequence* sequence) {
  if (prefix_batch_leases_.empty()) {
    return;
  }
  const auto& producer = sequence->kv_state().prefix_producer();
  if (producer && producer->aborted()) {
    // The old cursor may include an unexecuted shared prefix or prepared input.
    deallocate_without_cache(sequence);
  }
  const int32_t rank = device_blocks_->assign_rank(sequence);
  sequence->kv_state().set_prefix_consumer(
      prefix_batch_leases_[rank]->prefix_producer());
}

void KVCacheManager::bind_prefix_batch(BatchGroup& batches) {
  transfer_blocks(batches);
  if (prefix_batch_leases_.empty()) {
    return;
  }
  CHECK_EQ(batches.size(), device_blocks_->size());
  for (size_t rank = 0; rank < batches.size(); ++rank) {
    batches[rank].retain_prefix_producer(std::move(prefix_batch_leases_[rank]));
  }
  prefix_batch_leases_.clear();
  prefill_restores_.reset();
}

void KVCacheManager::allocate_shared(Sequence* sequence) {
  if (hierarchy_connector_) {
    if (hierarchy_connector_->needs_match(sequence)) {
      auto& device = device_blocks_->at(device_blocks_->assign_rank(sequence));
      const bool prefill = sequence->stage() != SequenceStage::DECODE;
      if (!sequence->kv_state().prefix_cache_matched()) {
        device.allocate_shared_for_sequence(sequence);
      }
      if (prefill) {
        hierarchy_connector_->match_prefix(*sequence);
      }
    }
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = device_blocks_->assign_rank(sequence);
  auto& composite = device_blocks_->at(dp_rank);
  if (composite.leaf_combination() ==
          CompositeBlockManager::LeafCombination::SWA_COMPRESSED &&
      sequence->kv_state().prefix_cache_matched()) {
    return;
  }
  composite.allocate_shared_for_sequence(sequence);
}

void KVCacheManager::release_prefill_match(Sequence* sequence) {
  auto& device = sequence->kv_state();
  if (device.kv_cache_tokens_num() > device.shared_tokens_num()) {
    return;
  }
  // Host copy discounts only apply to the batch that supplied the pages.
  if (hierarchy_connector_) {
    hierarchy_connector_->release_match(sequence);
  }
  if (!device.prefix_cache_matched()) {
    return;
  }
  // A probe can extend an existing preallocation. Preserve its private tail.
  const auto& manager = device_blocks_->at(sequence->dp_rank());
  for (const auto& [id, entry] : manager.partition_entries()) {
    if (device.num_blocks(id) > device.shared_blocks_num(id)) {
      return;
    }
  }
  device.reset();
}

void KVCacheManager::publish_prefix(Sequence* sequence) {
  if (hierarchy_connector_ && hierarchy_connector_->is_restoring(sequence)) {
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = device_blocks_->assign_rank(sequence);
  device_blocks_->at(dp_rank).publish_prefix(sequence);
}

void KVCacheManager::publish_prefix(Sequence* sequence, size_t num_tokens) {
  if (hierarchy_connector_ && hierarchy_connector_->is_restoring(sequence)) {
    return;
  }
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = device_blocks_->assign_rank(sequence);
  // Fan out the in-batch publish to the prefix leaf (KV); the composite no-ops
  // for shapes without a prefix-capable KV leaf (DSV4).
  device_blocks_->at(dp_rank).publish_prefix(sequence, num_tokens);
}

float KVCacheManager::average_cache_utilization() const {
  float perc = 0.0;
  for (int32_t i = 0; i < device_blocks_->size(); ++i) {
    perc += device_blocks_->at(i).kv_cache_utilization();
  }
  return perc / device_blocks_->size();
}

uint32_t KVCacheManager::num_blocks() const { return options_.num_blocks(); }

std::optional<CacheGrowthRequirements>
KVCacheManager::cache_growth_requirements(
    const Sequence& sequence,
    size_t num_tokens,
    int32_t dp_rank,
    std::optional<size_t> chunk_end_tokens) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), device_blocks_->size());
  CHECK(sequence.dp_rank() < 0 || sequence.dp_rank() == dp_rank)
      << "cache growth requirements must use the sequence's assigned rank";
  return device_blocks_->at(dp_rank).cache_growth_requirements(
      sequence, num_tokens, dp_rank, chunk_end_tokens);
}

std::optional<CacheCapacitySnapshot> KVCacheManager::capacity_snapshot(
    int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), device_blocks_->size());
  auto snapshot = device_blocks_->at(dp_rank).capacity_snapshot(dp_rank);
  if (const auto& layout = options_.virtual_history_layout()) {
    const auto pages =
        page_allocator_->page_capacity(options_.model_id(), dp_rank);
    snapshot.history_pages = CacheHistoryPageBudget{
        layout,
        page_allocator_->page_size(),
        pages.mapped_history_pages + pages.available_physical_pages};
  }
  return snapshot;
}

size_t KVCacheManager::block_resource_units(BlockType type,
                                            size_t count) const {
  if (!options_.enable_shared_kv_cache()) {
    return type == BlockType::KV ? count : 0;
  }
  if (options_.shared_layout()) {
    const StaticKVLayout& layout = *options_.shared_layout();
    if (type == BlockType::KV) {
      return count * layout.full_layer_count() * 2 *
             layout.row_bytes(KVCacheTensorRole::KEY);
    }
    return type == BlockType::LINEAR
               ? count * layout.linear_layer_count() *
                     (layout.row_bytes(KVCacheTensorRole::CONV) +
                      layout.checkpoint_stride() *
                          layout.row_bytes(KVCacheTensorRole::SSM))
               : 0;
  }
  if (type == BlockType::KV) {
    return count;
  }
  return type == BlockType::LINEAR
             ? count * options_.shared_linear_state_slots()
             : 0;
}

size_t KVCacheManager::admission_capacity(int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), device_blocks_->size());
  if (!options_.enable_vmm_kvcache() && !options_.enable_shared_kv_cache()) {
    // Preserve the original physical-cache scheduler's configured capacity.
    return num_blocks();
  }
  return device_blocks_->at(dp_rank).admission_capacity();
}

int32_t KVCacheManager::block_size() const { return options_.block_size(); }

bool KVCacheManager::evict_device_prefix_cache() {
  if (has_pending_async_block_release()) {
    return false;
  }
  for (size_t rank = 0; rank < device_blocks_->size(); ++rank) {
    for (const auto& [id, entry] :
         device_blocks_->at(rank).partition_entries()) {
      entry.leaf->evict_prefix_cache(entry.leaf->num_blocks_in_prefix_cache());
      // A live forward or transfer can also own unpublished blocks.
      if (entry.leaf->num_blocks_in_prefix_cache() != 0 ||
          entry.leaf->num_used_blocks() != 0) {
        return false;
      }
    }
  }
  return true;
}

std::vector<size_t> KVCacheManager::num_blocks_in_prefix_cache() const {
  std::vector<size_t> num_blocks_in_prefix_cache(device_blocks_->size());
  if (!options_.enable_prefix_cache()) {
    return num_blocks_in_prefix_cache;
  }
  for (size_t dp_rank = 0; dp_rank < device_blocks_->size(); ++dp_rank) {
    num_blocks_in_prefix_cache[dp_rank] =
        device_blocks_->at(dp_rank).num_blocks_in_prefix_cache();
  }
  return num_blocks_in_prefix_cache;
}

std::vector<size_t> KVCacheManager::num_free_blocks() const {
  std::vector<size_t> num_free_blocks(device_blocks_->size());
  for (size_t dp_rank = 0; dp_rank < device_blocks_->size(); ++dp_rank) {
    num_free_blocks[dp_rank] = device_blocks_->at(dp_rank).num_free_blocks();
  }
  return num_free_blocks;
}

std::vector<size_t> KVCacheManager::num_used_blocks() const {
  std::vector<size_t> num_used_blocks(device_blocks_->size());
  for (size_t dp_rank = 0; dp_rank < device_blocks_->size(); ++dp_rank) {
    num_used_blocks[dp_rank] = device_blocks_->at(dp_rank).num_used_blocks();
  }
  return num_used_blocks;
}

double KVCacheManager::kv_cache_utilization() const {
  if (device_blocks_->size() == 0) {
    return 0.0;
  }
  double min_utilization = device_blocks_->at(0).kv_cache_utilization();
  for (size_t i = 1; i < device_blocks_->size(); ++i) {
    min_utilization =
        std::min(min_utilization, device_blocks_->at(i).kv_cache_utilization());
  }
  return min_utilization;
}

bool KVCacheManager::allocate_for_profiling(Sequence* sequence,
                                            size_t num_tokens) {
  // Deliberately use local growth even for a Host-backed manager. Profiling
  // prepares synthetic inputs and must not enqueue Host restores.
  return allocate_device(sequence, num_tokens);
}

bool KVCacheManager::exceeds_decode_capacity(Sequence* sequence) const {
  CHECK(sequence != nullptr);
  if (options_.enable_vmm_kvcache() || !options_.grouped_partitions().empty() ||
      (options_.enable_host_offload() && !options_.instance_is_decode())) {
    return false;
  }
  const size_t num_prompt_tokens = sequence->num_prompt_tokens();
  if (options_.enable_shared_kv_cache()) {
    return exceeds_total_capacity(sequence, num_prompt_tokens);
  }
  const uint64_t usable_blocks = num_blocks() - 1;
  return num_prompt_tokens > usable_blocks * block_size();
}

void KVCacheManager::deallocate_without_cache(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  if (hierarchy_connector_) {
    device_blocks_->assign_rank(sequence);
    hierarchy_connector_->release_sequence(sequence);
  }
  sequence->reset();
}

void KVCacheManager::reserve_virtual_memory_padding_blocks() {
  if (!options_.enable_vmm_kvcache()) {
    return;
  }
  // The virtual memory KV leaf is a CompositeBlockManager leaf now; fan the
  // padding reservation out through the composite (no dynamic_cast).
  // Non-virtual memory leaves inherit the empty base default and are no-ops.
  for (size_t rank = 0; rank < device_blocks_->size(); ++rank) {
    device_blocks_->at(rank).reserve_virtual_memory_padding_blocks();
  }
  // Start preallocation after every DP manager has reserved its padding.
  CHECK(page_allocator_ != nullptr);
  page_allocator_->start_prealloc_thread(options_.model_id());
}

bool KVCacheManager::needs_shared_reprobe(Sequence* sequence) const {
  return hierarchy_connector_
             ? hierarchy_connector_->needs_match(sequence)
             : sequence->kv_state().num_blocks(BlockType::KV) == 0;
}

bool KVCacheManager::supports_host_cache_restore() const {
  return hierarchy_connector_ != nullptr;
}

HostCacheRestorePoint KVCacheManager::select_host_cache_restore(
    Sequence* sequence,
    size_t max_copy_units,
    const PrefillRestoreSources* sources) {
  if (!hierarchy_connector_) {
    const size_t units = sequence->host_cache_copy_units();
    if (units && units <= max_copy_units) {
      return {sequence->kv_cache_tokens_num(), units};
    }
    return {sequence->kv_state().kv_cache_tokens_num(), 0};
  }
  device_blocks_->assign_rank(sequence);
  return hierarchy_connector_->select_restore(
      sequence,
      max_copy_units,
      sources ? sources : restore_batch_for(*sequence));
}

HostCacheRestorePoint KVCacheManager::estimate_host_cache_restore(
    Sequence* sequence,
    PrefillRestoreEstimate& estimate) {
  const auto full = select_host_cache_restore(
      sequence, std::numeric_limits<size_t>::max(), &estimate);
  if (hierarchy_connector_ &&
      full.restore_target_tokens > sequence->kv_state().kv_cache_tokens_num()) {
    estimate.offer(*sequence,
                   device_blocks_->at(sequence->dp_rank()),
                   full.restore_target_tokens);
  }
  return full;
}

void KVCacheManager::trim_host_cache(
    Sequence* sequence,
    const HostCacheRestorePoint& selected_restore) {
  if (!hierarchy_connector_) {
    sequence->set_host_cache_restore(selected_restore.restore_target_tokens,
                                     selected_restore.copy_units);
    return;
  }
  device_blocks_->assign_rank(sequence);
  hierarchy_connector_->trim_restore(sequence, selected_restore);
}

bool KVCacheManager::has_storage_prefetch() const {
  return hierarchy_connector_ && hierarchy_connector_->has_store() &&
         !options_.instance_is_decode();
}

void KVCacheManager::configure_store(KVStoreLookupConfig config) {
  CHECK(has_storage_prefetch());
  hierarchy_connector_->configure_store(std::move(config));
}

void KVCacheManager::prefetch_from_storage(
    std::shared_ptr<Request> request,
    PrefetchDoneCallback done,
    const KVCacheLookupExecutor& execute_lookup) {
  if (!has_storage_prefetch()) {
    done(std::move(request));
    return;
  }
  for (const auto& sequence : request->sequences()) {
    device_blocks_->assign_rank(sequence.get());
  }
  hierarchy_connector_->prefetch(
      std::move(request),
      [done = std::move(done)](std::shared_ptr<Request> ready, Status status) {
        if (!status.ok()) {
          LOG(ERROR) << "Global KV prefetch failed for request "
                     << ready->request_id() << ": " << status.message();
        }
        done(std::move(ready));
      },
      execute_lookup);
}

void KVCacheManager::shutdown_storage_prefetch() {
  if (hierarchy_connector_) {
    hierarchy_connector_->shutdown();
  }
}

}  // namespace xllm
