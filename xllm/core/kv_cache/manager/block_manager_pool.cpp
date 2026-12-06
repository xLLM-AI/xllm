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

#include "core/kv_cache/manager/block_manager_pool.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <utility>

#include "core/framework/block/embedding_block_manager.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/composite_block_manager.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/events/kv_cache_event_publisher.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/prefix/host_prefix_cache.h"
#include "core/kv_cache/prefix/remote_prefix_loader.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"
#include "framework/model/model_params_view.h"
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

BlockManagerPool::BlockManagerPool(
    const Options& options,
    int32_t dp_size,
    VmmKVPageAllocator* page_allocator,
    const std::optional<PagedCachePartition>& paged_partition,
    const std::optional<RecurrentCachePartition>& recurrent_partition,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : page_allocator_(page_allocator), options_(options) {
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
  block_managers_.reserve(dp_size);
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
      .block_size(options_.block_size())
      .partition_id(paged_partition.has_value()
                        ? std::optional(paged_partition->id())
                        : std::nullopt)
      .linear_partition_id(recurrent_partition.has_value()
                               ? std::optional(recurrent_partition->id())
                               : std::nullopt)
      .enable_prefix_cache(options_.enable_prefix_cache())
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

  for (int32_t i = 0; i < dp_size; ++i) {
    if (const auto& event_journal = options_.event_journal()) {
      block_options.event_journal(event_journal)
          .event_scope(KVCacheEventScope{model_id, i, "gpu"});
    }
    // The pool always holds a CompositeBlockManager. Its KV leaf is a flat
    // BlockManagerImpl, or a VmmKVBlockManager when
    // enable_vmm_kvcache (the builder picks); SWA / C4 / C128 come from
    // grouped partitions; the LINEAR leaf is added by the builder when
    // enable_linear_state. The per-sequence EMBEDDING resource leaf is appended
    // here under the EMBEDDING key when spec decode needs it. Every leaf is
    // routed by its partition identity.
    auto leaves = build_composite_partitions(
        block_options, /*dp_rank=*/i, page_allocator_);
    if (num_speculative_tokens > 0) {
      // EMBEDDING leaf needs the same concurrency wrapper as the other leaves
      // when sequence-level entry points run off the scheduler thread (disagg
      // PD / kvcache store prefill threadpools call try_allocate concurrently,
      // and the host-offload D2H callback frees blocks off-thread).
      std::unique_ptr<BlockManager> embedding_leaf =
          std::make_unique<EmbeddingBlockManager>(
              options_.num_embedding_blocks());
      if (options_.enable_disagg_pd() || options_.enable_kvcache_store() ||
          options_.enable_host_offload()) {
        embedding_leaf = std::make_unique<ConcurrentBlockManagerImpl>(
            std::move(embedding_leaf));
      }
      const CachePartitionId embedding_id = embedding_leaf->partition_id();
      leaves.emplace(
          embedding_id,
          CompositeBlockManager::LeafEntry{std::move(embedding_leaf),
                                           /*participates_in_admission=*/false,
                                           BlockType::EMBEDDING});
    }
    block_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
        std::move(leaves), block_options));
  }
  if (options_.enable_host_offload()) {
    initialize_host_cache(std::move(transfer_coordinator));
  }
}

BlockManagerPool::~BlockManagerPool() = default;

void BlockManagerPool::initialize_host_cache(
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  const size_t host_pool_count =
      options_.share_fabric_host_storage() ? 1 : block_managers_.size();
  std::vector<std::unique_ptr<CompositeBlockManager>> host_managers;
  host_managers.reserve(host_pool_count);

  for (size_t i = 0; i < host_pool_count; ++i) {
    CompositeBlockManager::PartitionMap host_partitions;
    auto* composite = block_managers_[i].get();
    const CompositeBlockManager::LeafCombination combination =
        composite->leaf_combination();
    switch (combination) {
      case CompositeBlockManager::LeafCombination::FLAT_KV:
      case CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR:
      case CompositeBlockManager::LeafCombination::SWA_COMPRESSED:
        break;
      case CompositeBlockManager::LeafCombination::UNSUPPORTED:
        CHECK(!options_.enable_prefix_cache())
            << "Unsupported prefix-cache leaf combination";
        break;
    }
    const CompositeBlockManager::LegacyLeafMap& device_leaves =
        composite->leaf_entries();
    std::map<BlockType, uint32_t> host_capacities =
        options_.host_num_blocks_by_type();
    if (host_capacities.empty() && options_.host_num_blocks() > 0) {
      host_capacities.emplace(BlockType::KV, options_.host_num_blocks());
    }
    for (const auto& [type, num_blocks] : host_capacities) {
      const auto device_leaf_it = device_leaves.find(type);
      if (device_leaf_it == device_leaves.end() || num_blocks == 0) {
        continue;
      }
      BlockManager::Options host_options =
          device_leaf_it->second.leaf->options();
      host_options.num_blocks(num_blocks)
          .enable_vmm_kvcache(false)
          .enable_disagg_pd(options_.enable_disagg_pd())
          .enable_kvcache_store(options_.enable_kvcache_store())
          .enable_host_offload(options_.enable_host_offload());
      if (host_options.event_journal()) {
        KVCacheEventScope scope = host_options.event_scope();
        scope.medium = "cpu";
        if (options_.share_fabric_host_storage()) {
          scope.shared_dp_size = static_cast<int32_t>(block_managers_.size());
        }
        host_options.event_scope(scope);
      }

      std::unique_ptr<BlockManager> leaf;
      if (type == BlockType::SWA) {
        leaf = std::make_unique<SlidingWindowBlockManager>(host_options);
      } else if (type == BlockType::LINEAR) {
        leaf = std::make_unique<HostLinearStateBlockManager>(host_options);
      } else {
        leaf = std::make_unique<BlockManagerImpl>(host_options);
      }
      if (host_options.enable_disagg_pd() ||
          host_options.enable_kvcache_store() ||
          host_options.enable_host_offload()) {
        leaf = std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
      }
      const CachePartitionId partition_id = leaf->partition_id();
      host_partitions.emplace(
          partition_id,
          CompositeBlockManager::LeafEntry{std::move(leaf),
                                           /*participates_in_admission=*/false,
                                           type});
    }
    if (host_partitions.empty()) {
      host_managers.emplace_back(nullptr);
    } else {
      host_managers.emplace_back(std::make_unique<CompositeBlockManager>(
          std::move(host_partitions),
          composite->options(),
          CompositeBlockManager::CacheTier::HOST));
    }
  }

  host_prefix_cache_ = std::make_unique<HostPrefixCache>(
      block_managers_, std::move(host_managers), transfer_coordinator);
  if (options_.enable_kvcache_store() && options_.enable_prefix_cache()) {
    remote_prefix_loader_ = std::make_unique<RemotePrefixLoader>(
        *host_prefix_cache_, std::move(transfer_coordinator));
  }
}

int32_t BlockManagerPool::select_dp_rank() const {
  const size_t num_dp_ranks = block_managers_.size();
  if (num_dp_ranks <= 1) {
    return 0;
  }

  // Prefix-cache entries consume physical free blocks but remain evictable.
  // Rank by admissible headroom so an idle prefix cache remains evictable and
  // an empty virtual arena without live physical headroom is not preferred.
  size_t max_available = 0;
  std::vector<size_t> candidate_indices;
  candidate_indices.reserve(num_dp_ranks);
  for (size_t i = 0; i < num_dp_ranks; ++i) {
    const size_t total_blocks = block_managers_[i]->admission_capacity();
    const size_t used_blocks = block_managers_[i]->num_used_blocks();
    // Capacity and usage are advisory snapshots from separate calls. A
    // concurrent allocation can consume headroom between the two reads.
    const size_t available_blocks =
        total_blocks > used_blocks ? total_blocks - used_blocks : 0;
    if (available_blocks > max_available) {
      max_available = available_blocks;
      candidate_indices.clear();
      candidate_indices.emplace_back(i);
    } else if (available_blocks == max_available) {
      candidate_indices.emplace_back(i);
    }
  }

  if (candidate_indices.size() == 1) {
    return static_cast<int32_t>(candidate_indices.front());
  }
  // A fixed first-match tie break concentrates requests on DP 0 when every
  // group's physical pool is full. Rotate equal candidates to spread admission.
  const size_t candidate_offset =
      dp_selection_cursor_.fetch_add(1, std::memory_order_relaxed) %
      candidate_indices.size();
  return static_cast<int32_t>(candidate_indices[candidate_offset]);
}

int32_t BlockManagerPool::get_dp_rank(Sequence* sequence) const {
  int32_t dp_rank = sequence->dp_rank();
  if (dp_rank < 0) {
    dp_rank = select_dp_rank();
    sequence->set_dp_rank(dp_rank);
  }
  return dp_rank;
}

void BlockManagerPool::deallocate(Request* request) {
  DCHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    deallocate(sequence.get());
  }
}

void BlockManagerPool::deallocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    deallocate(sequence);
  }
}

void BlockManagerPool::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  const auto& operation = sequence->kv_state().pd_transfer();
  if (operation && operation->receiving()) {
    sequence->reset();
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  if (host_prefix_cache_) {
    const bool cancelled_restore = host_prefix_cache_->cancel_load(sequence);
    if (!cancelled_restore) {
      block_managers_[dp_rank]->publish_prefix(sequence);
      host_prefix_cache_->save(sequence);
    }
    sequence->reset();
    return;
  }
  // The composite publishes the final prefix before resetting the sequence.
  auto* composite = block_managers_[dp_rank].get();
  composite->deallocate_for_sequence(sequence);
}

bool BlockManagerPool::allocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  return allocate(sequence, sequence->num_tokens());
}

bool BlockManagerPool::allocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    DCHECK(sequence != nullptr);
    if (!allocate(sequence, sequence->num_tokens())) {
      // should we guarantee the atomicity of the allocation? all or nothing?
      return false;
    }
  }
  return true;
}

bool BlockManagerPool::allocate(Sequence* sequence, size_t num_tokens) {
  CHECK(sequence != nullptr);
  if (!host_prefix_cache_) {
    return allocate_device(sequence, num_tokens);
  }
  const int32_t dp_rank = get_dp_rank(sequence);
  host_prefix_cache_->match(sequence);
  const size_t restore_tokens = sequence->kv_cache_tokens_num();
  KVCacheState& device_state = sequence->kv_state();
  CHECK_LE(device_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, num_tokens);
  const std::map<BlockType, size_t> previous_cached_blocks =
      device_state.num_cached_blocks();
  const bool cache_prefix =
      !host_prefix_cache_->is_loading(sequence) &&
      restore_tokens == device_state.kv_cache_tokens_num();
  if (!block_managers_[dp_rank]->allocate_sequence(
          sequence, num_tokens, cache_prefix)) {
    host_prefix_cache_->release_match(sequence);
    return false;
  }
  host_prefix_cache_->reserve_write(sequence, num_tokens);
  host_prefix_cache_->prepare_load(
      sequence, restore_tokens, previous_cached_blocks);
  host_prefix_cache_->save(sequence);
  return true;
}

bool BlockManagerPool::allocate_device(Sequence* sequence, size_t num_tokens) {
  AUTO_COUNTER(allocate_blocks_latency_seconds);
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  // "Started empty" = the sequence holds no cache-bearing blocks of ANY type
  // (KV / SWA / C4 / C128), not just KV. DSV4 sequences never hold KV, so a
  // KV-only check would treat every DSV4 grow as a fresh allocation and, on
  // failure, wrongly deallocate + reset the already-held SWA/C4/C128 blocks.
  const bool started_empty = !sequence->has_any_blocks();

  auto* composite = block_managers_[dp_rank].get();
  if (started_empty) {
    composite->allocate_shared_for_sequence(sequence);
  }
  if (!composite->allocate_sequence(sequence, num_tokens)) {
    if (started_empty) {
      composite->deallocate_for_sequence(sequence);
    }
    return false;
  }
  return true;
}

bool BlockManagerPool::exceeds_total_capacity(Sequence* sequence,
                                              size_t num_tokens) const {
  if (sequence == nullptr || block_managers_.empty()) {
    return false;
  }
  const int32_t assigned_rank = sequence->dp_rank();
  if (assigned_rank >= 0 &&
      static_cast<size_t>(assigned_rank) >= block_managers_.size()) {
    return false;
  }
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    if (assigned_rank >= 0 && dp_rank != static_cast<size_t>(assigned_rank)) {
      continue;
    }
    const auto* composite = block_managers_[dp_rank].get();
    if (options_.enable_shared_kv_cache()) {
      const size_t full_blocks =
          num_tokens / block_size() + (num_tokens % block_size() != 0);
      const bool fits = options_.shared_layout()
                            ? options_.shared_layout()->can_fit(full_blocks, 1)
                            : sequence_resource_units(num_tokens) <=
                                  composite->admission_capacity();
      if (fits) {
        return false;
      }
      continue;
    }
    bool fits_rank = true;
    for (const auto& [id, entry] : composite->partition_entries()) {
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

bool BlockManagerPool::exceeds_total_capacity(
    const std::vector<KVCacheReservation>& reservations) const {
  if (reservations.empty() || block_managers_.empty()) {
    return false;
  }

  bool can_aggregate = !options_.enable_prefix_cache();
  for (const auto& [sequence, num_tokens] : reservations) {
    if (sequence == nullptr) {
      return false;
    }
    if (exceeds_total_capacity(sequence, num_tokens)) {
      return true;
    }
    const int32_t assigned_rank = sequence->dp_rank();
    if (assigned_rank >= 0 &&
        static_cast<size_t>(assigned_rank) >= block_managers_.size()) {
      return false;
    }
    // Prefix hits and preempted states can share physical blocks. Their
    // combined token footprint is not an exact physical reservation.
    can_aggregate = can_aggregate && !sequence->has_any_blocks();
  }
  if (reservations.size() == 1 || !can_aggregate) {
    return false;
  }

  const size_t num_tokens = reservations.front().second;
  if (std::any_of(reservations.begin(),
                  reservations.end(),
                  [num_tokens](const auto& reservation) {
                    return reservation.second != num_tokens;
                  })) {
    // Different footprints require an assignment strategy across DP ranks.
    // Preserve those requests when only individual bounds are known.
    return false;
  }

  // Fresh best_of sequences have identical, independent reservations. Count
  // how many whole reservations fit each rank without binding their ranks or
  // consulting transient usage by unrelated requests.
  std::vector<size_t> remaining_slots(block_managers_.size(),
                                      std::numeric_limits<size_t>::max());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    const auto* composite = block_managers_[dp_rank].get();
    if (options_.enable_shared_kv_cache()) {
      remaining_slots[dp_rank] =
          composite->admission_capacity() / sequence_resource_units(num_tokens);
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
    for (const auto& [id, entry] : composite->partition_entries()) {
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
    const Sequence* sequence = reservation.first;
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

CacheCapacityStatus BlockManagerPool::check_cache_capacity(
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

  struct PartitionDemand {
    size_t required_blocks = 0;
    size_t held_blocks = 0;
    const CachePartitionCapacity* capacity = nullptr;
  };
  struct RankDemand {
    std::vector<PartitionDemand> partitions;
    size_t required_shared_units = 0;
    size_t held_shared_units = 0;
    const SharedCacheCapacity* shared_capacity = nullptr;
  };

  std::vector<std::optional<CacheCapacitySnapshot>> snapshots(
      block_managers_.size());
  std::vector<RankDemand> rank_demands(block_managers_.size());
  for (const auto& [sequence, num_tokens] : reservations) {
    if (sequence == nullptr || sequence->dp_rank() < 0 ||
        static_cast<size_t>(sequence->dp_rank()) >= block_managers_.size()) {
      // An unassigned or invalid rank has no usable live observation.
      return CacheCapacityStatus::CAN_ATTEMPT;
    }
    const size_t rank = static_cast<size_t>(sequence->dp_rank());
    if (!snapshots[rank].has_value()) {
      snapshots[rank] = capacity_snapshot(static_cast<int32_t>(rank));
      if (!snapshots[rank].has_value()) {
        return CacheCapacityStatus::CAN_ATTEMPT;
      }
      rank_demands[rank].partitions.resize(snapshots[rank]->partitions.size());
    }

    const std::optional<CacheGrowthRequirements> requirements =
        cache_growth_requirements(
            *sequence, num_tokens, static_cast<int32_t>(rank));
    if (!requirements.has_value()) {
      return CacheCapacityStatus::CAN_ATTEMPT;
    }

    RankDemand& demand = rank_demands[rank];
    for (const CachePartitionGrowthRequirements& partition_growth :
         requirements->partitions) {
      const auto capacity = std::find_if(
          snapshots[rank]->partitions.begin(),
          snapshots[rank]->partitions.end(),
          [&partition_growth](const CachePartitionCapacity& candidate) {
            return candidate.partition_id == partition_growth.partition_id;
          });
      if (capacity == snapshots[rank]->partitions.end()) {
        return CacheCapacityStatus::CAN_ATTEMPT;
      }
      // A full prompt's window growth precedes recycling and is not a retained
      // footprint across chunks. The chunk allocator confirms rolling capacity.
      if (capacity->retention == CacheRetention::WINDOW) {
        continue;
      }
      const size_t held_blocks = partition_growth.current.resident_blocks;
      // Only future mandatory growth is added to sampled usage. Held blocks
      // are already counted once by their pool, even when sequences share them.
      const size_t required_blocks = partition_growth.growth.additional_blocks;
      if (snapshots[rank]->shared_pool.has_value() &&
          capacity->shared_units_per_block.has_value()) {
        demand.required_shared_units = saturated_add(
            demand.required_shared_units,
            saturated_multiply(required_blocks,
                               *capacity->shared_units_per_block));
        demand.held_shared_units = saturated_add(
            demand.held_shared_units,
            saturated_multiply(held_blocks, *capacity->shared_units_per_block));
        demand.shared_capacity = &*snapshots[rank]->shared_pool;
      }

      const size_t partition_index = static_cast<size_t>(
          std::distance(snapshots[rank]->partitions.begin(), capacity));
      PartitionDemand& partition = demand.partitions[partition_index];
      partition.required_blocks =
          saturated_add(partition.required_blocks, required_blocks);
      partition.held_blocks = saturated_add(partition.held_blocks, held_blocks);
      partition.capacity = &*capacity;
    }
  }

  const bool protect_decode =
      check == CacheCapacityCheck::PRESERVE_DECODE_HEADROOM;
  for (const RankDemand& demand : rank_demands) {
    if (demand.shared_capacity != nullptr) {
      const size_t used = demand.shared_capacity->used_units;
      const size_t other_used =
          used > demand.held_shared_units ? used - demand.held_shared_units : 0;
      const size_t reserved_units =
          protect_decode ? saturated_add(used, other_used / 10) : used;
      if (saturated_add(demand.required_shared_units, reserved_units) >
          demand.shared_capacity->total_units) {
        return CacheCapacityStatus::WAIT_FOR_CAPACITY;
      }
    }
    for (const PartitionDemand& partition : demand.partitions) {
      if (partition.capacity == nullptr) {
        continue;
      }
      const size_t used = partition.capacity->blocks.used_blocks;
      const size_t other_used =
          used > partition.held_blocks ? used - partition.held_blocks : 0;
      const size_t reserved_blocks =
          protect_decode ? saturated_add(used, other_used / 10) : used;
      if (saturated_add(partition.required_blocks, reserved_blocks) >
          partition.capacity->blocks.admission_blocks) {
        return CacheCapacityStatus::WAIT_FOR_CAPACITY;
      }
    }
  }
  return CacheCapacityStatus::CAN_ATTEMPT;
}

bool BlockManagerPool::reserve_pd_receive(Sequence* sequence) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = get_dp_rank(sequence);
  auto* manager = block_managers_[dp_rank].get();
  manager->allocate_shared_for_sequence(sequence);
  const size_t readable_tokens = sequence->kv_state().kv_cache_tokens_num();
  if (!manager->allocate_sequence(sequence, sequence->num_tokens())) {
    manager->deallocate_for_sequence(sequence);
    return false;
  }
  sequence->kv_state().start_pd_receive(sequence->num_tokens());
  sequence->kv_state().set_kv_cache_tokens_num(readable_tokens);
  return true;
}

bool BlockManagerPool::try_allocate(Sequence* sequence) {
  int32_t dp_rank = get_dp_rank(sequence);

  // Composite path: prefix-share + grow via the leaves, then advance the token
  // counter (try_allocate admits the full prompt up front).
  auto* composite = block_managers_[dp_rank].get();
  composite->allocate_shared_for_sequence(sequence);
  if (!composite->allocate_sequence(sequence, sequence->num_tokens())) {
    composite->deallocate_for_sequence(sequence);
    return false;
  }
  // add_shared_blocks (called inside allocate_shared_for_sequence) may have
  // already advanced kv_cache_tokens_num_ to num_shared_tokens on a prefix hit.
  // Only increment the remaining delta so the total reaches tokens().size().
  const size_t already_counted = sequence->kv_state().kv_cache_tokens_num();
  const size_t total_tokens = sequence->tokens().size();
  if (total_tokens > already_counted) {
    sequence->kv_state().incr_kv_cache_tokens_num(total_tokens -
                                                  already_counted);
  }
  return true;
}

void BlockManagerPool::begin_prefix_batch() {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  CHECK(prefix_batch_leases_.empty());
  prefix_batch_leases_.reserve(block_managers_.size());
  for (auto& manager : block_managers_) {
    prefix_batch_leases_.emplace_back(manager->begin_prefix_batch());
  }
}

void BlockManagerPool::prepare_prefix_consumer(Sequence* sequence) {
  if (prefix_batch_leases_.empty()) {
    return;
  }
  const auto& producer = sequence->kv_state().prefix_producer();
  if (producer && producer->aborted()) {
    // The old cursor may include an unexecuted shared prefix or prepared input.
    deallocate_without_cache(sequence);
  }
  const int32_t rank = get_dp_rank(sequence);
  sequence->kv_state().set_prefix_consumer(
      prefix_batch_leases_[rank]->prefix_producer());
}

void BlockManagerPool::bind_prefix_batch(BatchGroup& batches) {
  if (prefix_batch_leases_.empty()) {
    return;
  }
  CHECK_EQ(batches.size(), block_managers_.size());
  for (size_t rank = 0; rank < batches.size(); ++rank) {
    batches[rank].retain_prefix_producer(std::move(prefix_batch_leases_[rank]));
  }
  prefix_batch_leases_.clear();
}

void BlockManagerPool::allocate_shared(Sequence* sequence) {
  if (host_prefix_cache_) {
    if (host_prefix_cache_->needs_match(sequence)) {
      get_dp_rank(sequence);
      host_prefix_cache_->match(sequence);
    }
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  if (composite->leaf_combination() ==
          CompositeBlockManager::LeafCombination::SWA_COMPRESSED &&
      sequence->kv_state().prefix_cache_matched()) {
    return;
  }
  composite->allocate_shared_for_sequence(sequence);
}

void BlockManagerPool::publish_prefix(Sequence* sequence) {
  if (host_prefix_cache_ && host_prefix_cache_->is_loading(sequence)) {
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  block_managers_[dp_rank]->publish_prefix(sequence);
}

void BlockManagerPool::publish_prefix(Sequence* sequence, size_t num_tokens) {
  if (host_prefix_cache_ && host_prefix_cache_->is_loading(sequence)) {
    return;
  }
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  // Fan out the in-batch publish to the prefix leaf (KV); the composite no-ops
  // for shapes without a prefix-capable KV leaf (DSV4).
  block_managers_[dp_rank]->publish_prefix(sequence, num_tokens);
}

float BlockManagerPool::average_cache_utilization() const {
  float perc = 0.0;
  for (int32_t i = 0; i < block_managers_.size(); ++i) {
    perc += block_managers_[i]->kv_cache_utilization();
  }
  return perc / block_managers_.size();
}

uint32_t BlockManagerPool::num_blocks() const { return options_.num_blocks(); }

std::optional<CacheGrowthRequirements>
BlockManagerPool::cache_growth_requirements(const Sequence& sequence,
                                            size_t num_tokens,
                                            int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), block_managers_.size());
  CHECK(sequence.dp_rank() < 0 || sequence.dp_rank() == dp_rank)
      << "cache growth requirements must use the sequence's assigned rank";
  return block_managers_[dp_rank]->cache_growth_requirements(
      sequence, num_tokens, dp_rank);
}

std::optional<CacheCapacitySnapshot> BlockManagerPool::capacity_snapshot(
    int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), block_managers_.size());
  return block_managers_[dp_rank]->capacity_snapshot(dp_rank);
}

size_t BlockManagerPool::block_resource_units(BlockType type,
                                              size_t count) const {
  if (!options_.enable_shared_kv_cache()) {
    return KVCacheManager::block_resource_units(type, count);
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

size_t BlockManagerPool::admission_capacity(int32_t dp_rank) const {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<size_t>(dp_rank), block_managers_.size());
  if (!options_.enable_vmm_kvcache() && !options_.enable_shared_kv_cache()) {
    // Preserve the original physical-cache scheduler's configured capacity.
    return num_blocks();
  }
  return block_managers_[dp_rank]->admission_capacity();
}

int32_t BlockManagerPool::block_size() const { return options_.block_size(); }

std::vector<size_t> BlockManagerPool::num_blocks_in_prefix_cache() const {
  std::vector<size_t> num_blocks_in_prefix_cache(block_managers_.size());
  if (!options_.enable_prefix_cache()) {
    return num_blocks_in_prefix_cache;
  }
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_blocks_in_prefix_cache[dp_rank] =
        block_managers_[dp_rank]->num_blocks_in_prefix_cache();
  }
  return num_blocks_in_prefix_cache;
}

std::vector<size_t> BlockManagerPool::num_free_blocks() const {
  std::vector<size_t> num_free_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_free_blocks[dp_rank] = block_managers_[dp_rank]->num_free_blocks();
  }
  return num_free_blocks;
}

std::vector<size_t> BlockManagerPool::num_used_blocks() const {
  std::vector<size_t> num_used_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_used_blocks[dp_rank] = block_managers_[dp_rank]->num_used_blocks();
  }
  return num_used_blocks;
}

double BlockManagerPool::kv_cache_utilization() const {
  if (block_managers_.empty()) {
    return 0.0;
  }
  double min_utilization = block_managers_.front()->kv_cache_utilization();
  for (size_t i = 1; i < block_managers_.size(); ++i) {
    min_utilization =
        std::min(min_utilization, block_managers_[i]->kv_cache_utilization());
  }
  return min_utilization;
}

bool BlockManagerPool::allocate_for_profiling(Sequence* sequence,
                                              size_t num_tokens) {
  // Deliberately use local growth even for a Host-backed manager. Profiling
  // prepares synthetic inputs and must not enqueue Host restores.
  return allocate_device(sequence, num_tokens);
}

bool BlockManagerPool::exceeds_decode_capacity(Sequence* sequence) const {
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

void BlockManagerPool::deallocate_without_cache(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  if (host_prefix_cache_) {
    get_dp_rank(sequence);
    host_prefix_cache_->cancel_load(sequence);
  }
  sequence->reset();
}

void BlockManagerPool::reserve_virtual_memory_padding_blocks() {
  if (!options_.enable_vmm_kvcache()) {
    return;
  }
  // The virtual memory KV leaf is a CompositeBlockManager leaf now; fan the
  // padding reservation out through the composite (no dynamic_cast).
  // Non-virtual memory leaves inherit the empty base default and are no-ops.
  for (auto& manager : block_managers_) {
    manager->reserve_virtual_memory_padding_blocks();
  }
  // Start preallocation after every DP manager has reserved its padding.
  CHECK(page_allocator_ != nullptr);
  page_allocator_->start_prealloc_thread(options_.model_id());
}

bool BlockManagerPool::needs_shared_reprobe(Sequence* sequence) const {
  return host_prefix_cache_ ? host_prefix_cache_->needs_match(sequence)
                            : KVCacheManager::needs_shared_reprobe(sequence);
}

bool BlockManagerPool::supports_host_cache_restore() const {
  return host_prefix_cache_ != nullptr;
}

HostCacheRestorePoint BlockManagerPool::select_host_cache_restore(
    Sequence* sequence,
    size_t max_copy_units) {
  if (!host_prefix_cache_) {
    return KVCacheManager::select_host_cache_restore(sequence, max_copy_units);
  }
  get_dp_rank(sequence);
  return host_prefix_cache_->select_load(sequence, max_copy_units);
}

void BlockManagerPool::trim_host_cache(
    Sequence* sequence,
    const HostCacheRestorePoint& selected_restore) {
  if (!host_prefix_cache_) {
    KVCacheManager::trim_host_cache(sequence, selected_restore);
    return;
  }
  get_dp_rank(sequence);
  host_prefix_cache_->trim(sequence, selected_restore);
}

void BlockManagerPool::transfer_blocks(BatchGroup& batches) {
  if (host_prefix_cache_) {
    host_prefix_cache_->submit_loads(batches);
    host_prefix_cache_->submit_writes();
  }
}

void BlockManagerPool::transfer_blocks() {
  if (host_prefix_cache_) {
    host_prefix_cache_->submit_writes();
  }
}

bool BlockManagerPool::has_pending_async_block_release() const {
  return host_prefix_cache_ && host_prefix_cache_->has_pending();
}

bool BlockManagerPool::has_storage_prefetch() const {
  return remote_prefix_loader_ != nullptr;
}

void BlockManagerPool::prefetch_from_storage(std::shared_ptr<Request> request,
                                             PrefetchDoneCallback done) {
  if (!remote_prefix_loader_) {
    done(std::move(request));
    return;
  }
  for (const auto& sequence : request->sequences()) {
    get_dp_rank(sequence.get());
  }
  remote_prefix_loader_->prefetch(std::move(request), std::move(done));
}

void BlockManagerPool::set_prefetch_completion_callback(
    PrefetchCompletionCallback callback) {
  if (host_prefix_cache_) {
    host_prefix_cache_->set_completion_callback(callback);
  }
  if (remote_prefix_loader_) {
    remote_prefix_loader_->set_completion_callback(std::move(callback));
  }
}

void BlockManagerPool::drain_prefetch_completions() {
  if (remote_prefix_loader_) {
    remote_prefix_loader_->drain_completions();
  }
  if (host_prefix_cache_) {
    host_prefix_cache_->drain_completions();
  }
}

void BlockManagerPool::shutdown_storage_prefetch() {
  if (remote_prefix_loader_) {
    remote_prefix_loader_->shutdown();
  }
}

}  // namespace xllm
