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
#include <limits>

#include "core/framework/block/embedding_block_manager.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/events/kv_cache_event_publisher.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/kv_cache/manager/composite_block_manager.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"
#include "framework/model/model_params_view.h"
#include "util/utils.h"

namespace xllm {

namespace {

size_t total_admission_blocks(const BlockManager& manager,
                              BlockType type,
                              bool enable_vmm_kvcache) {
  size_t total_blocks = manager.num_total_blocks();
  if (type == BlockType::KV && enable_vmm_kvcache && total_blocks > 0) {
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
    std::optional<PagedCachePartition> paged_partition,
    std::optional<RecurrentCachePartition> recurrent_partition)
    : page_allocator_(page_allocator),
      paged_partition_(std::move(paged_partition)),
      recurrent_partition_(std::move(recurrent_partition)),
      options_(options) {
  CHECK(dp_size > 0) << "dp_size must be greater than 0";
  if (paged_partition_.has_value()) {
    CHECK(options_.grouped_partitions().empty());
    // The manager construction adapter is the only partition-to-legacy-options
    // bridge. Remove it when all leaf constructors accept their own cache
    // descriptions.
    options_.block_size(paged_partition_->token_stride())
        .enable_prefix_cache(paged_partition_->enable_prefix_cache())
        .model_id(paged_partition_->id().model_id);
  }
  if (recurrent_partition_.has_value()) {
    CHECK(options_.grouped_partitions().empty());
    CHECK_EQ(recurrent_partition_->enable_prefix_cache(),
             options_.enable_prefix_cache() && !options_.instance_is_decode());
    if (paged_partition_.has_value()) {
      CHECK_EQ(recurrent_partition_->id().model_id,
               paged_partition_->id().model_id);
    }
    options_.enable_linear_state(true)
        .linear_state_chunk_stride(recurrent_partition_->checkpoint_stride())
        .model_id(recurrent_partition_->id().model_id);
  }
  block_managers_.reserve(dp_size);
  const std::string& event_config = options_.kv_events_config();
  if (!event_config.empty() || options_.event_journal()) {
    // Prefill publishes the same computed prefix and confirmed Host copies as
    // a colocated engine. Decode reserves blocks before remote KV arrives, so
    // its residency needs a separate observer at PD transfer completion.
    CHECK(!options_.enable_disagg_pd() || !options_.instance_is_decode())
        << "KV events in disaggregated PD require a PREFILL instance";
    CHECK(options_.enable_prefix_cache() && !options_.enable_vmm_kvcache() &&
          !options_.enable_linear_state() &&
          options_.grouped_partitions().empty() &&
          options_.hasher_type() == BlockHasherType::TEXT &&
          !options_.enable_kvcache_store())
        << "KV events currently support text, flat KV prefix caches with local "
           "Host offload; composite/MM/virtual-memory/external stores "
           "need logical residency observers";
    if (!event_config.empty()) {
      options_.event_journal(KVCacheEventJournal::get_instance());
      event_publisher_ = std::make_unique<KVCacheEventPublisher>(
          options_.event_journal(),
          nlohmann::json::parse(event_config),
          options_.model_id(),
          dp_size);
    }
  }

  BlockManager::Options block_options;
  block_options.num_blocks(options_.num_blocks())
      .block_size(options_.block_size())
      .partition_id(paged_partition_.has_value()
                        ? std::optional(paged_partition_->id())
                        : std::nullopt)
      .linear_partition_id(recurrent_partition_.has_value()
                               ? std::optional(recurrent_partition_->id())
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
      .hasher_type(options_.hasher_type())
      .enable_vmm_kvcache(options_.enable_vmm_kvcache())
      .enable_shared_kv_cache(options_.enable_shared_kv_cache())
      .shared_linear_state_slots(options_.shared_linear_state_slots())
      .shared_layout(options_.shared_layout())
      .num_layers(options_.num_layers())
      .slot_size(options_.slot_size())
      .virtual_block_bytes(options_.virtual_block_bytes())
      .model_id(options_.model_id())
      .enable_linear_state(options_.enable_linear_state())
      .linear_state_num_slots(options_.linear_state_num_slots())
      .linear_state_chunk_stride(options_.linear_state_chunk_stride())
      .num_speculative_tokens(options_.num_speculative_tokens())
      .instance_is_decode(options_.instance_is_decode());

  for (int32_t i = 0; i < dp_size; ++i) {
    if (options_.event_journal()) {
      block_options.event_journal(options_.event_journal())
          .event_scope(KVCacheEventScope{options_.model_id(), i, "gpu"});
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
    if (options_.num_speculative_tokens() > 0) {
      // EMBEDDING leaf needs the same concurrency wrapper as the other leaves
      // when sequence-level entry points run off the scheduler thread (disagg
      // PD / kvcache store prefill threadpools call try_allocate concurrently,
      // and the host-offload D2H callback frees blocks off-thread).
      std::unique_ptr<BlockManager> embedding_leaf =
          std::make_unique<EmbeddingBlockManager>(
              /*num_blocks=*/options_.num_embedding_blocks(),
              /*resource_name=*/"embedding block",
              /*exhaustion_message=*/"No more embedding-block ids available");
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
                                           /*supports_prefix_cache=*/false,
                                           BlockType::EMBEDDING});
    }
    block_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
        std::move(leaves), block_options));
  }
}

int32_t BlockManagerPool::get_manager_with_max_available_blocks() const {
  if (block_managers_.empty()) {
    return 0;
  }

  // Prefix-cache entries consume physical free blocks but remain evictable.
  // Rank by admissible headroom so an idle prefix cache remains evictable and
  // an empty virtual arena without live physical headroom is not preferred.
  size_t max_available = 0;
  std::vector<size_t> candidate_indices;
  candidate_indices.reserve(block_managers_.size());
  for (size_t i = 0; i < block_managers_.size(); ++i) {
    const size_t total_blocks = block_managers_[i]->admission_capacity();
    const size_t used_blocks = block_managers_[i]->num_used_blocks();
    // Capacity and usage are advisory snapshots from separate calls. A
    // concurrent allocation can consume headroom between the two reads.
    const size_t available_blocks =
        total_blocks > used_blocks ? total_blocks - used_blocks : 0;
    if (candidate_indices.empty() || available_blocks > max_available) {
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

int32_t BlockManagerPool::select_dp_rank() const {
  return get_manager_with_max_available_blocks();
}

int32_t BlockManagerPool::get_dp_rank(Sequence* sequence) const {
  int32_t dp_rank;
  if (sequence->dp_rank() >= 0) {
    dp_rank = sequence->dp_rank();
  } else {
    dp_rank = get_manager_with_max_available_blocks();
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
  int32_t dp_rank = get_dp_rank(sequence);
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
      if (!entry.participates_in_admission || entry.leaf->block_size() == 0) {
        continue;
      }
      const size_t block_size = entry.leaf->block_size();
      const size_t required_blocks =
          num_tokens / block_size + (num_tokens % block_size != 0);
      if (required_blocks >
          total_admission_blocks(*entry.leaf,
                                 entry.leaf->block_type(),
                                 options_.enable_vmm_kvcache())) {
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
      if (block_size == 0) {
        return false;
      }
      const size_t required_blocks =
          num_tokens / block_size + (num_tokens % block_size != 0);
      if (required_blocks == 0) {
        continue;
      }
      const size_t capacity = total_admission_blocks(
          *entry.leaf, entry.leaf->block_type(), options_.enable_vmm_kvcache());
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

std::vector<Block> BlockManagerPool::allocate(size_t num_tokens,
                                              int32_t& dp_rank) {
  dp_rank = get_manager_with_max_available_blocks();
  const size_t block_size = options_.block_size();
  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  // This raw-block helper seeds or evicts a flat KV prefix cache. Grouped
  // caches without a KV leaf must use sequence-level allocation instead.
  auto* composite = block_managers_[dp_rank].get();
  return composite->allocate_blocks(BlockType::KV, num_blocks_needed);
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

void BlockManagerPool::allocate_shared(Sequence* sequence) {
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
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  block_managers_[dp_rank]->publish_prefix(sequence);
}

void BlockManagerPool::publish_prefix(Sequence* sequence, size_t num_tokens) {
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
  return BlockManagerPool::allocate(sequence, num_tokens);
}

bool exceeds_decode_capacity(size_t num_prompt_tokens,
                             size_t block_size,
                             size_t num_blocks) {
  if (block_size == 0) {
    return true;
  }
  const size_t needed_blocks = util::ceil_div(num_prompt_tokens, block_size);
  const size_t usable_blocks = num_blocks == 0 ? 0 : num_blocks - 1;
  return needed_blocks > usable_blocks;
}

bool BlockManagerPool::exceeds_decode_capacity(Sequence* sequence) const {
  CHECK(sequence != nullptr);
  if (options_.enable_vmm_kvcache() || !options_.grouped_partitions().empty() ||
      (options_.enable_host_offload() && !options_.instance_is_decode())) {
    return false;
  }
  if (options_.enable_shared_kv_cache()) {
    return exceeds_total_capacity(sequence, sequence->num_prompt_tokens());
  }
  return ::xllm::exceeds_decode_capacity(
      sequence->num_prompt_tokens(), block_size(), num_blocks());
}

void BlockManagerPool::deallocate_without_cache(Sequence* sequence) {
  DCHECK(sequence != nullptr);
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

}  // namespace xllm
