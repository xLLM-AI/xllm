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

#include "core/kv_cache/manager/hierarchy_block_manager_pool.h"

#include <folly/executors/InlineExecutor.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/layout/cache_restore.h"
#include "core/kv_cache/manager/composite_block_manager.h"
#include "core/kv_cache/manager/host_cache_restore_coordinator.h"

namespace xllm {

namespace {

void finalize_host_blocks(bool publish,
                          std::vector<Block> host_blocks,
                          const std::vector<BlockType>& block_types,
                          const CompositeBlockManager& host_manager) {
  CHECK_EQ(host_blocks.size(), block_types.size());
  std::unordered_map<BlockType, std::vector<Block>> blocks_by_type;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    blocks_by_type[block_types[i]].emplace_back(std::move(host_blocks[i]));
  }

  for (auto& [type, blocks] : blocks_by_type) {
    BlockManager* leaf = host_manager.leaf_of(type);
    if (leaf == nullptr) {
      LOG(ERROR) << "Missing Host block manager for block type "
                 << static_cast<int32_t>(type);
      continue;
    }
    if (publish) {
      leaf->cache(blocks);
    }
    Block::release(std::move(blocks));
  }
}

bool append_prefetch_transfer(StoragePrefetchRequest& request,
                              BlockType type,
                              size_t block_index,
                              const KVCacheState& host_state) {
  const Slice<Block> blocks = host_state.blocks(type);
  if (block_index >= blocks.size() || !blocks[block_index].is_valid()) {
    return false;
  }
  request.transfer_infos.emplace_back(
      /*src_id=*/-1,
      /*dst_id=*/blocks[block_index].id(),
      blocks[block_index].get_immutable_hash_value(),
      TransferType::G2H,
      type);
  return true;
}

StoragePrefetchRequest build_prefetch_request(
    const Sequence& sequence,
    const CompositeBlockManager& host_manager) {
  const KVCacheState& host_state = sequence.host_kv_state();
  switch (host_manager.leaf_combination()) {
    case CompositeBlockManager::LeafCombination::FLAT_KV: {
      const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
      if (kv_blocks.empty()) {
        return {};
      }
      const size_t block_size =
          host_manager.leaf_of(BlockType::KV)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / block_size;
      if (base_units >= kv_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      request.units.reserve(kv_blocks.size() - base_units);
      request.transfer_infos.reserve(kv_blocks.size() - base_units);
      for (size_t unit = base_units; unit < kv_blocks.size(); ++unit) {
        if (!append_prefetch_transfer(
                request, BlockType::KV, unit, host_state)) {
          break;
        }
        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.gated_end = request.transfer_infos.size();
        prefetch_unit.end = prefetch_unit.gated_end;
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR: {
      const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
      const Slice<Block> linear_blocks = host_state.blocks(BlockType::LINEAR);
      if (kv_blocks.empty() || linear_blocks.empty()) {
        return {};
      }
      const size_t kv_block_size =
          host_manager.leaf_of(BlockType::KV)->block_size();
      const size_t unit_size =
          host_manager.leaf_of(BlockType::LINEAR)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / unit_size;
      if (base_units >= linear_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      const size_t unit_count = linear_blocks.size() - base_units;
      request.units.reserve(unit_count);
      request.transfer_infos.reserve(
          linear_blocks.size() * unit_size / kv_block_size -
          base_units * unit_size / kv_block_size + unit_count);
      for (size_t unit = base_units; unit < linear_blocks.size(); ++unit) {
        const size_t unit_begin = request.transfer_infos.size();
        const size_t kv_begin = unit * unit_size / kv_block_size;
        const size_t kv_end = (unit + 1) * unit_size / kv_block_size;
        for (size_t block_index = kv_begin; block_index < kv_end;
             ++block_index) {
          if (!append_prefetch_transfer(
                  request, BlockType::KV, block_index, host_state)) {
            break;
          }
        }
        if (request.transfer_infos.size() - unit_begin != kv_end - kv_begin) {
          request.transfer_infos.erase(
              request.transfer_infos.begin() + unit_begin,
              request.transfer_infos.end());
          break;
        }
        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.has_non_gated = true;
        prefetch_unit.gated_end = request.transfer_infos.size();
        if (linear_blocks[unit].is_valid()) {
          append_prefetch_transfer(
              request, BlockType::LINEAR, unit, host_state);
        }
        prefetch_unit.end = request.transfer_infos.size();
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::SWA_COMPRESSED: {
      const Slice<Block> c4_blocks = host_state.blocks(BlockType::C4);
      const Slice<Block> c128_blocks = host_state.blocks(BlockType::C128);
      if (c4_blocks.empty() || c128_blocks.empty()) {
        return {};
      }
      const BlockManager* swa_leaf = host_manager.leaf_of(BlockType::SWA);
      const size_t swa_block_size =
          swa_leaf == nullptr ? 0 : swa_leaf->block_size();
      const size_t c4_block_size =
          host_manager.leaf_of(BlockType::C4)->block_size();
      const size_t unit_size =
          host_manager.leaf_of(BlockType::C128)->block_size();
      const size_t base_units = host_state.shared_tokens_num() / unit_size;
      if (base_units >= c128_blocks.size()) {
        return {};
      }

      StoragePrefetchRequest request;
      const size_t units_per_request = c128_blocks.size() - base_units;
      const size_t window_span =
          swa_leaf == nullptr
              ? 0
              : std::min<size_t>(swa_leaf->options().swa_blocks_per_seq(),
                                 unit_size / swa_block_size);
      request.units.reserve(units_per_request);
      request.transfer_infos.reserve(
          units_per_request * (unit_size / c4_block_size + 1 + window_span));
      for (size_t unit = base_units; unit < c128_blocks.size(); ++unit) {
        const size_t unit_begin = request.transfer_infos.size();
        const size_t c4_begin = unit * unit_size / c4_block_size;
        const size_t c4_end = (unit + 1) * unit_size / c4_block_size;
        for (size_t block_index = c4_begin; block_index < c4_end;
             ++block_index) {
          if (!append_prefetch_transfer(
                  request, BlockType::C4, block_index, host_state)) {
            break;
          }
        }
        if (request.transfer_infos.size() - unit_begin != c4_end - c4_begin ||
            !append_prefetch_transfer(
                request, BlockType::C128, unit, host_state)) {
          request.transfer_infos.erase(
              request.transfer_infos.begin() + unit_begin,
              request.transfer_infos.end());
          break;
        }

        PrefetchUnit& prefetch_unit = request.units.emplace_back();
        prefetch_unit.has_non_gated = true;
        prefetch_unit.gated_end = request.transfer_infos.size();
        if (window_span != 0) {
          const size_t swa_end = (unit + 1) * unit_size / swa_block_size;
          const size_t swa_begin = swa_end - std::min(swa_end, window_span);
          for (size_t block_index = swa_begin; block_index < swa_end;
               ++block_index) {
            if (!append_prefetch_transfer(
                    request, BlockType::SWA, block_index, host_state)) {
              request.transfer_infos.erase(
                  request.transfer_infos.begin() + prefetch_unit.gated_end,
                  request.transfer_infos.end());
              break;
            }
          }
        }
        prefetch_unit.end = request.transfer_infos.size();
      }
      return request;
    }
    case CompositeBlockManager::LeafCombination::UNSUPPORTED:
      return {};
  }
  return {};
}

}  // namespace

HierarchyBlockManagerPool::HierarchyBlockManagerPool(
    const BlockManagerPool::Options& options,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
    int32_t dp_size,
    VmmKVPageAllocator* page_allocator,
    std::optional<PagedCachePartition> paged_partition,
    std::optional<RecurrentCachePartition> recurrent_partition)
    : BlockManagerPool(options,
                       dp_size,
                       page_allocator,
                       paged_partition,
                       recurrent_partition),
      transfer_coordinator_(std::move(transfer_coordinator)) {
  host_block_managers_.reserve(dp_size);

  for (int32_t i = 0; i < dp_size; ++i) {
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
      host_block_managers_.emplace_back(nullptr);
    } else {
      host_block_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
          std::move(host_partitions),
          composite->options(),
          CompositeBlockManager::CacheTier::HOST));
    }
  }

  storage_prefetch_disabled_.resize(host_block_managers_.size(), false);
  offload_block_pair_queues_.resize(host_block_managers_.size());
  host_cache_restore_coordinator_ =
      std::make_unique<HostCacheRestoreCoordinator>(
          block_managers_, host_block_managers_, transfer_coordinator_);
}

void HierarchyBlockManagerPool::quarantine_prefetch(Sequence* sequence,
                                                    int32_t dp_rank) {
  CHECK(sequence != nullptr);
  KVCacheState& host_state = sequence->host_kv_state();
  const auto* host_manager = host_block_managers_[dp_rank].get();
  if (host_manager == nullptr) {
    return;
  }
  size_t reserved_blocks = 0;
  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    reserved_blocks += host_state.blocks(type).size();
  }
  quarantined_prefetch_blocks_.reserve(quarantined_prefetch_blocks_.size() +
                                       reserved_blocks);
  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    std::vector<Block> blocks = host_state.take_blocks(type);
    for (Block& block : blocks) {
      if (block.is_valid()) {
        quarantined_prefetch_blocks_.emplace_back(std::move(block));
      }
    }
  }
  host_state.reset();
  sequence->clear_host_cache_match();
  storage_prefetch_disabled_[dp_rank] = true;
  LOG(ERROR)
      << "Mooncake prefetch interrupted without remote-write completion; "
         "reserved host blocks quarantined and storage prefetch disabled "
         "until restart: dp_rank="
      << dp_rank;
}

void HierarchyBlockManagerPool::deallocate(Sequence* sequence) {
  deallocate_sequence(sequence, /*cache_prefix=*/true);
}

void HierarchyBlockManagerPool::deallocate_without_cache(Sequence* sequence) {
  deallocate_sequence(sequence, /*cache_prefix=*/false);
}

void HierarchyBlockManagerPool::deallocate_sequence(Sequence* sequence,
                                                    bool cache_prefix) {
  DCHECK(sequence != nullptr);
  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  const bool cancelled_restore =
      host_cache_restore_coordinator_->cancel(sequence);

  auto* composite = block_managers_[dp_rank].get();
  if (cache_prefix && !cancelled_restore) {
    composite->publish_prefix(sequence);
    collect_offload_pairs(sequence);
  }

  // Sequence reset releases both tiers. Queued transfers retain their own
  // aliases until completion and retire through the same manager operation.
  sequence->reset();
}

void HierarchyBlockManagerPool::publish_prefix(Sequence* sequence) {
  if (host_cache_restore_coordinator_->is_restoring(sequence)) {
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  const int32_t dp_rank = get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  composite->publish_prefix(sequence);
}

void HierarchyBlockManagerPool::publish_prefix(Sequence* sequence,
                                               size_t num_tokens) {
  CHECK(sequence != nullptr);
  if (host_cache_restore_coordinator_->is_restoring(sequence)) {
    return;
  }
  if (!options_.enable_prefix_cache()) {
    return;
  }
  const int32_t dp_rank = get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  composite->publish_prefix(sequence, num_tokens);
}

void HierarchyBlockManagerPool::collect_offload_pairs(Sequence* sequence) {
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host_manager = host_block_managers_[dp_rank].get();
  if (!options_.enable_prefix_cache() || host_manager == nullptr ||
      host_cache_restore_coordinator_->is_restoring(sequence)) {
    return;
  }

  KVCacheState& hbm_state = sequence->kv_state();
  const size_t completed_tokens = hbm_state.kv_cache_tokens_num();
  KVCacheState& host_state = sequence->host_kv_state();
  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
    std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
    const size_t block_size = entry.leaf->block_size();
    if (type == BlockType::LINEAR) {
      if (!sequence->is_prefill_stage() || hbm_blocks->size() < 2) {
        continue;
      }
      const size_t checkpoint_count =
          hbm_state.num_cached_blocks(BlockType::LINEAR);
      if (checkpoint_count == 0 || checkpoint_count > host_blocks->size()) {
        continue;
      }
      const Block& hbm_block = hbm_blocks->front();
      Block& host_destination = (*host_blocks)[checkpoint_count - 1];
      if (!hbm_block.is_valid() || !host_destination.is_valid() ||
          host_destination.is_shared()) {
        continue;
      }
      host_destination.set_hash_value(hbm_block.get_immutable_hash_value());
      auto pair = std::make_shared<OffloadBlockPair>(
          OffloadBlockPair{/*src=*/hbm_block,
                           /*dst=*/std::move(host_destination),
                           /*block_type=*/BlockType::LINEAR});
      offload_block_pair_queues_[dp_rank].enqueue(std::move(pair));
      continue;
    }

    size_t completed_blocks = completed_tokens / block_size;
    const size_t num_lookahead_tokens =
        entry.leaf->options().num_lookahead_tokens();
    const bool needs_sequence_hash = !entry.supports_prefix_cache;
    Slice<XXH3Key> hashes;
    if (needs_sequence_hash) {
      hashes = sequence->block_hashes(static_cast<uint32_t>(block_size),
                                      num_lookahead_tokens);
      completed_blocks = std::min(completed_blocks, hashes.size());
    } else if (num_lookahead_tokens) {
      completed_blocks = std::min(
          completed_blocks,
          num_hash_blocks(num_lookahead_tokens,
                          sequence->hash_tokens(num_lookahead_tokens).size(),
                          block_size));
    }
    const size_t comparable_blocks =
        std::min({hbm_blocks->size(), host_blocks->size(), completed_blocks});
    // Cached HBM blocks have an extra prefix-cache reference.
    const uint32_t expected_hbm_refs = needs_sequence_hash ? 1 : 2;
    for (size_t i = 0; i < comparable_blocks; ++i) {
      Block& hbm_block = (*hbm_blocks)[i];
      Block& host_block = (*host_blocks)[i];
      if (hbm_block.ref_count() != expected_hbm_refs ||
          host_block.ref_count() != 1) {
        continue;
      }
      // Prefix-capable leaves already carry the hasher's identity stamp.
      // Decode SWA has no device stamp, so derive its Host/Store key from
      // the sequence for both ordinary and MTP hashers.
      host_block.set_hash_value(needs_sequence_hash
                                    ? hashes[i].data
                                    : hbm_block.get_immutable_hash_value());
      auto pair = std::make_shared<OffloadBlockPair>(
          OffloadBlockPair{/*src=*/hbm_block,
                           /*dst=*/std::move(host_block),
                           /*block_type=*/type});
      offload_block_pair_queues_[dp_rank].enqueue(std::move(pair));
    }
  }
}

HierarchyBlockManagerPool::~HierarchyBlockManagerPool() {
  CHECK_EQ(prefetching_requests_.load(std::memory_order_acquire), 0u)
      << "HierarchyBlockManagerPool destroyed with pending prefetch callbacks";
}

void HierarchyBlockManagerPool::set_prefetch_completion_callback(
    PrefetchCompletionCallback callback) {
  host_cache_restore_coordinator_->set_completion_callback(callback);
  bool has_pending_completion = false;
  PrefetchCompletionCallback callback_to_notify;
  {
    std::lock_guard<std::mutex> lock(prefetch_completion_mutex_);
    prefetch_completion_callback_ = std::move(callback);
    has_pending_completion = !prefetch_completions_.empty();
    if (has_pending_completion) {
      callback_to_notify = prefetch_completion_callback_;
    }
  }
  if (has_pending_completion && callback_to_notify) {
    callback_to_notify();
  }
}

void HierarchyBlockManagerPool::trim_host_cache(
    Sequence* sequence,
    const HostCacheRestorePoint& selected_restore) {
  CHECK(sequence != nullptr);
  get_dp_rank(sequence);
  host_cache_restore_coordinator_->trim(sequence, selected_restore);
}

bool HierarchyBlockManagerPool::allocate(Sequence* sequence,
                                         size_t num_tokens) {
  CHECK(sequence != nullptr);
  get_dp_rank(sequence);
  if (!host_cache_restore_coordinator_->allocate(sequence, num_tokens)) {
    return false;
  }
  collect_offload_pairs(sequence);
  return true;
}

bool HierarchyBlockManagerPool::needs_shared_reprobe(Sequence* sequence) const {
  return host_cache_restore_coordinator_->needs_probe(sequence);
}

void HierarchyBlockManagerPool::allocate_shared(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (host_cache_restore_coordinator_->needs_probe(sequence)) {
    get_dp_rank(sequence);
    host_cache_restore_coordinator_->allocate_shared(sequence);
  }
}

HostCacheRestorePoint HierarchyBlockManagerPool::select_host_cache_restore(
    Sequence* sequence,
    size_t max_copy_units) {
  CHECK(sequence != nullptr);
  get_dp_rank(sequence);
  return host_cache_restore_coordinator_->select_restore(sequence,
                                                         max_copy_units);
}

void HierarchyBlockManagerPool::prefetch_from_storage(
    std::shared_ptr<Request> request,
    PrefetchDoneCallback done) {
  CHECK(request != nullptr);
  CHECK(done != nullptr);
  if (!options_.enable_prefix_cache() || !options_.enable_kvcache_store() ||
      request->sequences().empty()) {
    done(std::move(request));
    return;
  }

  prefetching_requests_.fetch_add(1, std::memory_order_relaxed);
  const size_t sequence_count = request->sequences().size();
  auto remaining = sequence_count > 1
                       ? std::make_shared<std::atomic<size_t>>(sequence_count)
                       : nullptr;
  auto finish_sequence =
      [this, request, remaining, done = std::move(done)]() mutable {
        if (remaining &&
            remaining->fetch_sub(1, std::memory_order_acq_rel) != 1) {
          return;
        }
        done(std::move(request));
        const size_t previous =
            prefetching_requests_.fetch_sub(1, std::memory_order_acq_rel);
        CHECK_GT(previous, 0u);
      };
  for (const auto& prefill_sequence : request->sequences()) {
    Sequence* sequence = prefill_sequence.get();
    CHECK(sequence != nullptr);
    CHECK(!sequence->has_any_blocks())
        << "Mooncake prefetch admission requires an empty Sequence state.";

    const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
    if (storage_prefetch_disabled_[dp_rank] ||
        host_block_managers_[dp_rank] == nullptr) {
      finish_sequence();
      continue;
    }
    const auto* composite = block_managers_[dp_rank].get();
    const CompositeBlockManager::LeafCombination combination =
        composite->leaf_combination();
    auto* host_manager = host_block_managers_[dp_rank].get();
    const CompositeBlockManager::LegacyLeafMap& host_leaves =
        host_manager->leaf_entries();
    BlockType unit_type = BlockType::KV;
    if (combination == CompositeBlockManager::LeafCombination::SWA_COMPRESSED) {
      unit_type = BlockType::C128;
    } else if (combination ==
               CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
      unit_type = BlockType::LINEAR;
    }
    const auto unit_leaf = host_leaves.find(unit_type);
    CHECK(unit_leaf != host_leaves.end());
    const size_t unit_size = unit_leaf->second.leaf->block_size();
    if (unit_type == BlockType::LINEAR) {
      const auto kv_leaf = host_leaves.find(BlockType::KV);
      CHECK(kv_leaf != host_leaves.end());
      CHECK_EQ(unit_size % kv_leaf->second.leaf->block_size(), 0u);
    }
    size_t cacheable_tokens =
        DenseCacheRestore::prefix_limit(sequence->num_tokens());
    for (const auto& [type, entry] : host_leaves) {
      const size_t num_lookahead_tokens =
          entry.leaf->options().num_lookahead_tokens();
      const size_t block_size = entry.leaf->block_size();
      const size_t hashable_tokens =
          num_hash_blocks(num_lookahead_tokens,
                          sequence->hash_tokens(num_lookahead_tokens).size(),
                          block_size) *
          block_size;
      cacheable_tokens = std::min(cacheable_tokens, hashable_tokens);
    }
    const size_t target_tokens = (cacheable_tokens / unit_size) * unit_size;

    host_manager->allocate_shared_for_sequence(sequence);
    // Publish the Host prefix only after Store completion validates all units.
    sequence->host_kv_state().set_prefix_cache_matched(false);
    const size_t base_tokens = sequence->host_kv_state().kv_cache_tokens_num();

    for (const auto& [type, entry] : host_leaves) {
      entry.leaf->allocate_for_prefetch(sequence, target_tokens);
    }

    StoragePrefetchRequest storage_request =
        build_prefetch_request(*sequence, *host_manager);
    auto storage_request_ptr = std::make_shared<const StoragePrefetchRequest>(
        std::move(storage_request));
    const size_t unit_count = storage_request_ptr->units.size();

    auto finalize = [this,
                     request,
                     sequence,
                     dp_rank,
                     base_tokens,
                     combination,
                     unit_size,
                     unit_count,
                     finish_sequence](PrefetchSummary summary,
                                      bool workers_quiescent) mutable {
      PrefetchCompletionCallback completion_callback;
      {
        std::lock_guard<std::mutex> lock(prefetch_completion_mutex_);
        prefetch_completions_.emplace_back([this,
                                            request,
                                            sequence,
                                            dp_rank,
                                            base_tokens,
                                            combination,
                                            unit_size,
                                            unit_count,
                                            summary = std::move(summary),
                                            workers_quiescent,
                                            finish_sequence]() mutable {
          if (!workers_quiescent) {
            quarantine_prefetch(sequence, dp_rank);
          } else {
            auto* host_manager = host_block_managers_[dp_rank].get();
            KVCacheState& host_state = sequence->host_kv_state();
            const bool transfer_ok =
                unit_count == 0 || summary.gated_hits.size() == unit_count;
            const bool publish =
                transfer_ok && !request->finished() && !request->cancelled();
            if (!publish) {
              for (const auto& [type, entry] : host_manager->leaf_entries()) {
                std::vector<Block> blocks = host_state.take_blocks(type);
                entry.leaf->deallocate(blocks);
              }
              host_state.reset();
            } else {
              const size_t gated_units =
                  std::find(
                      summary.gated_hits.begin(), summary.gated_hits.end(), 0) -
                  summary.gated_hits.begin();
              size_t final_tokens = base_tokens;
              if (combination ==
                  CompositeBlockManager::LeafCombination::FLAT_KV) {
                final_tokens += gated_units * unit_size;
              } else {
                size_t required_non_gated_hits = 1;
                if (const BlockManager* swa =
                        host_manager->leaf_of(BlockType::SWA)) {
                  const size_t window_blocks =
                      swa->options().swa_blocks_per_seq();
                  required_non_gated_hits =
                      (window_blocks * swa->block_size() + unit_size - 1) /
                      unit_size;
                }
                size_t consecutive_non_gated_hits = required_non_gated_hits;
                const size_t inspect =
                    std::min(gated_units, summary.non_gated_hits.size());
                for (size_t index = 0; index < inspect; ++index) {
                  consecutive_non_gated_hits =
                      summary.non_gated_hits[index] != 0
                          ? consecutive_non_gated_hits + 1
                          : 0;
                  if (consecutive_non_gated_hits >= required_non_gated_hits) {
                    final_tokens = base_tokens + (index + 1) * unit_size;
                  }
                }
              }
              host_manager->trim_prefetch_blocks(*sequence, final_tokens);
              host_state.set_kv_cache_tokens_num(final_tokens);
              host_state.set_prefix_cache_matched();
            }
          }
          finish_sequence();
        });
        completion_callback = prefetch_completion_callback_;
      }
      if (completion_callback) {
        completion_callback();
      }
    };

    if (unit_count == 0) {
      finalize(PrefetchSummary{}, /*workers_quiescent=*/true);
      continue;
    }

    CHECK(transfer_coordinator_ != nullptr)
        << "Mooncake prefetch requires a KV cache transfer coordinator.";
    transfer_coordinator_->prefetch_from_storage(
        dp_rank,
        storage_request_ptr,
        [request]() { return request->finished() || request->cancelled(); },
        std::move(finalize));
  }
}

void HierarchyBlockManagerPool::drain_prefetch_completions() {
  std::deque<std::function<void()>> completed;
  {
    std::lock_guard<std::mutex> lock(prefetch_completion_mutex_);
    completed.swap(prefetch_completions_);
  }
  for (auto& finalize : completed) {
    finalize();
  }
  host_cache_restore_coordinator_->drain_completions();
}

void HierarchyBlockManagerPool::transfer_blocks(BatchGroup& batches) {
  host_cache_restore_coordinator_->dispatch(batches);

  transfer_offload_blocks();
}

void HierarchyBlockManagerPool::transfer_blocks() { transfer_offload_blocks(); }

bool HierarchyBlockManagerPool::has_pending_async_block_release() const {
  if (offload_transfers_.has_pending() ||
      host_cache_restore_coordinator_->has_pending()) {
    return true;
  }
  for (const OffloadBlockPairQueue& queue : offload_block_pair_queues_) {
    if (queue.size_approx() > 0) {
      return true;
    }
  }
  return false;
}

void HierarchyBlockManagerPool::transfer_offload_blocks() {
  for (size_t i = 0; i < offload_block_pair_queues_.size(); i++) {
    std::vector<BlockTransferInfo> transfer_infos;
    std::vector<Block> src_blocks;
    std::vector<Block> dst_blocks;
    std::vector<BlockType> block_types;

    std::shared_ptr<OffloadBlockPair> block_pair;
    while (offload_block_pair_queues_[i].try_dequeue(block_pair)) {
      src_blocks.emplace_back(std::move(block_pair->src));
      dst_blocks.emplace_back(std::move(block_pair->dst));
      transfer_infos.emplace_back(
          BlockTransferInfo(src_blocks.back().id(),
                            dst_blocks.back().id(),
                            dst_blocks.back().get_immutable_hash_value(),
                            TransferType::D2H2G));
      // Preserve the BlockType so the completion callback publishes to the
      // right host leaf. The transfer coordinator preserves this type while
      // dispatching to workers; the pool uses it to route publish/free.
      transfer_infos.back().block_type = block_pair->block_type;
      block_types.emplace_back(block_pair->block_type);
      block_pair.reset();
    }

    if (!transfer_infos.empty()) {
      std::shared_ptr<KVTransferTracker::Completion> completion =
          offload_transfers_.track();
      folly::collectAll(
          transfer_coordinator_->transfer_kv_blocks(i, transfer_infos))
          .via(&folly::InlineExecutor::instance())
          .thenValue([device_blocks = std::move(src_blocks),
                      host_blocks = std::move(dst_blocks),
                      block_types_vec = std::move(block_types),
                      host_manager = host_block_managers_[i].get()](
                         std::vector<folly::Try<uint32_t>>&& results) mutable {
            bool copy_ok = !results.empty();
            if (results.empty()) {
              LOG(ERROR) << "Offload copy returned no worker acknowledgements";
            }
            for (auto&& result : results) {
              if (result.hasException()) {
                LOG(ERROR) << "Offload RPC failed: "
                           << result.exception().what();
                copy_ok = false;
                continue;
              }
              if (result.value() != host_blocks.size()) {
                LOG(ERROR) << "Offload copy fail, expected "
                           << host_blocks.size() << ", got " << result.value();
                copy_ok = false;
              }
            }

            // Successful copies become visible in the Host prefix cache.
            // Failures publish nothing, but both paths release every reserved
            // Host id through its owning leaf.
            finalize_host_blocks(copy_ok,
                                 std::move(host_blocks),
                                 block_types_vec,
                                 *host_manager);

            // Keep the source aliases until Host publication has retained its
            // content metadata. Otherwise an eviction can race store_copy.
            Block::release(std::move(device_blocks));

            return 0;
          })
          .ensure([completion = std::move(completion)]() mutable {
            completion.reset();
          });
    }
  }
}

}  // namespace xllm
