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

#include "core/kv_cache/connector/host_kv_connector.h"

#include <folly/executors/InlineExecutor.h>

#include <algorithm>
#include <iterator>
#include <unordered_set>
#include <utility>

#include "core/framework/batch/batch_group.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"
#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"
#include "core/kv_cache/connector/prefill_restore_batch.h"
#include "core/kv_cache/manager/kv_cache_manager_options.h"

namespace xllm {

namespace {
using ProbeResult = CompositeBlockManager::ProbeResult;

ProbeResult* find_probe(std::vector<ProbeResult>& probes, BlockType type) {
  for (ProbeResult& probe : probes) {
    if (probe.type == type) {
      return &probe;
    }
  }
  return nullptr;
}

void trim_blocks_from_back(std::vector<Block>& blocks, size_t keep) {
  if (blocks.size() <= keep) {
    return;
  }
  std::vector<Block> dropped;
  dropped.reserve(blocks.size() - keep);
  for (size_t i = keep; i < blocks.size(); ++i) {
    dropped.emplace_back(std::move(blocks[i]));
  }
  blocks.resize(keep);
  Block::release(std::move(dropped));
}

struct PrefixMatch {
  size_t restore_tokens = 0;
  size_t hbm_tokens = 0;
  size_t host_tokens = 0;
  size_t copy_units = 0;
};

size_t dense_probe_tokens(const ProbeResult& probe) {
  return DenseCacheRestore(probe.leaf->block_size())
      .contiguous_tokens(probe.blocks.size(), [&](size_t index) {
        return probe.blocks[index].is_valid();
      });
}

PrefixMatch trim_shared_probes(
    CompositeBlockManager::LeafCombination combination,
    std::vector<ProbeResult>& hbm_probes,
    std::vector<ProbeResult>& host_probes,
    size_t prompt_tokens,
    size_t target_tokens) {
  PrefixMatch match;
  if (hbm_probes.empty() || host_probes.empty()) {
    return match;
  }

  const size_t max_prefix_tokens =
      DenseCacheRestore::prefix_limit(prompt_tokens);
  const size_t restore_limit = std::min(target_tokens, max_prefix_tokens);

  if (combination == CompositeBlockManager::LeafCombination::FLAT_KV) {
    ProbeResult* hbm_kv = find_probe(hbm_probes, BlockType::KV);
    ProbeResult* host_kv = find_probe(host_probes, BlockType::KV);
    CHECK(hbm_kv != nullptr && host_kv != nullptr);
    const size_t block_size = hbm_kv->leaf->block_size();
    CHECK_EQ(block_size, host_kv->leaf->block_size());
    const DenseCacheRestore history(block_size);
    const size_t hbm_tokens = dense_probe_tokens(*hbm_kv);
    const size_t host_tokens = dense_probe_tokens(*host_kv);
    match.restore_tokens = history.bounded_tokens(
        std::max(hbm_tokens, host_tokens), restore_limit);
    const size_t restore_blocks = match.restore_tokens / block_size;
    match.hbm_tokens = std::min(hbm_tokens, match.restore_tokens);
    match.host_tokens = std::min(host_tokens, match.restore_tokens);
    match.copy_units = (match.restore_tokens - match.hbm_tokens) / block_size;
    trim_blocks_from_back(hbm_kv->blocks, restore_blocks);
    return match;
  }

  CHECK(combination == CompositeBlockManager::LeafCombination::SWA_COMPRESSED);
  ProbeResult* hbm_swa = find_probe(hbm_probes, BlockType::SWA);
  ProbeResult* hbm_c4 = find_probe(hbm_probes, BlockType::C4);
  ProbeResult* hbm_c128 = find_probe(hbm_probes, BlockType::C128);
  ProbeResult* host_swa = find_probe(host_probes, BlockType::SWA);
  ProbeResult* host_c4 = find_probe(host_probes, BlockType::C4);
  ProbeResult* host_c128 = find_probe(host_probes, BlockType::C128);
  CHECK(hbm_swa != nullptr && hbm_c4 != nullptr && hbm_c128 != nullptr);
  CHECK(host_swa != nullptr && host_c4 != nullptr && host_c128 != nullptr);

  const size_t swa_block_size = hbm_swa->leaf->block_size();
  const size_t c128_block_size = hbm_c128->leaf->block_size();

  const size_t blocks_per_window =
      static_cast<size_t>(hbm_swa->leaf->options().swa_blocks_per_seq());

  const GroupedCacheRestore restore(
      c128_block_size, swa_block_size, blocks_per_window);
  auto match_swa_window = [&](const ProbeResult& swa, size_t token_limit) {
    return restore.select_tokens(
        token_limit, swa.blocks.size(), [&](size_t index) {
          return swa.blocks[index].is_valid();
        });
  };

  match.hbm_tokens = match_swa_window(*hbm_swa,
                                      std::min({dense_probe_tokens(*hbm_c4),
                                                dense_probe_tokens(*hbm_c128),
                                                restore_limit}));
  const size_t host_physical_tokens =
      match_swa_window(*host_swa,
                       std::min({dense_probe_tokens(*host_c4),
                                 dense_probe_tokens(*host_c128),
                                 prompt_tokens}));
  match.host_tokens = host_physical_tokens <= restore_limit
                          ? host_physical_tokens
                          : match_swa_window(*host_swa, restore_limit);
  match.restore_tokens = std::max(match.hbm_tokens, match.host_tokens);
  match.copy_units =
      (match.restore_tokens - match.hbm_tokens) / c128_block_size;

  trim_blocks_from_back(hbm_swa->blocks, match.hbm_tokens / swa_block_size);
  trim_blocks_from_back(hbm_c4->blocks,
                        match.hbm_tokens / hbm_c4->leaf->block_size());
  trim_blocks_from_back(hbm_c128->blocks, match.hbm_tokens / c128_block_size);
  trim_blocks_from_back(host_swa->blocks,
                        host_physical_tokens / swa_block_size);
  trim_blocks_from_back(host_c4->blocks,
                        host_physical_tokens / host_c4->leaf->block_size());
  trim_blocks_from_back(host_c128->blocks,
                        host_physical_tokens / c128_block_size);
  return match;
}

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

}  // namespace

HostKVConnector::HostKVConnector(
    MultiDPGroupBlockManager& device_managers,
    const KVCacheManagerOptions& options,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : device_managers_(device_managers),
      transfer_coordinator_(std::move(transfer_coordinator)),
      inflight_loads_(device_managers.size()),
      pending_writes_(device_managers.size()),
      layerwise_host_offload_(options.layerwise_host_offload()) {
  const size_t host_pool_count =
      options.share_fabric_host_storage() ? 1 : device_managers.size();
  host_managers_.reserve(host_pool_count);

  std::map<BlockType, uint32_t> host_capacities =
      options.host_num_blocks_by_type();
  if (host_capacities.empty() && options.host_num_blocks() > 0) {
    host_capacities.emplace(BlockType::KV, options.host_num_blocks());
  }

  for (size_t i = 0; i < host_pool_count; ++i) {
    CompositeBlockManager::PartitionMap host_partitions;
    auto& composite = device_managers.at(i);
    const CompositeBlockManager::LeafCombination combination =
        composite.leaf_combination();
    switch (combination) {
      case CompositeBlockManager::LeafCombination::FLAT_KV:
      case CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR:
      case CompositeBlockManager::LeafCombination::SWA_COMPRESSED:
        break;
      case CompositeBlockManager::LeafCombination::UNSUPPORTED:
        CHECK(!options.enable_prefix_cache())
            << "Unsupported prefix-cache leaf combination";
        break;
    }
    const CompositeBlockManager::LegacyLeafMap& device_leaves =
        composite.leaf_entries();
    for (const auto& [type, num_blocks] : host_capacities) {
      const auto device_leaf_it = device_leaves.find(type);
      if (device_leaf_it == device_leaves.end() || num_blocks == 0) {
        continue;
      }
      BlockManager::Options host_options =
          device_leaf_it->second.leaf->options();
      host_options.num_blocks(num_blocks)
          .enable_vmm_kvcache(false)
          .enable_disagg_pd(options.enable_disagg_pd())
          .enable_kvcache_store(options.enable_kvcache_store())
          .enable_host_offload(options.enable_host_offload());
      if (host_options.event_journal()) {
        KVCacheEventScope scope = host_options.event_scope();
        scope.medium = "cpu";
        if (options.share_fabric_host_storage()) {
          scope.shared_dp_size = static_cast<int32_t>(device_managers.size());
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
      host_managers_.emplace_back(nullptr);
    } else {
      host_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
          std::move(host_partitions),
          composite.options(),
          CompositeBlockManager::CacheTier::HOST));
    }
  }
}

HostKVConnector::~HostKVConnector() {
  // The scheduler may already have released the requests. Retire late loads
  // without publishing through their borrowed Sequence pointers.
  loading_sequences_.clear();
  transfers_.wait();
  drain_completions();
  for (auto& queue : pending_writes_) {
    std::shared_ptr<HostPrefixWrite> pair;
    while (queue.try_dequeue(pair)) {
      std::vector<Block> abandoned;
      abandoned.reserve(2);
      abandoned.emplace_back(std::move(pair->src));
      abandoned.emplace_back(std::move(pair->dst));
      Block::release(std::move(abandoned));
      pair.reset();
    }
  }
}

void HostKVConnector::prepare_transfers(
    Sequence* sequence,
    size_t num_tokens,
    size_t restore_tokens,
    const std::map<BlockType, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  auto* host = host_manager(sequence->dp_rank());
  if (host != nullptr && !host->allocate_sequence(sequence, num_tokens)) {
    host->release_out_of_window_for_sequence(sequence);
  }
  prepare_load(sequence, restore_tokens, previous_device_cached_blocks, batch);
  save(sequence,
       /*defer_checkpoint=*/layerwise_host_offload_ &&
           sequence->is_prefill_stage());
}

bool HostKVConnector::has_pending() const {
  if (transfers_.has_pending() ||
      std::any_of(host_restore_leases_.begin(),
                  host_restore_leases_.end(),
                  [](const auto& lease) { return !lease.expired(); })) {
    return true;
  }
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    if (!completed_loads_.empty() || !completed_writes_.empty()) {
      return true;
    }
  }
  return std::any_of(pending_writes_.begin(),
                     pending_writes_.end(),
                     [](const auto& queue) { return queue.size_approx() > 0; });
}

void HostKVConnector::set_completion_callback(CompletionCallback callback) {
  CompletionCallback notify;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completion_callback_ = std::move(callback);
    if (!completed_loads_.empty() || !completed_writes_.empty()) {
      notify = completion_callback_;
    }
  }
  if (notify) {
    notify();
  }
}

void HostKVConnector::drain_completions() {
  std::deque<LoadCompletion> loads;
  std::deque<WriteCompletion> writes;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    loads.swap(completed_loads_);
    writes.swap(completed_writes_);
  }
  for (const LoadCompletion& completion : loads) {
    complete_load(completion);
  }
  for (WriteCompletion& result : writes) {
    finalize_host_blocks(result.success,
                         std::move(result.host_blocks),
                         result.block_types,
                         *host_manager(result.dp_rank));
    result.lease.reset();
  }
}

void HostKVConnector::release_match(Sequence* sequence) {
  CHECK(sequence != nullptr);
  KVCacheState& host_state = sequence->host_kv_state();
  host_state.reset();
  sequence->clear_host_cache_match();
}

void HostKVConnector::trim(Sequence* sequence,
                           const HostCacheRestorePoint& selected_restore) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = sequence->dp_rank();
  const size_t restore_tokens = selected_restore.restore_target_tokens;
  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const size_t matched_tokens = sequence->kv_cache_tokens_num();
  CHECK_LE(hbm_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, matched_tokens);

  const auto& composite = device_managers_.at(dp_rank);
  for (const auto& [type, entry] : composite.leaf_entries()) {
    if (type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
      continue;
    }
    const size_t block_size = entry.leaf->block_size();
    const size_t keep = restore_tokens / block_size;
    host_state.set_num_cached_blocks(
        type, std::min(host_state.num_cached_blocks(type), keep));
    const Slice<Block> current = hbm_state.blocks(type);
    if (current.size() <= keep) {
      continue;
    }

    const size_t shared = std::min(hbm_state.shared_blocks_num(type), keep);
    const size_t cached = std::min(hbm_state.num_cached_blocks(type), keep);
    std::vector<Block> blocks = std::move(*hbm_state.mutable_blocks(type));
    trim_blocks_from_back(blocks, keep);
    if (blocks.empty()) {
      hbm_state.erase_blocks(type);
    } else {
      hbm_state.replace_composite_blocks(
          type, std::move(blocks), shared, cached);
    }
  }

  host_state.set_kv_cache_tokens_num(
      std::min(host_state.kv_cache_tokens_num(), restore_tokens));
  sequence->set_host_cache_restore(restore_tokens, selected_restore.copy_units);
}

void HostKVConnector::prepare_load(
    Sequence* sequence,
    size_t restore_tokens,
    const std::map<BlockType, size_t>& previous_device_cached_blocks,
    PrefillRestoreBatch* batch) {
  const int32_t dp_rank = sequence->dp_rank();
  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const auto* host = host_manager(dp_rank);
  const bool already_restoring = is_loading(sequence);
  std::vector<Block> restore_blocks;
  std::vector<BlockTransferInfo> mappings;
  if (host != nullptr && !already_restoring) {
    const size_t host_cached_tokens = host_state.kv_cache_tokens_num();
    const size_t hbm_cached_tokens = hbm_state.kv_cache_tokens_num();
    if (host_cached_tokens > hbm_cached_tokens) {
      const auto queue_restore =
          [&](const Block& host_block, Block& hbm_block, BlockType type) {
            hbm_block.set_hash_value(host_block.get_immutable_hash_value());
            mappings.emplace_back(host_block.id(),
                                  hbm_block.id(),
                                  host_block.get_immutable_hash_value(),
                                  TransferType::H2D,
                                  type);
            restore_blocks.emplace_back(host_block);
            restore_blocks.emplace_back(hbm_block);
          };
      for (const auto& [type, entry] : host->leaf_entries()) {
        if (type == BlockType::LINEAR) {
          std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
          std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
          const size_t checkpoint_count =
              host_cached_tokens / entry.leaf->block_size();
          CHECK_GT(checkpoint_count, 0u);
          CHECK_LE(checkpoint_count, host_blocks->size());
          CHECK(!hbm_blocks->empty());
          const Block& host_source = (*host_blocks)[checkpoint_count - 1];
          CHECK(host_source.is_valid());
          CHECK(hbm_blocks->back().is_valid());
          CHECK(!hbm_blocks->back().is_shared());
          if (hbm_blocks->size() > 1) {
            // The Host checkpoint supersedes the older HBM read source.
            std::vector<Block> superseded_blocks;
            superseded_blocks.reserve(hbm_blocks->size() - 1);
            for (auto it = hbm_blocks->begin(); it != hbm_blocks->end() - 1;
                 ++it) {
              superseded_blocks.emplace_back(std::move(*it));
            }
            hbm_blocks->erase(hbm_blocks->begin(), hbm_blocks->end() - 1);
            Block::release(std::move(superseded_blocks));
          }
          hbm_state.set_shared_blocks_num(type, 0);
          hbm_state.set_num_cached_blocks(type, checkpoint_count);
          Block& restore_block = hbm_blocks->back();
          queue_restore(host_source, restore_block, type);
          continue;
        }

        const size_t block_size = entry.leaf->block_size();
        std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
        std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
        const auto hbm_matched_it = previous_device_cached_blocks.find(type);
        const size_t begin_block =
            hbm_matched_it == previous_device_cached_blocks.end()
                ? 0
                : hbm_matched_it->second;
        const size_t host_matched_blocks = host_state.num_cached_blocks(type);
        const size_t end_block = std::min({host_cached_tokens / block_size,
                                           host_matched_blocks,
                                           host_blocks->size(),
                                           hbm_blocks->size()});
        if (end_block > begin_block) {
          restore_blocks.reserve(restore_blocks.size() +
                                 2 * (end_block - begin_block));
          mappings.reserve(mappings.size() + end_block - begin_block);
        }
        for (size_t block_index = begin_block; block_index < end_block;
             ++block_index) {
          Block& host_block = (*host_blocks)[block_index];
          Block& hbm_block = (*hbm_blocks)[block_index];
          if (!hbm_block.is_valid() || !host_block.is_valid()) {
            continue;
          }
          // Shared Host sources can restore multiple private HBM destinations.
          // Reference counts do not indicate whether a destination is
          // initialized.
          queue_restore(host_block, hbm_block, type);
          if (batch) {
            batch->record(*sequence, type, block_index, hbm_block);
          }
        }
      }
    }
  }
  auto lease = sequence->retain_host_restore_blocks(std::move(restore_blocks));
  if (lease != nullptr) {
    loading_sequences_.emplace(
        sequence, SequenceLoad{restore_tokens, lease, std::move(mappings)});
    std::erase_if(host_restore_leases_,
                  [](const auto& prior) { return prior.expired(); });
    host_restore_leases_.reserve(host_restore_leases_.size() + 1);
    host_restore_leases_.emplace_back(lease);
  }
  CHECK_GE(hbm_state.current_max_tokens_capacity(), restore_tokens);
  hbm_state.set_kv_cache_tokens_num(restore_tokens);
  sequence->clear_host_cache_match();
}

void HostKVConnector::match(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (!needs_match(sequence)) {
    return;
  }

  const int32_t dp_rank = sequence->dp_rank();
  auto& composite = device_managers_.at(dp_rank);
  if (sequence->stage() == SequenceStage::DECODE) {
    composite.allocate_shared_for_sequence(sequence);
    return;
  }

  KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  auto* host = host_manager(dp_rank);
  if (host == nullptr) {
    if (!hbm_state.prefix_cache_matched()) {
      composite.allocate_shared_for_sequence(sequence);
    }
    host_state.set_prefix_cache_matched();
    sequence->clear_host_cache_match();
    return;
  }

  if (composite.leaf_combination() ==
      CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
    if (!hbm_state.prefix_cache_matched()) {
      composite.allocate_shared_for_sequence(sequence);
    }
    if (!host_state.prefix_cache_matched()) {
      host->allocate_shared_for_sequence(sequence);
    }
    host_state.set_prefix_cache_matched();

    const size_t hbm_tokens = hbm_state.kv_cache_tokens_num();
    const size_t host_tokens = host_state.kv_cache_tokens_num();
    sequence->clear_host_cache_match();
    if (host_tokens > hbm_tokens) {
      const size_t copy_unit_tokens =
          composite.leaf_of(BlockType::KV)->block_size();
      sequence->set_host_cache_match(
          host_tokens, (host_tokens - hbm_tokens) / copy_unit_tokens);
    }
    return;
  }

  std::vector<ProbeResult> hbm_probes;
  std::vector<ProbeResult> host_probes;

  if (hbm_state.prefix_cache_matched()) {
    for (const auto& [type, entry] : composite.leaf_entries()) {
      if (!entry.supports_prefix_cache) {
        continue;
      }
      hbm_probes.emplace_back(
          ProbeResult{type, entry.leaf, hbm_state.take_blocks(type)});
    }
  } else {
    hbm_probes = composite.probe_prefix_cache(*sequence);
  }

  if (host_state.prefix_cache_matched()) {
    for (const auto& [type, entry] : host->leaf_entries()) {
      if (!entry.supports_prefix_cache) {
        continue;
      }
      host_probes.emplace_back(
          ProbeResult{type, entry.leaf, host_state.take_blocks(type)});
    }
  } else {
    host_probes = host->probe_prefix_cache(*sequence);
  }

  const PrefixMatch match = trim_shared_probes(composite.leaf_combination(),
                                               hbm_probes,
                                               host_probes,
                                               sequence->tokens().size(),
                                               sequence->num_tokens());
  VLOG(1) << "[HostCache][PrefixMatch] sequence_id=" << sequence->seq_id()
          << " hbm_tokens=" << match.hbm_tokens
          << " host_tokens=" << match.host_tokens;

  sequence->clear_host_cache_match();
  for (ProbeResult& probe : host_probes) {
    host_state.mount_composite_shared(probe.type, std::move(probe.blocks));
  }
  host_state.incr_kv_cache_tokens_num_up_to(match.host_tokens);

  for (ProbeResult& probe : hbm_probes) {
    hbm_state.mount_composite_shared(probe.type, std::move(probe.blocks));
  }
  CHECK_LE(hbm_state.kv_cache_tokens_num(), match.hbm_tokens);
  CHECK_GE(hbm_state.current_max_tokens_capacity(), match.hbm_tokens);
  hbm_state.set_kv_cache_tokens_num(match.hbm_tokens);
  CompositeBlockManager::release_probes(hbm_probes);
  CompositeBlockManager::release_probes(host_probes);
  hbm_state.set_prefix_cache_matched();
  host_state.set_prefix_cache_matched();

  if (match.restore_tokens > match.hbm_tokens) {
    sequence->set_host_cache_match(match.restore_tokens, match.copy_units);
  }
}

HostCacheRestorePoint HostKVConnector::select_load(
    Sequence* sequence,
    size_t max_copy_units,
    const PrefillRestoreSources* sources) const {
  if (!sources) {
    return fit_load(sequence, max_copy_units);
  }
  auto selected = fit_load(sequence, std::numeric_limits<size_t>::max());
  while (selected.copy_units > 0) {
    const size_t shared =
        sources->shared_units(*sequence,
                              device_managers_.at(sequence->dp_rank()),
                              selected.restore_target_tokens);
    selected.copy_units -= std::min(selected.copy_units, shared);
    if (selected.copy_units <= max_copy_units) {
      break;
    }
    // A shorter SWA restore can need a different window of pages.
    selected = fit_load(sequence, max_copy_units + shared);
  }
  return selected;
}

HostCacheRestorePoint HostKVConnector::fit_load(Sequence* sequence,
                                                size_t max_copy_units) const {
  CHECK(sequence != nullptr);
  const size_t restore_tokens = sequence->kv_cache_tokens_num();

  const int32_t dp_rank = sequence->dp_rank();
  const auto& composite = device_managers_.at(dp_rank);
  const bool is_swa_compressed =
      composite.leaf_combination() ==
      CompositeBlockManager::LeafCombination::SWA_COMPRESSED;
  const BlockType unit_type =
      is_swa_compressed ? BlockType::C128 : BlockType::KV;
  const auto unit_leaf = composite.leaf_entries().find(unit_type);
  CHECK(unit_leaf != composite.leaf_entries().end());
  const size_t copy_unit_tokens = unit_leaf->second.leaf->block_size();
  const size_t restore_units = restore_tokens / copy_unit_tokens;
  const size_t hbm_cached_units = std::min(
      sequence->kv_state().num_cached_blocks(unit_type), restore_units);
  const size_t full_copy_units = restore_units - hbm_cached_units;
  if (full_copy_units == 0) {
    return HostCacheRestorePoint{/*restore_target_tokens=*/restore_tokens,
                                 /*copy_units=*/0};
  }

  const DenseCacheRestore history(copy_unit_tokens);
  size_t selected_tokens =
      history.budgeted_tokens(restore_tokens, hbm_cached_units, max_copy_units);
  size_t selected_copy_units =
      selected_tokens / copy_unit_tokens - hbm_cached_units;

  if (composite.leaf_combination() ==
      CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) {
    const size_t checkpoint_stride =
        composite.leaf_of(BlockType::LINEAR)->block_size();
    const Slice<Block> checkpoints =
        sequence->host_kv_state().blocks(BlockType::LINEAR);
    const RecurrentCacheRestore recurrent(checkpoint_stride, copy_unit_tokens);
    selected_tokens =
        std::max(hbm_cached_units * copy_unit_tokens,
                 recurrent.select_tokens(
                     selected_tokens, checkpoints.size(), [&](size_t index) {
                       return checkpoints[index].is_valid();
                     }));
    return HostCacheRestorePoint{
        /*restore_target_tokens=*/selected_tokens,
        /*copy_units=*/selected_tokens / copy_unit_tokens - hbm_cached_units};
  }

  if (!is_swa_compressed) {
    return HostCacheRestorePoint{/*restore_target_tokens=*/selected_tokens,
                                 /*copy_units=*/selected_copy_units};
  }

  const auto swa_leaf = composite.leaf_entries().find(BlockType::SWA);
  CHECK(swa_leaf != composite.leaf_entries().end());
  const size_t swa_block_size = swa_leaf->second.leaf->block_size();
  const size_t blocks_per_window = static_cast<size_t>(
      swa_leaf->second.leaf->options().swa_blocks_per_seq());
  const Slice<Block> host_swa =
      sequence->host_kv_state().blocks(BlockType::SWA);
  selected_tokens =
      GroupedCacheRestore(copy_unit_tokens, swa_block_size, blocks_per_window)
          .select_tokens(
              selected_tokens,
              host_swa.size(),
              [&](size_t index) { return host_swa[index].is_valid(); },
              /*resident_tokens=*/hbm_cached_units * copy_unit_tokens);
  selected_copy_units = selected_tokens / copy_unit_tokens - hbm_cached_units;

  return HostCacheRestorePoint{/*restore_target_tokens=*/selected_tokens,
                               /*copy_units=*/selected_copy_units};
}

bool HostKVConnector::needs_match(Sequence* sequence) const {
  if (!device_managers_.at(0).options().enable_prefix_cache() ||
      sequence == nullptr) {
    return false;
  }
  // Decode only has a device cache.  Prefill may enter with Host already
  // matched by Mooncake, so the tier completion flags, rather than block
  // presence, define whether another probe is needed.
  KVCacheState& hbm_state = sequence->kv_state();
  if (sequence->stage() == SequenceStage::DECODE) {
    return !hbm_state.prefix_cache_matched();
  }
  if (!hbm_state.prefix_cache_matched()) {
    return true;
  }
  // A Host match released after an HBM allocation failure may be re-probed
  // while HBM still contains only its immutable prefix aliases. Once forward
  // has advanced beyond that prefix, re-probing would detach computed DSV4
  // SWA/C4/C128 blocks and replace the cursor with a shorter cache match.
  if (hbm_state.kv_cache_tokens_num() > hbm_state.shared_tokens_num()) {
    return false;
  }
  return !sequence->host_kv_state().prefix_cache_matched();
}

void HostKVConnector::complete_load(const LoadCompletion& completion) {
  CHECK(completion.success)
      << "Host KV restore failed: dp_rank=" << completion.dp_rank
      << ", batch_id=" << completion.batch_id;
  auto& per_dp = inflight_loads_[completion.dp_rank];
  auto batch = per_dp.find(completion.batch_id);
  CHECK(batch != per_dp.end());
  std::vector<LoadingSequence> restored = std::move(batch->second);
  per_dp.erase(batch);
  auto& composite = device_managers_.at(completion.dp_rank);
  for (const LoadingSequence& restore : restored) {
    auto active = loading_sequences_.find(restore.sequence);
    if (active == loading_sequences_.end() ||
        active->second.lease.lock() != restore.lease) {
      continue;
    }
    loading_sequences_.erase(active);
    // Input construction can already have advanced the cursor for an
    // unfinished forward while schedule overlap drains this completion.
    composite.publish_prefix_up_to(restore.sequence, restore.restore_tokens);
  }
}

void HostKVConnector::submit_loads(
    int32_t dp_rank,
    uint64_t batch_id,
    std::vector<BlockTransferInfo> transfer_infos,
    std::vector<LoadingSequence> restoring) {
  CHECK(transfer_coordinator_ != nullptr);
  const bool inserted = inflight_loads_[dp_rank]
                            .try_emplace(batch_id, std::move(restoring))
                            .second;
  CHECK(inserted) << "Duplicate Host restore batch id " << batch_id;

  std::shared_ptr<KVTransferTracker::Completion> tracked = transfers_.track();
  const size_t expected_count = transfer_infos.size();
  folly::collectAll(transfer_coordinator_->transfer_kv_blocks(
                        dp_rank, batch_id, transfer_infos))
      .via(&folly::InlineExecutor::instance())
      .thenValue([this, dp_rank, batch_id, expected_count](
                     std::vector<folly::Try<uint32_t>>&& results) {
        const bool success =
            !results.empty() &&
            std::all_of(results.begin(),
                        results.end(),
                        [expected_count](const auto& result) {
                          return result.hasValue() &&
                                 result.value() == expected_count;
                        });
        CHECK(success) << "Host KV restore failed: dp_rank=" << dp_rank
                       << ", batch_id=" << batch_id;
        CompletionCallback notify;
        {
          std::lock_guard<std::mutex> lock(completion_mutex_);
          completed_loads_.emplace_back(
              LoadCompletion{dp_rank, batch_id, success});
          notify = completion_callback_;
        }
        if (notify) {
          notify();
        }
      })
      .ensure([tracked = std::move(tracked)]() mutable { tracked.reset(); });
}

bool HostKVConnector::is_loading(Sequence* sequence) const {
  return loading_sequences_.contains(sequence);
}

bool HostKVConnector::cancel_load(Sequence* sequence) {
  return loading_sequences_.erase(sequence) != 0;
}

void HostKVConnector::submit_for_batch(BatchGroup& batches) {
  if (loading_sequences_.empty() && !layerwise_host_offload_) {
    return;
  }
  for (size_t rank = 0; rank < batches.size(); ++rank) {
    Batch& batch = batches[rank];
    if (layerwise_host_offload_) {
      prepare_prefill_writeback(static_cast<int32_t>(rank), batch);
    }
    std::vector<BlockTransferInfo> mappings;
    std::vector<LoadingSequence> restoring;
    for (Sequence* sequence : batch.sequence_plan().sequences()) {
      auto it = loading_sequences_.find(sequence);
      if (it == loading_sequences_.end() || it->second.mappings.empty()) {
        continue;
      }
      SequenceLoad& load = it->second;
      auto lease = load.lease.lock();
      CHECK(lease != nullptr);
      restoring.emplace_back(
          LoadingSequence{sequence, load.restore_tokens, std::move(lease)});
      if (mappings.empty()) {
        mappings.swap(load.mappings);
      } else {
        mappings.insert(mappings.end(),
                        std::make_move_iterator(load.mappings.begin()),
                        std::make_move_iterator(load.mappings.end()));
        load.mappings.clear();
      }
    }
    if (!mappings.empty()) {
      if (restoring.size() > 1) {
        // Each sequence carries a complete mapping until the batch is final:
        // the original donor may be cancelled or omitted before submission.
        std::unordered_map<BlockType, std::unordered_set<int32_t>> destinations;
        std::erase_if(mappings, [&](const BlockTransferInfo& mapping) {
          return !destinations[mapping.block_type]
                      .insert(mapping.dst_block_id)
                      .second;
        });
      }
      VLOG(1) << "[HostKV][BatchRestore] batch_id=" << batch.batch_id()
              << " dp_rank=" << rank << " sequences=" << restoring.size()
              << " mappings=" << mappings.size();
      batch.require_host_restore();
      submit_loads(static_cast<int32_t>(rank),
                   batch.batch_id(),
                   std::move(mappings),
                   std::move(restoring));
    }
  }
}

void HostKVConnector::prepare_prefill_writeback(int32_t dp_rank, Batch& batch) {
  const auto* host = host_manager(dp_rank);
  if (!host || !host->options().enable_prefix_cache()) {
    return;
  }
  std::vector<HostWritebackBlock> mappings;
  std::vector<Block> sources;
  WriteCompletion write{dp_rank, /*success=*/true, {}, {}, nullptr};
  for (size_t row = 0; row < batch.sequence_plan().size(); ++row) {
    const auto [seq, budget] = batch.sequence_plan()[row];
    if (!seq->is_prefill_stage() || seq->is_graph_warmup()) {
      continue;
    }
    const auto& device = seq->kv_state();
    auto& staging = seq->host_kv_state();
    const size_t ready = device.kv_cache_tokens_num();
    const size_t end =
        std::min<size_t>(seq->num_prompt_tokens(), ready + budget);
    for (const auto& [type, entry] : host->leaf_entries()) {
      const auto pages = device.blocks(type);
      auto& slots = *staging.mutable_blocks(type);
      if (slots.empty() || pages.empty()) {
        continue;
      }
      const size_t width = entry.leaf->block_size();
      const auto claim = [&](size_t index,
                             const Block& source,
                             const uint8_t* hash) {
        Block& slot = slots[index];
        if (!source.is_valid() || slot.ref_count() != 1) {
          return;
        }
        slot.set_hash_value(hash);
        mappings.emplace_back(HostWritebackBlock{source.id(), slot.id(), type});
        sources.emplace_back(source);
        write.host_blocks.emplace_back(std::move(slot));
        write.block_types.emplace_back(type);
      };
      if (type == BlockType::LINEAR) {
        // This checkpoint belongs to the previous chunk. With no spare device
        // slot the current forward overwrites its only live copy.
        if (ready == 0 || ready % width != 0 || is_loading(seq)) {
          continue;
        }
        const size_t checkpoint = ready / width;
        if (checkpoint > slots.size() ||
            slots[checkpoint - 1].ref_count() != 1) {
          continue;
        }
        seq->update_linear_state_hashes(width);
        claim(checkpoint - 1,
              pages.front(),
              seq->linear_state_hashes()[checkpoint - 1].data);
        continue;
      }
      const auto hashes = seq->block_hashes(
          width, entry.leaf->options().num_lookahead_tokens());
      const size_t count =
          std::min({end / width, pages.size(), slots.size(), hashes.size()});
      for (size_t i = ready / width; i < count; ++i) {
        claim(i, pages[i], hashes[i].data);
      }
    }
  }
  if (mappings.empty()) {
    return;
  }
  // Keep both endpoints until a real forward result has been collected. A
  // discarded, unexecuted batch only releases its reservation.
  write.lease = std::make_shared<KVCacheBlockLease>(std::move(sources));
  VLOG(1) << "[HostKV][PrefillWriteback] batch_id=" << batch.batch_id()
          << " dp_rank=" << dp_rank << " mappings=" << mappings.size();
  batch.set_host_writeback(
      std::move(mappings),
      [this, write = std::move(write), tracked = transfers_.track()]() mutable {
        std::lock_guard lock(completion_mutex_);
        completed_writes_.emplace_back(std::move(write));
      });
}

void HostKVConnector::save(Sequence* sequence, bool defer_checkpoint) {
  if (is_loading(sequence)) {
    return;
  }
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host = host_manager(dp_rank);
  if (host == nullptr || !host->options().enable_prefix_cache()) {
    return;
  }

  KVCacheState& hbm_state = sequence->kv_state();
  const size_t completed_tokens = hbm_state.kv_cache_tokens_num();
  KVCacheState& host_state = sequence->host_kv_state();
  for (const auto& [type, entry] : host->leaf_entries()) {
    std::vector<Block>* hbm_blocks = hbm_state.mutable_blocks(type);
    std::vector<Block>* host_blocks = host_state.mutable_blocks(type);
    const size_t block_size = entry.leaf->block_size();
    if (type == BlockType::LINEAR) {
      if (defer_checkpoint || !sequence->is_prefill_stage() ||
          hbm_blocks->size() < 2) {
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
      auto pair = std::make_shared<HostPrefixWrite>(
          HostPrefixWrite{/*src=*/hbm_block,
                          /*dst=*/std::move(host_destination),
                          /*block_type=*/BlockType::LINEAR});
      pending_writes_[dp_rank].enqueue(std::move(pair));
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
      auto pair = std::make_shared<HostPrefixWrite>(
          HostPrefixWrite{/*src=*/hbm_block,
                          /*dst=*/std::move(host_block),
                          /*block_type=*/type});
      pending_writes_[dp_rank].enqueue(std::move(pair));
    }
  }
}

void HostKVConnector::submit_pending() {
  for (size_t rank = 0; rank < pending_writes_.size(); ++rank) {
    const size_t queued = pending_writes_[rank].size_approx();
    std::vector<BlockTransferInfo> transfer_infos;
    std::vector<Block> retained_blocks;
    std::vector<Block> host_blocks;
    std::vector<BlockType> block_types;
    transfer_infos.reserve(queued);
    retained_blocks.reserve(queued * 2);
    host_blocks.reserve(queued);
    block_types.reserve(queued);
    std::shared_ptr<HostPrefixWrite> pair;
    while (pending_writes_[rank].try_dequeue(pair)) {
      transfer_infos.emplace_back(pair->src.id(),
                                  pair->dst.id(),
                                  pair->dst.get_immutable_hash_value(),
                                  TransferType::D2H2G,
                                  pair->block_type);
      block_types.emplace_back(pair->block_type);
      retained_blocks.emplace_back(std::move(pair->src));
      retained_blocks.emplace_back(pair->dst);
      host_blocks.emplace_back(std::move(pair->dst));
      pair.reset();
    }
    if (transfer_infos.empty()) {
      continue;
    }

    auto lease =
        std::make_shared<KVCacheBlockLease>(std::move(retained_blocks));
    auto tracked = transfers_.track();
    const size_t expected_count = transfer_infos.size();
    CHECK(transfer_coordinator_ != nullptr);
    folly::collectAll(transfer_coordinator_->transfer_kv_blocks(
                          static_cast<uint32_t>(rank), transfer_infos))
        .via(&folly::InlineExecutor::instance())
        .thenValue([this,
                    rank,
                    expected_count,
                    host_blocks = std::move(host_blocks),
                    block_types = std::move(block_types),
                    lease = std::move(lease)](
                       std::vector<folly::Try<uint32_t>>&& results) mutable {
          bool success = !results.empty();
          if (results.empty()) {
            LOG(ERROR) << "Offload copy returned no worker acknowledgements";
          }
          for (const auto& result : results) {
            if (result.hasException()) {
              LOG(ERROR) << "Offload RPC failed: " << result.exception().what();
              success = false;
              continue;
            }
            if (result.value() != expected_count) {
              LOG(ERROR) << "Offload copy fail, expected " << expected_count
                         << ", got " << result.value();
              success = false;
            }
          }
          CompletionCallback notify;
          {
            std::lock_guard<std::mutex> lock(completion_mutex_);
            completed_writes_.emplace_back(
                WriteCompletion{static_cast<int32_t>(rank),
                                success,
                                std::move(host_blocks),
                                std::move(block_types),
                                std::move(lease)});
            notify = completion_callback_;
          }
          if (notify) {
            notify();
          }
        })
        .ensure([tracked = std::move(tracked)]() mutable { tracked.reset(); });
  }
}

}  // namespace xllm
