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

#include "core/kv_cache/manager/host_cache_offload_coordinator.h"

#include <folly/executors/InlineExecutor.h>

#include <algorithm>
#include <unordered_map>
#include <utility>

#include "core/framework/request/sequence.h"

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

}  // namespace

HostCacheOffloadCoordinator::HostCacheOffloadCoordinator(
    const std::vector<std::unique_ptr<CompositeBlockManager>>& host_managers,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator)
    : host_managers_(host_managers),
      transfer_coordinator_(std::move(transfer_coordinator)),
      pending_(host_managers.size()) {}

HostCacheOffloadCoordinator::~HostCacheOffloadCoordinator() {
  // Wait only at shutdown. Completed transfers still own their leases until
  // publication, including results queued after the last scheduler tick.
  transfers_.wait();
  drain_completions();
  for (auto& queue : pending_) {
    std::shared_ptr<OffloadBlockPair> pair;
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

bool HostCacheOffloadCoordinator::has_pending() const {
  if (transfers_.has_pending()) {
    return true;
  }
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    if (!completions_.empty()) {
      return true;
    }
  }
  return std::any_of(pending_.begin(), pending_.end(), [](const auto& queue) {
    return queue.size_approx() > 0;
  });
}

void HostCacheOffloadCoordinator::set_completion_callback(
    KVCacheManager::PrefetchCompletionCallback callback) {
  KVCacheManager::PrefetchCompletionCallback notify;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completion_callback_ = std::move(callback);
    if (!completions_.empty()) {
      notify = completion_callback_;
    }
  }
  if (notify) {
    notify();
  }
}

void HostCacheOffloadCoordinator::drain_completions() {
  std::deque<OffloadCompletion> completed;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completed.swap(completions_);
  }
  for (OffloadCompletion& result : completed) {
    finalize_host_blocks(result.success,
                         std::move(result.host_blocks),
                         result.block_types,
                         *host_managers_[result.dp_rank]);
    // Publication retains successful destination aliases before the lease
    // releases either tier. Failed copies publish nothing and free both tiers.
    result.lease.reset();
  }
}

void HostCacheOffloadCoordinator::collect(Sequence* sequence) {
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host_manager = host_managers_[dp_rank].get();
  if (host_manager == nullptr ||
      !host_manager->options().enable_prefix_cache()) {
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
      pending_[dp_rank].enqueue(std::move(pair));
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
      pending_[dp_rank].enqueue(std::move(pair));
    }
  }
}

void HostCacheOffloadCoordinator::dispatch() {
  for (size_t rank = 0; rank < pending_.size(); ++rank) {
    const size_t queued = pending_[rank].size_approx();
    std::vector<BlockTransferInfo> transfer_infos;
    std::vector<Block> retained_blocks;
    std::vector<Block> host_blocks;
    std::vector<BlockType> block_types;
    transfer_infos.reserve(queued);
    retained_blocks.reserve(queued * 2);
    host_blocks.reserve(queued);
    block_types.reserve(queued);
    std::shared_ptr<OffloadBlockPair> pair;
    while (pending_[rank].try_dequeue(pair)) {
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
          KVCacheManager::PrefetchCompletionCallback notify;
          {
            std::lock_guard<std::mutex> lock(completion_mutex_);
            completions_.emplace_back(
                OffloadCompletion{static_cast<int32_t>(rank),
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
