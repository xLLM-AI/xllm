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

#include "core/kv_cache/block/sliding_window_block_manager.h"

#include <algorithm>
#include <iterator>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/prefix/prefix_cache.h"

namespace xllm {

SlidingWindowBlockManager::SlidingWindowBlockManager(Options options)
    : BlockManagerImpl(options.cache_retention(CacheRetention::WINDOW)),
      retention_(options.block_size(),
                 options.sliding_window_size(),
                 options.num_speculative_tokens()) {
  CHECK_GT(options_.swa_blocks_per_seq(), 0u)
      << "swa_blocks_per_seq must be positive";
  if (options_.enable_prefix_cache()) {
    // SWA prefix cache uses Sequence::block_hashes_ (TEXT chain). VLM MM
    // hasher is not compatible; fail loud instead of silently corrupting hits.
    CHECK(options_.hasher_type() == BlockHasherType::TEXT ||
          options_.hasher_type() == BlockHasherType::MTP_TEXT)
        << "SWA prefix cache does not yet support VLM (MM hasher). "
           "Disable prefix cache for VLM DSV4 or wait for VLM support.";
  }
}

size_t SlidingWindowBlockManager::growth_begin_block(
    const Sequence& sequence,
    const KVCacheState& kv_state,
    size_t num_tokens) const {
  const size_t held = kv_state.num_blocks(partition_id());
  const size_t restore_tokens = sequence.kv_cache_tokens_num();
  if (restore_tokens > kv_state.kv_cache_tokens_num()) {
    CHECK_LE(restore_tokens, num_tokens);
    return std::max(held, retention_.restore_begin_block(restore_tokens));
  }
  if (options_.instance_is_decode() && held == 0) {
    return retention_.restore_begin_block(num_tokens);
  }
  return held;
}

CacheBlockGrowthRequirements
SlidingWindowBlockManager::cache_growth_requirements(
    const Sequence& sequence,
    const KVCacheState& kv_state,
    size_t num_tokens) const {
  const HistoryGrowthPlan growth = plan_history_growth(kv_state, num_tokens);
  if (growth.additional_blocks() == 0) {
    return {};
  }
  return {.additional_blocks =
              growth.required_blocks() -
              growth_begin_block(sequence, kv_state, num_tokens)};
}

std::optional<CacheGrowthReservation>
SlidingWindowBlockManager::reserve_for_sequence(Sequence* seq,
                                                const KVCacheState& kv_state,
                                                size_t num_tokens) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  const HistoryGrowthPlan growth = plan_history_growth(kv_state, num_tokens);
  if (growth.additional_blocks() == 0) {
    return CacheGrowthReservation();
  }
  const size_t held = kv_state.num_blocks(partition_id());
  const size_t restore_tokens = seq->kv_cache_tokens_num();
  const size_t live_begin = growth_begin_block(*seq, kv_state, num_tokens);
  const size_t active_blocks = growth.required_blocks() - live_begin;
  const Slice<Block> existing = kv_state.blocks(partition_id());
  const size_t release_end =
      retention_.release_end_block(restore_tokens, existing.size());
  std::vector<size_t> recycled_positions;
  std::vector<Block> live_blocks = reserve_growth_blocks(
      active_blocks, seq, existing.slice(0, release_end), &recycled_positions);
  if (live_blocks.size() != active_blocks) {
    return std::nullopt;
  }
  std::vector<Block> blocks;
  blocks.reserve(growth.additional_blocks());
  blocks.resize(live_begin - held);
  std::move(live_blocks.begin(), live_blocks.end(), std::back_inserter(blocks));
  return CacheGrowthReservation(
      std::move(blocks), std::nullopt, std::move(recycled_positions));
}

void SlidingWindowBlockManager::commit_for_sequence(
    Sequence* /*seq*/,
    KVCacheState& kv_state,
    const CacheGrowthReservation& reserved) {
  // Remove recycled sources before prefix publication can expose them again.
  // Other expired slots remain available for the completed checkpoint window.
  std::vector<Block>* blocks = kv_state.mutable_blocks(partition_id());
  for (size_t index : reserved.recycled_positions()) {
    release(std::span<Block>(&(*blocks)[index], 1));
  }
}

bool SlidingWindowBlockManager::allocate_for_prefetch(Sequence* seq,
                                                      size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }
  const size_t block_size = options_.block_size();
  const size_t target_blocks = num_tokens / block_size;
  constexpr size_t c128_span_blocks = 128;
  const size_t window_span =
      std::min<size_t>(options_.swa_blocks_per_seq(), c128_span_blocks);

  KVCacheState& host_state = seq->host_kv_state();
  host_state.bind_partition(
      partition_id(), legacy_cache_retention(block_type()), block_type());
  const size_t cached_cursor =
      std::min(host_state.num_cached_blocks(partition_id()), target_blocks);
  const size_t shared_blocks = host_state.shared_blocks_num(partition_id());
  std::vector<Block> old = host_state.take_blocks(partition_id());
  old.resize(target_blocks);

  std::vector<Block> blocks(target_blocks);
  for (size_t index = 0; index < old.size(); ++index) {
    if (index % c128_span_blocks >= c128_span_blocks - window_span) {
      blocks[index] = std::move(old[index]);
    }
  }
  deallocate(old);
  old.clear();

  seq->update_block_hashes(static_cast<uint32_t>(block_size),
                           options_.hasher_type());
  const Slice<XXH3Key> hashes = seq->block_hashes();
  CHECK_GE(hashes.size(), target_blocks);
  std::vector<size_t> missing;
  for (size_t index = cached_cursor; index < target_blocks; ++index) {
    if (index % c128_span_blocks >= c128_span_blocks - window_span &&
        !blocks[index].is_valid()) {
      missing.emplace_back(index);
    }
  }

  const bool complete = allocate_missing_blocks(missing, hashes, blocks);
  if (!blocks.empty()) {
    host_state.replace_composite_blocks(partition_id(),
                                        std::move(blocks),
                                        std::min(shared_blocks, target_blocks),
                                        target_blocks);
  }
  return complete;
}

void SlidingWindowBlockManager::trim_prefetch_blocks(Sequence& seq,
                                                     size_t max_hit_tokens) {
  KVCacheState& host_state = seq.host_kv_state();
  host_state.bind_partition(
      partition_id(), legacy_cache_retention(block_type()), block_type());
  std::vector<Block> blocks = host_state.take_blocks(partition_id());
  const size_t keep = std::min(max_hit_tokens / block_size(), blocks.size());
  size_t window_end = 0;
  for (size_t index = keep; index > 0; --index) {
    if (blocks[index - 1].is_valid()) {
      window_end = index;
      break;
    }
  }
  const size_t window_begin =
      window_end - std::min<size_t>(window_end, options_.swa_blocks_per_seq());
  std::vector<Block> window(
      std::make_move_iterator(blocks.begin() + window_begin),
      std::make_move_iterator(blocks.begin() + window_end));
  deallocate(blocks);
  blocks.clear();
  if (window.empty()) {
    return;
  }

  seq.update_block_hashes(static_cast<uint32_t>(block_size()),
                          options_.hasher_type());
  const Slice<XXH3Key> hashes = seq.block_hashes();
  CHECK_GE(hashes.size(), window_end);
  for (size_t i = 0; i < window.size(); ++i) {
    window[i].set_hash_value(hashes[window_begin + i].data);
  }
  BlockManagerImpl::cache(window);

  blocks.resize(window_end);
  std::move(window.begin(), window.end(), blocks.begin() + window_begin);
  host_state.replace_composite_blocks(
      partition_id(), std::move(blocks), window_end, window_end);
}

void SlidingWindowBlockManager::release_out_of_window(Sequence* seq,
                                                      KVCacheState& kv_state) {
  if (seq == nullptr) {
    return;
  }
  release_out_of_window(kv_state, seq->kv_cache_tokens_num());
}

void SlidingWindowBlockManager::release_out_of_window(KVCacheState& kv_state,
                                                      size_t cached_tokens) {
  const size_t release_blocks = retention_.release_end_block(
      cached_tokens, kv_state.num_blocks(partition_id()));
  if (release_blocks == 0) {
    return;
  }
  kv_state.release_blocks_before(partition_id(), release_blocks);
}

std::vector<Block> SlidingWindowBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes) {
  if (!options_.enable_prefix_cache()) {
    return {};
  }
  AUTO_COUNTER(prefix_cache_latency_seconds_match);
  std::vector<Block> result = prefix_cache_->match(token_ids,
                                                   /*existed_shared_blocks=*/{},
                                                   mm_data,
                                                   block_hashes);
  if (result.empty()) {
    return {};
  }

  // Bookkeeping: mark_used only for valid positions. mark_used is idempotent
  // per block id, so blocks shared across sequences are only counted once.
  size_t added = 0;
  for (const auto& b : result) {
    if (b.is_valid() && mark_used(usage_accounted_ids_, b.id())) {
      ++added;
    }
  }
  num_used_blocks_.fetch_add(added, std::memory_order_relaxed);

  return result;
}

}  // namespace xllm
