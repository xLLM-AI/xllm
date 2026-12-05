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

#include "core/kv_cache/block/linear_state_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/layout/cache_restore.h"

namespace xllm {

LinearStateBlockManager::LinearStateBlockManager(BlockManager::Options options)
    : BlockManagerImpl(options.block_type(BlockType::LINEAR)
                           .num_lookahead_tokens(/*value=*/0)
                           .cache_retention(CacheRetention::RECURRENT)) {
  CHECK_GT(options.num_blocks(), 1u)
      << "linear-state leaf needs at least one usable slot (plus padding)";
}

RecurrentStateGrowthPlan LinearStateBlockManager::plan_state_growth(
    const Sequence& sequence,
    const KVCacheState& kv_state) const {
  const Slice<Block> blocks = kv_state.blocks(partition_id());
  CHECK(blocks.empty() || blocks.back().is_valid());
  RecurrentLiveSlot live_slot = RecurrentLiveSlot::ABSENT;
  if (!blocks.empty()) {
    live_slot = blocks.back().unpinned_ref_count() > 1
                    ? RecurrentLiveSlot::SHARED
                    : RecurrentLiveSlot::PRIVATE;
  }
  return RecurrentStateGrowthPlan(
      block_size(),
      options_.enable_prefix_cache(),
      RecurrentStateProgress{.live_slot = live_slot,
                             .cached_tokens = kv_state.kv_cache_tokens_num(),
                             .published_checkpoint_index =
                                 kv_state.num_cached_blocks(partition_id()),
                             .decode_step = options_.instance_is_decode() ||
                                            !sequence.is_prefill_stage(),
                             .graph_warmup = sequence.is_graph_warmup()});
}

CacheBlockGrowthRequirements LinearStateBlockManager::cache_growth_requirements(
    const Sequence& sequence,
    const KVCacheState& kv_state,
    size_t /*num_tokens*/) const {
  const RecurrentStateGrowthPlan plan = plan_state_growth(sequence, kv_state);
  const size_t required = plan.can_advance_with(/*allocated_slots=*/0) ? 0 : 1;
  // Do not perform a hash lookup just to report a checkpoint's upper bound.
  return {.additional_blocks = required,
          .optional_blocks =
              plan.additional_slots(/*checkpoint_cached=*/false) - required};
}

std::optional<CacheGrowthReservation>
LinearStateBlockManager::reserve_for_sequence(Sequence* seq,
                                              const KVCacheState& kv_state,
                                              size_t /*num_tokens*/) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  const Slice<Block> blocks = kv_state.blocks(partition_id());
  const RecurrentStateGrowthPlan plan = plan_state_growth(*seq, kv_state);
  const std::optional<size_t> checkpoint_index = plan.checkpoint_index();
  std::optional<RecurrentCheckpointCommit> checkpoint;
  bool checkpoint_cached = false;
  if (checkpoint_index.has_value()) {
    seq->update_linear_state_hashes(static_cast<uint32_t>(block_size()));
    const Slice<XXH3Key> hashes = seq->linear_state_hashes();
    CHECK_GE(hashes.size(), *checkpoint_index);
    const XXH3Key hash = hashes[*checkpoint_index - 1];
    checkpoint_cached =
        prefix_cache_->contains(hash, kv_state.prefix_producer());
    checkpoint = RecurrentCheckpointCommit{.index = *checkpoint_index,
                                           .hash = hash,
                                           .publish = !checkpoint_cached};
  }
  const size_t additional_slots = plan.additional_slots(checkpoint_cached);
  if (additional_slots == 0) {
    return CacheGrowthReservation({}, checkpoint);
  }
  const Slice<Block> recyclable =
      blocks.slice(0, blocks.empty() ? 0 : blocks.size() - 1);
  std::vector<size_t> recycled_positions;
  std::vector<Block> allocated = reserve_growth_blocks(
      additional_slots, seq, recyclable, &recycled_positions);
  if (allocated.empty()) {
    if (plan.can_advance_with(/*allocated_slots=*/0)) {
      return CacheGrowthReservation();
    }
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(allocated), checkpoint);
}

void LinearStateBlockManager::commit_for_sequence(
    Sequence* /*seq*/,
    KVCacheState& kv_state,
    const CacheGrowthReservation& reserved) {
  std::vector<Block>* blocks = kv_state.mutable_blocks(partition_id());
  if (blocks->size() > 1) {
    const bool shared_source =
        kv_state.shared_blocks_num(partition_id()) == blocks->size();
    const size_t keep_begin = blocks->size() - 1;
    release(std::span<Block>(blocks->data(), keep_begin));
    blocks->erase(blocks->begin(), blocks->begin() + keep_begin);
    kv_state.set_shared_blocks_num(partition_id(), shared_source ? 1 : 0);
  }
  const auto& checkpoint = reserved.checkpoint();
  if (!checkpoint.has_value()) {
    return;
  }
  if (checkpoint->publish) {
    blocks->back().set_hash_value(checkpoint->hash.data);
    prefix_cache_->insert(Slice<Block>(*blocks), kv_state.prefix_producer());
  }
  kv_state.set_num_cached_blocks(partition_id(), checkpoint->index);
}

std::vector<Block> LinearStateBlockManager::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& /*mm_data*/,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  // Leave a token for forward execution; KV block boundaries cannot constrain
  // sparse linear checkpoints without losing the matching recurrent state.
  if (token_ids.size() == 0) {
    return {};
  }
  return BlockManagerImpl::allocate_shared(
      token_ids.slice(0, token_ids.size() - 1),
      {},
      MMData(),
      block_hashes,
      consumer);
}

void LinearStateBlockManager::cache(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (blocks.empty() || !options_.enable_prefix_cache()) {
    return;
  }
  const size_t publish_end =
      std::min(token_ids.size() / block_size(), blocks.size() - 1);
  if (publish_end <= existed_shared_blocks_num) {
    return;
  }
  CHECK_GE(block_hashes.size(), publish_end);
  BlockManagerImpl::cache(token_ids.slice(0, publish_end * block_size()),
                          blocks,
                          existed_shared_blocks_num,
                          mm_data,
                          block_hashes,
                          producer);
}

HostLinearStateBlockManager::HostLinearStateBlockManager(
    BlockManager::Options options)
    : BlockManagerImpl(options.block_type(BlockType::LINEAR)
                           .num_lookahead_tokens(/*value=*/0)
                           .cache_retention(CacheRetention::RECURRENT)) {}

bool HostLinearStateBlockManager::allocate_for_prefetch(Sequence* seq,
                                                        size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }

  KVCacheState& host_state = seq->host_kv_state();
  host_state.bind_partition(
      partition_id(), legacy_cache_retention(block_type()), block_type());
  const size_t target_blocks = num_tokens / block_size();
  const size_t cached_blocks = host_state.num_cached_blocks(partition_id());
  const size_t shared_blocks = host_state.shared_blocks_num(partition_id());
  const size_t cursor = std::min(cached_blocks, target_blocks);
  const bool source_in_target =
      cached_blocks > 0 && cached_blocks <= target_blocks;

  std::vector<Block> old_blocks = host_state.take_blocks(partition_id());
  // The vector is indexed by logical checkpoint, while only the deepest
  // matched checkpoint has a physical source after prefix-cache admission.
  // Keep the earlier positions as invalid placeholders so Store transfers and
  // restore selection continue to use absolute checkpoint indices.
  std::vector<Block> blocks(target_blocks);
  Block source;
  if (source_in_target) {
    const size_t source_tokens =
        RecurrentCacheRestore(block_size())
            .select_tokens(
                cached_blocks * block_size(),
                old_blocks.size(),
                [&](size_t index) { return old_blocks[index].is_valid(); });
    if (source_tokens > 0) {
      source = std::move(old_blocks[source_tokens / block_size() - 1]);
    }
  }
  std::vector<Block> dropped;
  dropped.reserve(old_blocks.size());
  for (size_t index = 0; index < old_blocks.size(); ++index) {
    Block& block = old_blocks[index];
    if (!block.is_valid()) {
      continue;
    }
    if (index >= cursor && index < target_blocks) {
      blocks[index] = std::move(block);
    } else {
      dropped.emplace_back(std::move(block));
    }
  }
  if (!dropped.empty()) {
    deallocate(dropped);
  }

  const bool has_source = source_in_target && source.is_valid();
  if (has_source) {
    blocks[cached_blocks - 1] = std::move(source);
  }

  seq->update_linear_state_hashes(static_cast<uint32_t>(block_size()));
  const Slice<XXH3Key> hashes = seq->linear_state_hashes();
  CHECK_GE(hashes.size(), target_blocks);

  std::vector<size_t> missing;
  missing.reserve(target_blocks > cursor ? target_blocks - cursor : 0);
  for (size_t index = cursor; index < target_blocks; ++index) {
    if (!blocks[index].is_valid()) {
      missing.emplace_back(index);
    }
  }

  const bool complete = allocate_missing_blocks(missing, hashes, blocks);
  if (!blocks.empty()) {
    host_state.replace_composite_blocks(
        partition_id(),
        std::move(blocks),
        has_source ? std::min(shared_blocks, target_blocks) : 0,
        cursor);
  }
  return complete;
}

void HostLinearStateBlockManager::trim_prefetch_blocks(Sequence& seq,
                                                       size_t max_hit_tokens) {
  KVCacheState& host_state = seq.host_kv_state();
  const CachePartitionId& partition_id = this->partition_id();
  const BlockType block_type = this->block_type();
  host_state.bind_partition(
      partition_id, legacy_cache_retention(block_type), block_type);
  const size_t block_size = this->block_size();
  std::vector<Block> blocks = host_state.take_blocks(partition_id);

  // A Linear checkpoint vector is a logical index space. Keep only the
  // deepest valid checkpoint in the accepted gate range; all other physical
  // aliases, including valid blocks after the range, are temporary Store
  // state and must be released by this leaf.
  const size_t source_tokens =
      RecurrentCacheRestore(block_size)
          .select_tokens(max_hit_tokens, blocks.size(), [&](size_t index) {
            return blocks[index].is_valid();
          });
  const size_t source_count = source_tokens / block_size;

  Block source;
  if (source_count > 0) {
    source = std::move(blocks[source_count - 1]);
  }
  deallocate(blocks);
  blocks.clear();
  if (!source.is_valid()) {
    host_state.erase_blocks(partition_id);
    return;
  }
  const size_t source_index = source_count - 1;
  blocks.resize(source_count);
  blocks[source_index] = std::move(source);

  // Host restore selection addresses checkpoints by their absolute index.
  seq.update_linear_state_hashes(static_cast<uint32_t>(block_size));
  const Slice<XXH3Key> hashes = seq.linear_state_hashes();
  CHECK_GT(hashes.size(), source_index);
  BlockManagerImpl::cache(seq.tokens(),
                          blocks,
                          /*existed_shared_blocks_num=*/0,
                          seq.mm_data(),
                          hashes);

  host_state.replace_composite_blocks(
      partition_id, std::move(blocks), source_index + 1, source_index + 1);
}

}  // namespace xllm
