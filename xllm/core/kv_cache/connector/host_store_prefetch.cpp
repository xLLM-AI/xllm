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

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/connector/host_kv_connector.h"

namespace xllm {

namespace {

// Store lookup already selected the writable pages, including sparse window
// tails. Preserve their absolute positions and leave absent tails unallocated.
void reserve_store_pages(const HostKVConnector::StoreReadOption& option,
                         const CompositeBlockManager& host) {
  auto& state = option.sequence.host_kv_state();
  const auto& probe = option.probe;
  const auto& present = option.present;
  const size_t target_tokens =
      probe.base_tokens + present.units.size() * probe.unit_tokens;
  std::vector<const BlockTransferInfo*> missing;
  for (const auto& [type, entry] : host.leaf_entries()) {
    BlockManager& leaf = *entry.leaf;
    if (leaf.cache_retention() == CacheRetention::RECURRENT ||
        leaf.cache_retention() == CacheRetention::SEQUENCE) {
      continue;
    }
    const auto& id = leaf.partition_id();
    state.bind_partition(id, leaf.cache_retention(), type);
    const size_t count = target_tokens / leaf.block_size();
    const size_t shared = std::min(state.shared_blocks_num(id), count);
    const size_t published = std::min(state.num_cached_blocks(id), count);
    auto slots = state.take_blocks(id);
    if (slots.size() > count) {
      leaf.release(std::span<Block>(slots).subspan(count));
    }
    const size_t held = slots.size();
    slots.resize(count);
    if (const auto it = probe.cached.find(type); it != probe.cached.end()) {
      const auto& cached = it->second;
      const size_t end = std::min(count, cached.size());
      if (held < end) {
        std::copy(
            cached.begin() + held, cached.begin() + end, slots.begin() + held);
      }
    }

    missing.clear();
    missing.reserve(std::min(count, present.transfer_infos.size()));
    for (const auto& page : present.transfer_infos) {
      if (page.block_type == type && !slots[page.store_page].is_valid()) {
        missing.emplace_back(&page);
      }
    }
    if (!missing.empty()) {
      auto allocated =
          leaf.allocate_prefetch_blocks(missing.size(), &option.sequence);
      for (size_t i = 0; i < allocated.size(); ++i) {
        const auto& page = *missing[i];
        allocated[i].set_hash_value(page.hash_key);
        slots[page.store_page] = std::move(allocated[i]);
      }
    }
    state.replace_composite_blocks(id, std::move(slots), shared, published);
  }
}

}  // namespace

HostKVConnector::StoreProbe::~StoreProbe() {
  for (auto& [type, pages] : cached) {
    Block::release(std::move(pages));
  }
}

HostKVConnector::StoreProbe HostKVConnector::store_prefix_keys(
    Sequence& sequence,
    size_t base_tokens) const {
  StoreProbe probe;
  const auto* host = host_manager(sequence.dp_rank());
  if (!host || quarantined_reads_.contains(sequence.dp_rank())) {
    return probe;
  }
  using Layout = CompositeBlockManager::LeafCombination;
  const auto layout = host->leaf_combination();
  if (layout == Layout::UNSUPPORTED) {
    return probe;
  }
  probe.recurrent = layout == Layout::FLAT_KV_LINEAR;
  const bool grouped = layout == Layout::SWA_COMPRESSED;
  const BlockType unit = grouped           ? BlockType::C128
                         : probe.recurrent ? BlockType::LINEAR
                                           : BlockType::KV;
  probe.unit_tokens = host->leaf_of(unit)->block_size();
  probe.base_tokens = base_tokens;
  if (grouped) {
    const auto* swa = host->leaf_of(BlockType::SWA);
    const size_t window =
        swa->options().swa_blocks_per_seq() * swa->block_size();
    probe.required_tail_units =
        (window + probe.unit_tokens - 1) / probe.unit_tokens;
  } else if (probe.recurrent) {
    probe.required_tail_units = 1;
  }
  size_t end = DenseCacheRestore::prefix_limit(sequence.num_tokens());
  std::map<BlockType, Slice<XXH3Key>> hashes;
  for (const auto& [type, entry] : host->leaf_entries()) {
    const size_t width = entry.leaf->block_size();
    if (type == BlockType::LINEAR) {
      sequence.update_linear_state_hashes(width);
      hashes.emplace(type, sequence.linear_state_hashes());
    } else {
      hashes.emplace(type,
                     sequence.block_hashes(
                         width, entry.leaf->options().num_lookahead_tokens()));
    }
    end = std::min(end, hashes.at(type).size() * width);
  }
  if (store_prefix_required_) {
    // Bound LMCache's eager disk prefetch by the destination capacity.
    // Allocation still determines the final writable extent on completion.
    for (const auto& [type, entry] : host->leaf_entries()) {
      const size_t capacity = entry.leaf->num_free_blocks() +
                              entry.leaf->num_blocks_in_prefix_cache();
      if (type == BlockType::LINEAR) {
        if (!capacity) {
          return probe;
        }
      } else if (type != BlockType::SWA) {
        end = std::min(end, base_tokens + capacity * entry.leaf->block_size());
      }
    }
  }
  const size_t limit = end / probe.unit_tokens * probe.unit_tokens;
  if (base_tokens >= limit) {
    return probe;
  }
  const auto prefix = store_prefix(sequence, *host, limit);
  auto append = [&](BlockType type, size_t begin, size_t end) {
    const auto& keys = hashes.at(type);
    auto* leaf = host->leaf_of(type);
    for (size_t i = begin; i < end; ++i) {
      // A later page can still be cached when a sibling page or the
      // checkpoint is missing. Pin it across asynchronous Store lookup.
      auto cached = leaf->acquire_cached(keys[i]);
      if (cached.is_valid()) {
        auto& pages = probe.cached[type];
        pages.resize(i + 1);
        pages[i] = std::move(cached);
        continue;
      }
      probe.keys.transfer_infos.emplace_back(
          -1, -1, keys[i].data, TransferType::G2H, type);
      auto& block = probe.keys.transfer_infos.back();
      block.store_page = i;
      block.store_prefix = prefix;
    }
  };
  const BlockType dense = grouped ? BlockType::C4 : BlockType::KV;
  const size_t width = host->leaf_of(dense)->block_size();
  for (size_t i = base_tokens / probe.unit_tokens; i < end / probe.unit_tokens;
       ++i) {
    const size_t begin = i * probe.unit_tokens,
                 next = begin + probe.unit_tokens;
    const size_t first = probe.keys.transfer_infos.size();
    append(dense, begin / width, next / width);
    if (grouped) {
      append(BlockType::C128, i, i + 1);
    }
    const size_t gated = probe.keys.transfer_infos.size();
    if (probe.recurrent) {
      append(BlockType::LINEAR, i, i + 1);
    }
    if (grouped) {
      const auto* swa = host->leaf_of(BlockType::SWA);
      const size_t swa_end = next / swa->block_size();
      const size_t span =
          std::min<size_t>(swa->options().swa_blocks_per_seq(),
                           probe.unit_tokens / swa->block_size());
      append(BlockType::SWA, swa_end - span, swa_end);
    }
    const size_t total = probe.keys.transfer_infos.size();
    probe.keys.units.push_back({gated, total, total > gated, gated == first});
  }
  return probe;
}

HostKVConnector::StoreReservation::StoreReservation(HostKVConnector& owner,
                                                    Sequence& sequence,
                                                    size_t base_tokens,
                                                    size_t unit_tokens)
    : owner_(owner),
      sequence_(sequence),
      base_tokens_(base_tokens),
      unit_tokens_(unit_tokens) {}

HostKVConnector::StoreReservation::~StoreReservation() {
  if (!finished_) {
    // Dropping an unsubmitted read returns only its writable range.
    owner_.host_manager(sequence_.dp_rank())
        ->finish_prefetch(sequence_, base_tokens_);
  }
  Block::release(std::move(checkpoint_));
}

KVConnector::Allocation HostKVConnector::reserve_store_read(
    StoreReadOption& option) {
  auto& sequence = option.sequence;
  const auto& probe = option.probe;
  const auto& present = option.present;
  auto* host = host_manager(sequence.dp_rank());
  if (!host || !probe.unit_tokens ||
      quarantined_reads_.contains(sequence.dp_rank())) {
    return folly::makeUnexpected(NoAllocation::UNSUPPORTED);
  }
  const size_t selected = present.units.size();
  if (!selected) {
    return folly::makeUnexpected(NoAllocation::NO_WRITABLE_RANGE);
  }
  auto reservation = std::make_unique<StoreReservation>(
      *this, sequence, probe.base_tokens, probe.unit_tokens);
  reserve_store_pages(option, *host);
  auto& state = sequence.host_kv_state();
  auto& read = *reservation->transfers_;
  for (size_t i = 0; i < selected; ++i) {
    const auto& available = present.units[i];
    const size_t begin = i ? present.units[i - 1].end : 0;
    const size_t before = read.transfer_infos.size();
    for (size_t j = begin; j < available.end; ++j) {
      auto key = present.transfer_infos[j];
      if (key.block_type == BlockType::LINEAR) {
        break;
      }
      const auto slots = state.blocks(key.block_type);
      const size_t index = key.store_page;
      if (index >= slots.size() || !slots[index].is_valid()) {
        break;
      }
      key.dst_block_id = slots[index].id();
      read.transfer_infos.emplace_back(std::move(key));
    }
    auto& blocks = read.transfer_infos;
    const size_t gated = before + available.gated_end - begin;
    if (blocks.size() < gated) {
      blocks.erase(blocks.begin() + before, blocks.end());
      break;
    }
    if (blocks.size() - before < available.end - begin) {
      blocks.erase(blocks.begin() + gated, blocks.end());
    }
    read.units.push_back({gated,
                          blocks.size(),
                          available.has_non_gated,
                          available.gates_cached});
  }
  const size_t feasible =
      (probe.recurrent ? present : read)
          .readable_unit_count(read.units.size(), probe.required_tail_units);
  if (!feasible) {
    return folly::makeUnexpected(NoAllocation::NO_CAPACITY);
  }
  read.units.resize(feasible);
  read.transfer_infos.erase(read.transfer_infos.begin() + read.units.back().end,
                            read.transfer_infos.end());
  if (probe.recurrent && !present.units[feasible - 1].has_non_gated) {
    const size_t index = probe.base_tokens / probe.unit_tokens + feasible - 1;
    reservation->checkpoint_.emplace_back(
        probe.cached.at(BlockType::LINEAR).at(index));
  } else if (probe.recurrent) {
    auto slot = host->leaf_of(BlockType::LINEAR)->allocate(1);
    if (slot.empty()) {
      return folly::makeUnexpected(NoAllocation::NO_CAPACITY);
    }
    reservation->checkpoint_ = std::move(slot);
    auto checkpoint =
        present.transfer_infos[present.units[feasible - 1].gated_end];
    checkpoint.dst_block_id = reservation->checkpoint_.front().id();
    read.transfer_infos.emplace_back(std::move(checkpoint));
    ++read.units.back().end;
  }
  std::vector<Block> retained;
  for (const auto& [type, entry] : host->leaf_entries()) {
    for (const auto& block : state.blocks(type)) {
      if (block.is_valid()) {
        retained.emplace_back(block);
      }
    }
  }
  if (!reservation->checkpoint_.empty()) {
    retained.emplace_back(reservation->checkpoint_.front());
  }
  reservation->lease_ =
      std::make_shared<KVCacheBlockLease>(std::move(retained));
  state.set_prefix_cache_matched(false);
  return std::unique_ptr<Reservation>(std::move(reservation));
}

void HostKVConnector::StoreReservation::finish(const PrefetchSummary& summary,
                                               bool quiescent,
                                               bool cancelled) {
  CHECK(!finished_);
  finished_ = true;
  const auto rank = sequence_.dp_rank();
  auto& state = sequence_.host_kv_state();
  if (!quiescent) {
    owner_.quarantined_reads_[rank].emplace_back(std::move(lease_));
    LOG(ERROR) << "Unconfirmed Store write into Host pages for DP " << rank;
  }
  const size_t units = transfers_->units.size();
  if (summary.failed || !quiescent || cancelled ||
      summary.gated_hits.size() != units) {
    if (summary.failed && quiescent && !cancelled && base_tokens_ > 0) {
      // An error invalidates every new page, including earlier Get batches.
      owner_.host_manager(rank)->finish_prefetch(sequence_, base_tokens_);
    } else {
      state.reset();
      sequence_.clear_host_cache_match();
    }
    Block::release(std::move(checkpoint_));
    lease_.reset();
    return;
  }
  auto* host = owner_.host_manager(rank);
  const size_t contiguous = DenseCacheRestore(1).contiguous_tokens(
      units, [&](size_t i) { return summary.gated_hits[i] != 0; });
  size_t accepted = contiguous;
  Block checkpoint;
  if (!checkpoint_.empty()) {
    const bool checkpoint_ready = !transfers_->units.back().has_non_gated ||
                                  (summary.non_gated_hits.size() == units &&
                                   summary.non_gated_hits.back());
    accepted = contiguous == units && checkpoint_ready ? units : 0;
    if (accepted) {
      checkpoint = std::move(checkpoint_.front());
    }
  } else if (const auto* swa = host->leaf_of(BlockType::SWA)) {
    const size_t required =
        (swa->options().swa_blocks_per_seq() * swa->block_size() +
         unit_tokens_ - 1) /
        unit_tokens_;
    size_t consecutive = required;
    accepted = 0;
    for (size_t i = 0; i < std::min(contiguous, summary.non_gated_hits.size());
         ++i) {
      consecutive = summary.non_gated_hits[i] ? consecutive + 1 : 0;
      if (consecutive >= required) {
        accepted = i + 1;
      }
    }
  }
  const auto final_tokens = base_tokens_ + accepted * unit_tokens_;
  VLOG(1) << "[GlobalKV][PrefetchComplete] dp_rank=" << rank
          << ", host_tokens=" << base_tokens_
          << ", restored_tokens=" << final_tokens
          << ", pages=" << transfers_->transfer_infos.size();
  host->finish_prefetch(sequence_, final_tokens, std::move(checkpoint));
  Block::release(std::move(checkpoint_));
  lease_.reset();
}
}  // namespace xllm
