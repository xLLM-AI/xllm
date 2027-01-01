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

#include "core/kv_cache/connector/prefill_restore_batch.h"

#include <folly/hash/Hash.h>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/layout/sliding_window_retention.h"

namespace xllm {
namespace {

bool shares_restore_pages(const BlockManager& leaf) {
  return leaf.cache_retention() == CacheRetention::HISTORY ||
         leaf.cache_retention() == CacheRetention::WINDOW;
}

struct PageRange {
  size_t begin;
  size_t end;
};

PageRange restore_range(const Sequence& seq,
                        const BlockManager& leaf,
                        size_t target) {
  const auto& id = leaf.partition_id();
  const size_t width = leaf.block_size();
  size_t begin = seq.kv_state().num_cached_blocks(id);
  if (leaf.cache_retention() == CacheRetention::WINDOW) {
    const SlidingWindowRetention window(
        width,
        leaf.options().sliding_window_size(),
        leaf.options().num_speculative_tokens());
    begin = std::max(begin, window.restore_begin_block(target));
  }
  return {begin,
          std::min(target / width, seq.host_kv_state().num_cached_blocks(id))};
}

}  // namespace

size_t PrefillRestoreSources::PageHash::operator()(const Page& page) const {
  return folly::hash::hash_combine(page.rank,
                                   page.partition.model_id,
                                   page.partition.ordinal,
                                   page.index,
                                   FixedStringKeyHash{}(page.hash));
}

size_t PrefillRestoreSources::shared_units(const Sequence& seq,
                                           const CompositeBlockManager& layout,
                                           size_t target) const {
  const auto& dependencies = layout.prefix_dependencies();
  const size_t unit = dependencies.history_stride();
  size_t shared_end = target / unit;
  for (const auto* leaf : dependencies.partitions()) {
    if (!shares_restore_pages(*leaf)) {
      continue;
    }
    const auto& id = leaf->partition_id();
    const auto [begin, end] = restore_range(seq, *leaf, target);
    const auto slots = seq.host_kv_state().blocks(id);
    size_t i = begin;
    while (i < end && i >= seq.kv_state().num_blocks(id) &&
           slots[i].is_valid() &&
           available({seq.dp_rank(),
                      id,
                      i,
                      XXH3Key(slots[i].get_immutable_hash_value())},
                     seq)) {
      ++i;
    }
    shared_end = std::min(shared_end, i * leaf->block_size() / unit);
  }
  return shared_end -
         std::min(shared_end, dependencies.published_units(seq.kv_state()));
}

bool PrefillRestoreEstimate::available(const Page& page,
                                       const Sequence& seq) const {
  const auto donor = first_donor_.find(page);
  const auto candidate = order_.find(&seq);
  return donor != first_donor_.end() &&
         (candidate == order_.end() || donor->second < candidate->second);
}

void PrefillRestoreEstimate::offer(const Sequence& seq,
                                   const CompositeBlockManager& device,
                                   size_t target) {
  const size_t position = order_.size();
  CHECK(order_.emplace(&seq, position).second);
  for (const auto* leaf : device.prefix_dependencies().partitions()) {
    if (!shares_restore_pages(*leaf)) {
      continue;
    }
    const auto& id = leaf->partition_id();
    const auto [begin, end] = restore_range(seq, *leaf, target);
    const auto slots = seq.host_kv_state().blocks(id);
    for (size_t i = begin; i < end; ++i) {
      if (slots[i].is_valid()) {
        first_donor_.try_emplace(
            Page{seq.dp_rank(),
                 id,
                 i,
                 XXH3Key(slots[i].get_immutable_hash_value())},
            position);
      }
    }
  }
}

PrefillRestoreBatch::~PrefillRestoreBatch() {
  for (auto& [key, block] : pages_) {
    block.manager()->release(std::span<Block>(&block, 1));
  }
}

bool PrefillRestoreBatch::available(const Page& page, const Sequence&) const {
  return pages_.contains(page);
}

void PrefillRestoreBatch::record(const Sequence& seq,
                                 size_t index,
                                 const Block& destination) {
  pages_.try_emplace(Page{seq.dp_rank(),
                          destination.manager()->partition_id(),
                          index,
                          XXH3Key(destination.get_immutable_hash_value())},
                     destination);
}

size_t PrefillRestoreBatch::shared_pages(const Sequence& seq,
                                         const BlockManager& leaf,
                                         size_t target) const {
  if (pages_.empty() || !shares_restore_pages(leaf)) {
    return 0;
  }
  const auto& id = leaf.partition_id();
  const auto [begin, end] = restore_range(seq, leaf, target);
  const auto slots = seq.host_kv_state().blocks(id);
  const size_t first = std::max(begin, seq.kv_state().num_blocks(id));
  size_t i = first;
  while (
      i < end && slots[i].is_valid() &&
      available(
          {seq.dp_rank(), id, i, XXH3Key(slots[i].get_immutable_hash_value())},
          seq)) {
    ++i;
  }
  return i - first;
}

bool PrefillRestoreBatch::allocate(Sequence& seq,
                                   CompositeBlockManager& device,
                                   size_t target) const {
  auto& state = seq.kv_state();
  const size_t restored = seq.kv_cache_tokens_num();
  std::vector<std::pair<CachePartitionId, size_t>> attached;
  const auto partitions = device.prefix_dependencies().partitions();
  attached.reserve(partitions.size());
  for (const auto* leaf : partitions) {
    const size_t count = shared_pages(seq, *leaf, restored);
    if (!count) {
      continue;
    }
    const auto& id = leaf->partition_id();
    const size_t held = state.num_blocks(id);
    const size_t first =
        std::max(held, restore_range(seq, *leaf, restored).begin);
    const auto slots = seq.host_kv_state().blocks(id);
    // Preserve logical positions of expired SWA blocks.
    std::vector<Block> aliases(first - held);
    aliases.reserve(first - held + count);
    for (size_t i = first; i < first + count; ++i) {
      aliases.emplace_back(
          pages_.at({seq.dp_rank(),
                     id,
                     i,
                     XXH3Key(slots[i].get_immutable_hash_value())}));
    }
    attached.emplace_back(id, held);
    state.add_blocks(id, aliases);
  }
  if (device.allocate_sequence(&seq, target, /*cache_prefix=*/false)) {
    return true;
  }
  for (const auto& [id, held] : attached) {
    state.truncate_blocks(id, held);
  }
  return false;
}

}  // namespace xllm
