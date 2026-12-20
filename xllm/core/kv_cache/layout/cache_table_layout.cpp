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

#include "core/kv_cache/layout/cache_table_layout.h"

#include <glog/logging.h>

#include <algorithm>

#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"

namespace xllm {
namespace {

// SWA is always first. Keep the same history order as the worker and PD.
constexpr auto kHistoryPools = std::span(kMultiBlockExportOrder).subspan<1>();

int32_t history_ratio(BlockType pool) {
  switch (pool) {
    case BlockType::C1:
      return 1;
    case BlockType::C2:
      return 2;
    case BlockType::C4:
      return 4;
    case BlockType::C128:
      return 128;
    default:
      LOG(FATAL) << "Unsupported cache history pool";
  }
  return 0;
}

}  // namespace

void CacheTableLayout::append(BlockType pool, int32_t ratio) {
  slots_.emplace_back(
      CachePartitionId{"", static_cast<uint32_t>(slots_.size())}, pool, ratio);
}

CacheTableLayout CacheTableLayout::deepseek_v4(
    std::span<const int32_t> layer_ratios) {
  CacheTableLayout layout;
  layout.append(BlockType::SWA, /*ratio=*/1);
  for (const int32_t ratio : layer_ratios) {
    CHECK(ratio == 0 || ratio == 1 || ratio == 4 || ratio == 128)
        << "Unsupported DeepSeek V4 cache ratio " << ratio;
  }
  for (const auto pool : kHistoryPools) {
    const int32_t ratio = history_ratio(pool);
    if (ratio > 1 &&
        std::ranges::find(layer_ratios, ratio) != layer_ratios.end()) {
      layout.append(pool, ratio);
    }
  }
  return layout;
}

CacheTableLayout::CacheTableLayout(const ModelArgs& args) {
  if (!is_deepseek_v4_family(args.model_type())) {
    return;
  }
  const auto& ratios = args.compress_ratios();
  const size_t count =
      std::min(ratios.size(), static_cast<size_t>(args.n_layers()));
  if (uses_deepseek_v4_cache_layout(args.model_type())) {
    *this = deepseek_v4(std::span(ratios).first(count));
    return;
  }

  // V4.1 reindex and reuse layers do not own history. Their ratios cannot
  // create additional kernel inputs, even if they differ from the producer.
  append(BlockType::SWA, /*ratio=*/1);
  const auto& sources = args.kv_source_layer_ids();
  for (const auto id : sources) {
    CHECK(id >= 0 && static_cast<size_t>(id) < count)
        << "KV source outside active layers";
    const int32_t ratio = ratios[id];
    CHECK(ratio == 1 || ratio == 2)
        << "Unsupported DeepSeek V4.1 history ratio " << ratio;
  }
  for (const auto pool : kHistoryPools) {
    const int32_t ratio = history_ratio(pool);
    if (std::ranges::any_of(sources,
                            [&](int32_t id) { return ratios[id] == ratio; })) {
      append(pool, ratio);
    }
  }
  if (args.enable_swa_bounded_replay()) {
    CHECK_EQ(history().size(), 2u)
        << "Decoder SWA replay requires both C1 and C2 tables";
    decoder_swa_start_layer_ = std::ranges::max(sources);
    append(BlockType::SWA, /*ratio=*/1);
  }
}

std::span<const CacheTableSlot> CacheTableLayout::physical_slots() const {
  // The decoder table uses independent IDs in the same SWA tensors.
  return std::span(slots_).first(slots_.size() - (decoder_window() ? 1 : 0));
}

std::span<const CacheTableSlot> CacheTableLayout::history() const {
  if (slots_.empty()) {
    return {};
  }
  return physical_slots().subspan(1);
}

int32_t CacheTableLayout::history_slot(int32_t ratio) const {
  const auto tables = history();
  const auto it =
      std::ranges::find(tables, ratio, &CacheTableSlot::compression_ratio);
  CHECK(it != tables.end()) << "Missing C" << ratio << " block table";
  return 1 + static_cast<int32_t>(it - tables.begin());
}

std::vector<int32_t> CacheTableLayout::history_ratios() const {
  std::vector<int32_t> ratios;
  ratios.reserve(history().size());
  for (const auto& slot : history()) {
    ratios.emplace_back(slot.compression_ratio);
  }
  return ratios;
}

const CacheTableSlot* CacheTableLayout::decoder_window() const {
  return decoder_swa_start_layer_ ? &slots_.back() : nullptr;
}

std::optional<BlockType> CacheTableLayout::grouped_pool(
    const PagedCachePartition& partition) {
  if (partition.is_sliding_window()) {
    return BlockType::SWA;
  }
  const auto pool = std::ranges::find(
      kHistoryPools, partition.compression_ratio(), history_ratio);
  return pool == kHistoryPools.end() ? std::nullopt : std::optional(*pool);
}

BlockType CacheTableLayout::pool(const CachePartitionId& id) const {
  const auto it = std::ranges::find(slots_, id, &CacheTableSlot::partition_id);
  CHECK(it != slots_.end())
      << "Missing cache table for partition " << id.ordinal;
  return it->pool;
}

std::shared_ptr<const CacheTableLayout> CacheTableLayout::bind(
    const std::string& model_id,
    std::span<const PagedCachePartition> partitions) const {
  auto bound = std::make_shared<CacheTableLayout>(*this);
  for (auto& slot : bound->slots_) {
    slot.partition_id.model_id = model_id;
  }
  const auto physical = bound->physical_slots();
  CHECK_EQ(partitions.size(), physical.size())
      << "Missing or extra cache table partition";
  for (const auto& slot : physical) {
    const auto it = std::ranges::find(
        partitions, slot.partition_id, &PagedCachePartition::id);
    CHECK(it != partitions.end())
        << "Missing or duplicate cache table partition "
        << slot.partition_id.ordinal;
    CHECK(grouped_pool(*it) == slot.pool)
        << "Partition does not match its cache table slot";
  }
  return bound;
}

}  // namespace xllm
