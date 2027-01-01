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

#include "core/kv_cache/layout/vmm_kv_layout.h"

#include <glog/logging.h>

#include <algorithm>
#include <numeric>

#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/util/utils.h"

namespace xllm {

CachePlacement VmmKVLayout::placement(KVCacheTensorRole role) {
  switch (role) {
    case KVCacheTensorRole::KEY:
    case KVCacheTensorRole::VALUE:
    case KVCacheTensorRole::INDEX:
    case KVCacheTensorRole::INDEX_SCALE:
    case KVCacheTensorRole::WINDOW:
    case KVCacheTensorRole::KV_STATE:
    case KVCacheTensorRole::SCORE_STATE:
    case KVCacheTensorRole::INDEX_KV_STATE:
    case KVCacheTensorRole::INDEX_SCORE_STATE:
    case KVCacheTensorRole::COMPRESS_STATE:
    case KVCacheTensorRole::COMPRESS_INDEX_STATE:
    case KVCacheTensorRole::CONV:
    case KVCacheTensorRole::SSM:
      return CachePlacement::VMM;
    default:
      LOG(FATAL) << "Unsupported virtual cache tensor: " << role.to_string();
      return CachePlacement::RESIDENT;
  }
}

VmmKVLayout::VmmKVLayout(const KVCacheCapacity& capacity) {
  const ModelCacheLayout& model_layout = *capacity.model_layout();
  CHECK(!model_layout.enable_kpool_cache())
      << "Virtual memory does not support KPool cache";
  CHECK(!model_layout.use_npu_nz_layout())
      << "Virtual memory does not support the NPU NZ KV cache layout.";
  CHECK_EQ(capacity.shared_slot_bytes(), 0)
      << "Virtual memory cannot use static shared KV cache slabs";
  CHECK(model_layout.full_kv_dtype() != CacheScalarType::FLOAT8_E4M3FN)
      << "Virtual memory does not support FP8 KV cache";
  const bool packed_mla = model_layout.enable_mla_kv_cache_quant();
  CHECK(!model_layout.enable_kv_cache_quant() || packed_mla)
      << "Virtual memory does not support quantized KV cache";
  CHECK(!model_layout.full_layers().empty())
      << "Virtual memory requires at least one full-attention layer";
  CHECK_GT(capacity.n_blocks(), 0);

  const auto& rows = model_layout.allocation_rows();
  const bool grouped = model_layout.is_grouped();
  const bool map_history_by_block =
      packed_mla || model_layout.recurrent_partition();
  const auto history = model_layout.cache_tables().history();
  if (grouped) {
    CHECK_EQ(model_layout.dtype(), torch::kBFloat16)
        << "Virtual DeepSeek V4 history requires BF16 keys";
    CHECK_EQ(model_layout.kv_split_size(), 1)
        << "Virtual DeepSeek V4 history does not support KV split";
    CHECK(!history.empty())
        << "Virtual DeepSeek V4 requires compressed history";
    // Only physical history tables determine alignment. A C1-only model
    // has no compressed checkpoint and reindex layers own no storage.
    const auto coarsest = std::ranges::max_element(
        history, {}, &CacheTableSlot::compression_ratio);
    blocks_per_unit_ = static_cast<size_t>(coarsest->compression_ratio);
    window_blocks_ = capacity.swa_count();
    windows_.reserve(rows.size());
    history_.reserve(rows.size());
  } else {
    if (packed_mla) {
      CHECK_EQ(model_layout.dtype(), torch::kBFloat16)
          << "Packed MLA requires BF16 RoPE";
      CHECK(std::ranges::all_of(model_layout.full_layers(), [&](int32_t id) {
        return model_layout.layer(id).topk_source.has_value();
      })) << "Packed MLA requires sparse attention on every layer";
    } else {
      CHECK(model_layout.find_standard_row(KVCacheTensorRole::VALUE))
          << "Virtual memory requires separate key and value tensors";
      CHECK(!model_layout.enable_indexer_cache_quant())
          << "Virtual memory does not support quantized indexer cache";
    }
    if (model_layout.paged_partition()) {
      history_ordinal_ = model_layout.paged_partition()->id().ordinal;
    }
    if (map_history_by_block) {
      history_.reserve(rows.size());
    } else {
      tensor_block_bytes_.reserve(rows.size());
      tensor_counts_.reserve(rows.size());
    }
  }

  for (const auto& row : rows) {
    if (!grouped && row.role() == KVCacheTensorRole::INDEX) {
      CHECK(packed_mla || row.dtype() == torch::kBFloat16)
          << "Virtual memory indexer cache requires BF16";
      CHECK_EQ(row.rows_per_unit(), 1)
          << "Virtual memory does not support sharded indexer cache";
    }
    // An unowned INDEX row must not change the common page alignment.
    if (row.layers().empty()) {
      continue;
    }
    placement(row.role());
    const int64_t bytes = row.bytes_per_unit();
    CHECK_GT(bytes, 0) << "Virtual cache block must have positive size for "
                       << row.role().to_string();
    if (grouped) {
      for (const auto& slot : model_layout.cache_tables().slots()) {
        const auto layers = model_layout.layers_for_slot(slot, row);
        if (layers.empty()) {
          continue;
        }
        const uint32_t ordinal = slot.partition_id.ordinal;
        const size_t block_bytes = static_cast<size_t>(bytes);
        if (slot.pool == BlockType::SWA) {
          windows_.push_back({ordinal, block_bytes, layers.size()});
        } else {
          history_.push_back({ordinal,
                              block_bytes,
                              layers.size(),
                              blocks_per_unit_ / slot.compression_ratio});
        }
      }
      continue;
    }
    if (row.pool() == BlockType::LINEAR) {
      CHECK(model_layout.recurrent_partition())
          << "Virtual state requires a recurrent cache partition";
      recurrent_.push_back({model_layout.recurrent_partition()->id().ordinal,
                            static_cast<size_t>(bytes),
                            row.layers().size()});
      continue;
    }
    // The packed KEY row already includes VALUE, RoPE and tile scales.
    if (map_history_by_block) {
      history_.push_back(
          {history_ordinal_, static_cast<size_t>(bytes), row.layers().size()});
      continue;
    }
    tensor_block_bytes_.emplace_back(static_cast<size_t>(bytes));
    tensor_counts_.emplace_back(row.layers().size());
  }
}

void VmmKVLayout::append(VmmKVLayout layout) {
  CHECK(!layout.has_recurrent_state() || has_recurrent_state())
      << "A recurrent draft requires target state slots";
  if (uses_block_mapping()) {
    draft_partitions_.push_back(layout.history_ordinal_);
    history_.insert(
        history_.end(), layout.history_.begin(), layout.history_.end());
    for (size_t i = 0; i < layout.tensor_block_bytes_.size(); ++i) {
      history_.push_back({layout.history_ordinal_,
                          layout.tensor_block_bytes_[i],
                          layout.tensor_counts_[i]});
    }
    if (layout.has_recurrent_state()) {
      draft_partitions_.push_back(layout.recurrent_.front().ordinal);
      recurrent_.insert(
          recurrent_.end(), layout.recurrent_.begin(), layout.recurrent_.end());
    }
    return;
  }
  CHECK(!layout.uses_block_mapping())
      << "A block-mapped draft requires a block-mapped target";
  tensor_block_bytes_.reserve(tensor_block_bytes_.size() +
                              layout.tensor_block_bytes_.size());
  tensor_counts_.reserve(tensor_counts_.size() + layout.tensor_counts_.size());
  tensor_block_bytes_.insert(tensor_block_bytes_.end(),
                             layout.tensor_block_bytes_.begin(),
                             layout.tensor_block_bytes_.end());
  tensor_counts_.insert(tensor_counts_.end(),
                        layout.tensor_counts_.begin(),
                        layout.tensor_counts_.end());
}

VmmKVPageLayout VmmKVLayout::page_layout(size_t page_size) const {
  CHECK(!uses_block_mapping())
      << "Partitioned caches require per-tensor block mappings";
  return VmmKVPageLayout(tensor_block_bytes_, page_size);
}

size_t VmmKVLayout::physical_pages(size_t page_size) const {
  return page_layout(page_size).physical_pages(tensor_counts_);
}

size_t VmmKVLayout::block_capacity(size_t physical_page_budget,
                                   size_t page_size) const {
  if (has_recurrent_state()) {
    // A runnable request needs padding and one live state. Additional slots
    // compete with history at admission and are backed only when acquired.
    const size_t state_pages =
        partition_pages(recurrent_.front().ordinal, 1, page_size);
    if (state_pages >= physical_page_budget) {
      return 0;
    }
    physical_page_budget -= state_pages;
  } else if (!uses_block_mapping()) {
    return page_layout(page_size).block_capacity(physical_page_budget,
                                                 tensor_counts_);
  }

  // Reserve the maximum window footprint, including block zero. Each layer
  // uses one window table even when bounded replay has two independent IDs.
  for (const auto& tensor : windows_) {
    const size_t pages = tensor.pages(window_blocks_, page_size);
    if (pages >= physical_page_budget) {
      return 0;
    }
    physical_page_budget -= pages;
  }

  // Each owning layer has a separate allocation per tensor. KEY, INDEX and
  // INDEX_SCALE cannot share their partially occupied final pages.
  size_t bytes_per_unit = 0;
  for (const auto& tensor : history_) {
    bytes_per_unit +=
        tensor.block_bytes * tensor.blocks_per_unit * tensor.layers;
  }
  size_t lower = 0;
  size_t upper = physical_page_budget * page_size / bytes_per_unit;
  while (lower < upper) {
    const size_t units = std::midpoint(upper, lower);
    size_t pages = 0;
    for (const auto& tensor : history_) {
      pages += tensor.pages(units * tensor.blocks_per_unit, page_size);
    }
    if (pages <= physical_page_budget) {
      lower = units;
    } else {
      upper = units - 1;
    }
  }
  // Block zero is padding in every partition. The coarsest history must
  // retain at least one usable block in addition to padding.
  return lower > 1 ? lower * blocks_per_unit_ : 0;
}

size_t VmmKVLayout::PartitionTensor::pages(size_t blocks,
                                           size_t page_size) const {
  return util::ceil_div(block_bytes * blocks, page_size) * layers;
}

size_t VmmKVLayout::partition_pages(uint32_t ordinal,
                                    size_t live_blocks,
                                    size_t page_size) const {
  size_t pages = 0;
  for (const auto* tensors : {&windows_, &history_, &recurrent_}) {
    for (const auto& tensor : *tensors) {
      if (tensor.ordinal == ordinal) {
        pages += tensor.pages(live_blocks + 1, page_size);
      }
    }
  }
  return pages;
}

void VmmKVLayout::validate_pd_page_size(size_t page_size) const {
  for (size_t bytes : tensor_block_bytes_) {
    CHECK_LE(bytes, page_size)
        << "Virtual memory PD requires each tensor block to fit one page";
    CHECK_EQ(page_size % bytes, 0)
        << "Virtual memory PD tensor blocks must divide the page size";
  }
}

}  // namespace xllm
