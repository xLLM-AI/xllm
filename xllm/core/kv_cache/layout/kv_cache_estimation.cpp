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

#include "core/kv_cache/layout/kv_cache_estimation.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/metrics.h"
#include "core/common/prefill_policy.h"
#include "core/common/types.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/util/tensor_helper.h"
#include "framework/model/model_args.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

namespace {

CacheLayoutOptions cache_layout_options(const ModelArgs& model_args,
                                        const KVCacheEstimateOptions& options) {
  if (options.enable_shared_kv_cache) {
    CHECK_EQ(options.kv_cache_dtype, "auto")
        << "Shared static storage requires model-dtype Full KV rows.";
    CHECK_EQ(options.max_linear_state_cache_slots, 0)
        << "Shared static storage derives linear capacity from its arena.";
  }
  CacheLayoutOptions layout;
  layout.dtype = options.dtype;
  layout.kv_cache_dtype = options.kv_cache_dtype;
  layout.indexer_cache_dtype = options.indexer_cache_dtype;
  if (options.shared_kpool_tail_len > 0 && model_args.index_kpool_compress()) {
    // A co-located draft uses the target's request slots, even when the
    // standalone draft model would select packed history.
    layout.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
    layout.kpool_tail_len = options.shared_kpool_tail_len;
  } else if (!Platform::is_npu()) {
    layout.kpool_layout = options.kpool_layout;
  }
  layout.block_size = options.block_size;
  layout.kv_split_size = options.kv_split_size;
  layout.cache_namespace = options.cache_namespace;
  layout.layerwise_split_size = options.layerwise_split_size;
  layout.world_size = options.world_size;
  layout.num_speculative_tokens = options.num_speculative_tokens;
  layout.enable_prefix_cache = options.enable_prefix_cache;
  layout.use_npu_nz_layout = options.use_npu_nz_layout;
  if (options.cache_namespace == CacheNamespace::MAIN &&
      options.num_speculative_tokens > 0) {
    const auto& model_type = model_args.model_type();
    const bool qwen_target = is_qwen3_5_target_model_type(model_type);
    // Qwen GDN on A2/A3 uses the stride to select BF16 gate rounding in
    // prefill.
    if (options.instance_role == InstanceRole::PREFILL
            ? qwen_target && Platform::is_npu() && !Platform::is_ascend950()
            : qwen_target || is_glm5_next_target_model_type(model_type)) {
      layout.linear_ssm_checkpoint_stride = options.num_speculative_tokens + 1;
    }
  }
  return layout;
}

int64_t calculate_linear_state_blocks(int64_t state_slot_bytes,
                                      int64_t full_cache_block_size_in_bytes,
                                      const KVCacheEstimateOptions& options) {
  const int64_t cache_size_in_bytes = options.cache_size_in_bytes;
  CHECK_GE(options.max_linear_state_cache_slots, 0)
      << "max_linear_state_cache_slots must be greater than or equal to 0.";
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }
  int64_t max_blocks = std::max<int64_t>(
      kPaddingLinearStateBlocks,
      std::min((cache_size_in_bytes - 1) / state_slot_bytes,
               (cache_size_in_bytes +
                kPaddingLinearStateBlocks * full_cache_block_size_in_bytes) /
                   (state_slot_bytes + full_cache_block_size_in_bytes)));
  if (options.linear_state_cache_block_limit > 0) {
    CHECK_LE(options.max_linear_state_cache_slots,
             options.linear_state_cache_block_limit - kPaddingLinearStateBlocks)
        << "Selected backend supports at most "
        << options.linear_state_cache_block_limit
        << " physical linear-state slots, including "
        << kPaddingLinearStateBlocks << " padding slots.";
    max_blocks = std::min(max_blocks, options.linear_state_cache_block_limit);
  }
  if (options.max_linear_state_cache_slots > 0) {
    const int64_t requested_blocks =
        options.max_linear_state_cache_slots + kPaddingLinearStateBlocks;
    CHECK_LE(requested_blocks, max_blocks)
        << "max_linear_state_cache_slots requires " << requested_blocks
        << " linear-state blocks, but only " << max_blocks
        << " fit in the configured KV cache budget.";
    return requested_blocks;
  }

  if (!options.enable_prefix_cache) {
    int64_t running_seqs_upper_bound = options.max_seqs_per_batch;
    if (options.max_concurrent_requests > 0) {
      running_seqs_upper_bound = running_seqs_upper_bound > 0
                                     ? std::min(running_seqs_upper_bound,
                                                options.max_concurrent_requests)
                                     : options.max_concurrent_requests;
    }
    if (running_seqs_upper_bound <= 0 ||
        running_seqs_upper_bound > max_blocks - kPaddingLinearStateBlocks) {
      return max_blocks;
    }
    return running_seqs_upper_bound + kPaddingLinearStateBlocks;
  }

  // Auto-size: allocate ~47% of cache bytes to linear-state slots (ratio 0.9
  // means linear fraction = 0.9 / 1.9).
  constexpr double kLinearStateFullKvMemoryRatio = 0.9;
  const double linear_memory_fraction =
      kLinearStateFullKvMemoryRatio / (1.0 + kLinearStateFullKvMemoryRatio);
  const double linear_memory_bytes =
      static_cast<double>(cache_size_in_bytes) * linear_memory_fraction;
  const int64_t auto_blocks = std::max<int64_t>(
      static_cast<int64_t>(linear_memory_bytes / state_slot_bytes),
      kPaddingLinearStateBlocks);
  return std::min<int64_t>(auto_blocks, max_blocks);
}

struct DeepSeekV4KVCacheEstimateCost {
  int64_t swa_count = 0;
  int64_t n_c1_layers = 0;
  int64_t n_c2_layers = 0;
  int64_t n_c4_layers = 0;
  int64_t n_c128_layers = 0;
  int64_t constant_swa_bytes = 0;
  int64_t token_unit_bytes = 0;
  int64_t manager_blocks_per_unit = 1;
};

int64_t dsv4_swa_block_count(const ModelCacheLayout& layout,
                             const KVCacheEstimateOptions& options) {
  const int64_t block_size = layout.block_size();
  const int64_t swa_blocks_per_seq =
      util::ceil_div<int64_t>(layout.budget_sliding_window(), block_size);
  const int64_t max_seqs =
      std::max(options.max_seqs_per_batch, static_cast<int64_t>(1));
  int64_t burst_budget =
      std::max(options.max_tokens_per_batch, static_cast<int64_t>(0));
  int64_t publish_unit_blocks = 0;
  if (options.enable_dp_fair_token_budget && options.dp_size > 1 &&
      options.instance_role == InstanceRole::PREFILL) {
    // A zero burst is valid for capacity-only estimates and needs no sharing.
    if (burst_budget > 0) {
      const PrefillPolicy prefill_policy(
          burst_budget,
          options.max_tokens_per_chunk_for_prefill,
          options.enable_chunked_prefill,
          options.enable_dp_fair_token_budget);
      burst_budget =
          prefill_policy.per_dp_group(options.dp_size, options.instance_role);
    }
    if (options.enable_prefix_cache) {
      // Prefix reuse needs the SWA rows of a complete compressed checkpoint.
      publish_unit_blocks = layout.prefix_checkpoint_ratio();
    }
  }
  const int64_t burst_blocks =
      std::max(util::ceil_div(burst_budget, block_size), publish_unit_blocks);
  return swa_blocks_per_seq * max_seqs + burst_blocks + max_seqs + 2;
}

void set_dsv4_compressed_counts(const DeepSeekV4KVCacheEstimateCost& cache_cost,
                                int64_t token_unit_count,
                                KVCacheCapacity& kv_cache_cap) {
  if (cache_cost.n_c1_layers > 0 || cache_cost.n_c2_layers > 0) {
    if (cache_cost.n_c1_layers > 0) {
      kv_cache_cap.c1_count(token_unit_count *
                            cache_cost.manager_blocks_per_unit);
    }
    if (cache_cost.n_c2_layers > 0) {
      kv_cache_cap.c2_count(token_unit_count *
                            cache_cost.manager_blocks_per_unit / 2);
    }
    return;
  }
  if (cache_cost.n_c4_layers > 0 && cache_cost.n_c128_layers > 0) {
    kv_cache_cap.c4_count(32 * token_unit_count);
    kv_cache_cap.c128_count(token_unit_count);
  } else if (cache_cost.n_c4_layers > 0) {
    kv_cache_cap.c4_count(token_unit_count);
  } else if (cache_cost.n_c128_layers > 0) {
    kv_cache_cap.c128_count(token_unit_count);
  }
}

DeepSeekV4KVCacheEstimateCost estimate_dsv4_kv_cache_cost(
    const ModelCacheLayout& layout,
    const KVCacheEstimateOptions& options) {
  DeepSeekV4KVCacheEstimateCost cost;
  cost.swa_count = dsv4_swa_block_count(layout, options);
  int64_t c1_bytes = 0;
  int64_t c2_bytes = 0;
  int64_t c4_bytes = 0;
  int64_t c128_bytes = 0;
  for (const auto& partition : layout.grouped_partitions()) {
    const BlockType pool = layout.cache_tables().pool(partition.id());
    const int64_t bytes = layout.bytes_per_unit(pool);
    if (pool == BlockType::SWA) {
      cost.constant_swa_bytes = cost.swa_count * bytes;
      continue;
    }
    const int64_t layers = static_cast<int64_t>(
        partition.find_component(CacheComponentRole::KEY)->layers.size());
    switch (pool) {
      case BlockType::C1:
        cost.n_c1_layers = layers;
        c1_bytes = bytes;
        break;
      case BlockType::C2:
        cost.n_c2_layers = layers;
        c2_bytes = bytes;
        break;
      case BlockType::C4:
        cost.n_c4_layers = layers;
        c4_bytes = bytes;
        break;
      case BlockType::C128:
        cost.n_c128_layers = layers;
        c128_bytes = bytes;
        break;
      default:
        LOG(FATAL) << "Unsupported history pool";
    }
  }
  if (cost.n_c1_layers > 0 || cost.n_c2_layers > 0) {
    cost.manager_blocks_per_unit = 2;
    cost.token_unit_bytes = 2 * c1_bytes + c2_bytes;
  } else if (cost.n_c4_layers > 0 && cost.n_c128_layers > 0) {
    cost.manager_blocks_per_unit = 128;
    cost.token_unit_bytes = 32 * c4_bytes + c128_bytes;
  } else if (cost.n_c4_layers > 0) {
    cost.manager_blocks_per_unit = 4;
    cost.token_unit_bytes = c4_bytes;
  } else if (cost.n_c128_layers > 0) {
    cost.manager_blocks_per_unit = 128;
    cost.token_unit_bytes = c128_bytes;
  }
  return cost;
}

void init_dsv4_counts(const KVCacheEstimateOptions& options,
                      KVCacheCapacity& kv_cache_cap) {
  const ModelCacheLayout& layout = *kv_cache_cap.model_layout();
  const DeepSeekV4KVCacheEstimateCost cache_cost =
      estimate_dsv4_kv_cache_cost(layout, options);
  CHECK_GE(kv_cache_cap.cache_size_in_bytes(), cache_cost.constant_swa_bytes)
      << "no memory for the minimum DSV4 SWA cache, required="
      << readable_size(cache_cost.constant_swa_bytes)
      << ", available=" << readable_size(kv_cache_cap.cache_size_in_bytes());
  int64_t token_mem =
      kv_cache_cap.cache_size_in_bytes() - cache_cost.constant_swa_bytes;
  if (options.draft_model_args != nullptr) {
    const ModelCacheLayout draft_layout(
        *options.draft_model_args,
        cache_layout_options(*options.draft_model_args,
                             *options.draft_options));
    const DeepSeekV4KVCacheEstimateCost draft_cost =
        estimate_dsv4_kv_cache_cost(draft_layout, *options.draft_options);
    const int64_t constant_bytes =
        cache_cost.constant_swa_bytes + draft_cost.constant_swa_bytes;
    CHECK_GE(kv_cache_cap.cache_size_in_bytes(), constant_bytes)
        << "no memory left for speculative target/draft fixed kv cache "
           "allocation";

    const int64_t common_blocks_per_unit = std::max(
        cache_cost.manager_blocks_per_unit, draft_cost.manager_blocks_per_unit);
    const int64_t target_common_unit_bytes =
        (common_blocks_per_unit / cache_cost.manager_blocks_per_unit) *
        cache_cost.token_unit_bytes;
    const int64_t draft_common_unit_bytes =
        (common_blocks_per_unit / draft_cost.manager_blocks_per_unit) *
        draft_cost.token_unit_bytes;
    const int64_t combined_unit_bytes =
        target_common_unit_bytes + draft_common_unit_bytes;
    const int64_t remaining_bytes =
        kv_cache_cap.cache_size_in_bytes() - constant_bytes;
    if (combined_unit_bytes > 0) {
      CHECK_GE(remaining_bytes, combined_unit_bytes)
          << "minimum DSV4 target/draft SWA caches leave insufficient memory "
             "for one compressed cache unit, swa_required="
          << readable_size(constant_bytes)
          << ", compressed_unit_required=" << readable_size(combined_unit_bytes)
          << ", available="
          << readable_size(kv_cache_cap.cache_size_in_bytes());
    }
    const int64_t token_unit_count =
        combined_unit_bytes > 0 ? remaining_bytes / combined_unit_bytes : 0;

    const int64_t adjusted_cache_size_in_bytes =
        cache_cost.constant_swa_bytes +
        token_unit_count * target_common_unit_bytes;
    CHECK_GT(adjusted_cache_size_in_bytes, 0)
        << "no memory left for speculative target/draft kv cache allocation";
    LOG(INFO) << "speculative kv cache capacity adjusted from "
              << readable_size(kv_cache_cap.cache_size_in_bytes()) << " to "
              << readable_size(adjusted_cache_size_in_bytes)
              << ", target_constant_bytes=" << cache_cost.constant_swa_bytes
              << ", draft_constant_bytes=" << draft_cost.constant_swa_bytes
              << ", target_common_unit_bytes=" << target_common_unit_bytes
              << ", draft_common_unit_bytes=" << draft_common_unit_bytes
              << ", common_blocks_per_unit=" << common_blocks_per_unit
              << ", token_unit_count=" << token_unit_count;
    kv_cache_cap.cache_size_in_bytes(adjusted_cache_size_in_bytes);
    token_mem = token_unit_count * target_common_unit_bytes;
  } else {
    if (cache_cost.token_unit_bytes > 0) {
      CHECK_GE(token_mem, cache_cost.token_unit_bytes)
          << "minimum DSV4 SWA cache leaves insufficient memory for one "
             "compressed cache unit, swa_required="
          << readable_size(cache_cost.constant_swa_bytes)
          << ", compressed_unit_required="
          << readable_size(cache_cost.token_unit_bytes) << ", available="
          << readable_size(kv_cache_cap.cache_size_in_bytes());
    }
  }

  kv_cache_cap.swa_count(cache_cost.swa_count);
  // Keep SWA at the operational minimum calculated above. Prefix-cache entries
  // share this pool; any remaining memory is reserved for compressed history.
  if (cache_cost.token_unit_bytes > 0) {
    const int64_t token_unit_count = token_mem / cache_cost.token_unit_bytes;
    set_dsv4_compressed_counts(cache_cost, token_unit_count, kv_cache_cap);
  }

  if (cache_cost.n_c1_layers > 0) {
    CHECK_GT(kv_cache_cap.c1_count(), 0)
        << "DSV4.1 c1_count must be > 0 when ratio-1 kv-source layers exist";
  }
  if (cache_cost.n_c2_layers > 0) {
    CHECK_GT(kv_cache_cap.c2_count(), 0)
        << "DSV4.1 c2_count must be > 0 when ratio-2 kv-source layers exist";
  }
  if (cache_cost.n_c4_layers > 0) {
    CHECK_GT(kv_cache_cap.c4_count(), 0)
        << "DSV4 c4_count must be > 0 when compress_ratio=4 layers exist";
  }
  if (cache_cost.n_c128_layers > 0) {
    CHECK_GT(kv_cache_cap.c128_count(), 0)
        << "DSV4 c128_count must be > 0 when compress_ratio=128 layers "
           "exist";
  }

  kv_cache_cap.n_blocks(std::max<int64_t>({1,
                                           kv_cache_cap.c1_count(),
                                           kv_cache_cap.c2_count() * 2,
                                           kv_cache_cap.c4_count() * 4,
                                           kv_cache_cap.c128_count() * 128}));
}

void set_shared_capacity(KVCacheCapacity& capacity) {
  const auto& model_layout = *capacity.model_layout();
  StaticKVLayoutSpec spec;
  spec.dtype = model_layout.dtype();
  spec.ssm_dtype = model_layout.ssm_dtype();
  spec.full_row_bytes = static_cast<size_t>(
      model_layout.find_standard_row(/*role=*/KVCacheTensorRole::KEY)
          ->row_stride_bytes());
  spec.conv_row_bytes = static_cast<size_t>(model_layout.conv_row_bytes());
  spec.ssm_row_bytes = static_cast<size_t>(model_layout.ssm_row_bytes());
  spec.checkpoint_stride =
      static_cast<size_t>(model_layout.linear_ssm_checkpoint_stride());
  spec.full_layer_ids.assign(model_layout.full_layers().begin(),
                             model_layout.full_layers().end());
  spec.linear_layer_ids.assign(model_layout.linear_layers().begin(),
                               model_layout.linear_layers().end());
  spec.draft_layer_count = capacity.shared_draft_layers();
  const StaticKVLayout layout(std::move(spec));
  CHECK_LE(layout.slab_bytes(),
           static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  const int64_t slab_bytes = static_cast<int64_t>(layout.slab_bytes());
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  const int64_t slabs = std::min<int64_t>(
      {capacity.cache_size_in_bytes() / slab_bytes,
       static_cast<int64_t>(layout.max_slab_count()),
       max_index / capacity.block_size() /
           static_cast<int64_t>(layout.full_pages_per_slab())});
  const int64_t reserved_slabs =
      static_cast<int64_t>(layout.num_reserved_slabs());
  const int64_t minimum_slabs =
      reserved_slabs + static_cast<int64_t>(layout.num_required_data_slabs(
                           /*full_blocks=*/1, /*linear_states=*/1));
  CHECK_GE(slabs, minimum_slabs)
      << "Static shared KV budget cannot fit padding and one hybrid sequence.";
  const int64_t full_block_bytes =
      static_cast<int64_t>(layout.bank_count() * layout.full_bundle_bytes());
  const int64_t state_bytes = static_cast<int64_t>(
      layout.linear_layer_count() * layout.linear_page_payload_bytes());
  const int64_t slots =
      std::min(1 + (slabs - reserved_slabs) * slab_bytes /
                       std::min(full_block_bytes, state_bytes),
               max_index);
  CHECK_LE(layout.num_linear_groups(), std::numeric_limits<uint32_t>::max());
  capacity.n_blocks(slots)
      .num_linear_state_blocks(slots)
      .shared_slot_bytes(slab_bytes)
      .shared_slab_count(slabs)
      .shared_min_slab_count(minimum_slabs)
      .shared_reserved_slab_count(reserved_slabs)
      .shared_linear_state_slots(
          static_cast<uint32_t>(layout.num_linear_groups()))
      .cache_size_in_bytes(slabs * slab_bytes);
}

int64_t estimate_layerwise_split_block_count(
    const ModelCacheLayout& layout,
    int64_t available_bytes,
    int64_t additional_block_bytes = 0) {
  std::vector<int64_t> owned_bytes_by_rank(layout.layerwise_split_size(),
                                           /*value=*/0);
  int64_t scratch_bytes_per_block = 0;
  for (const auto& row : layout.allocation_rows()) {
    if (row.pool() != BlockType::KV || row.layers().empty()) {
      continue;
    }
    const int64_t bytes = row.bytes_per_unit();
    scratch_bytes_per_block += bytes;
    for (const int32_t id : row.layers()) {
      owned_bytes_by_rank[*layout.layer(id).owner_rank] += bytes;
    }
  }
  const int64_t max_owned_bytes =
      *std::max_element(owned_bytes_by_rank.begin(), owned_bytes_by_rank.end());
  CHECK_GT(max_owned_bytes, 0) << "No layerwise split rank owns a model layer.";
  return available_bytes /
         (max_owned_bytes + scratch_bytes_per_block + additional_block_bytes);
}

int64_t standard_block_bytes(const ModelCacheLayout& layout) {
  if (layout.full_layers().empty()) {
    // All-recurrent models retain one logical KV layer for block IDs.
    return layout.block_size() *
           (layout.slot_size() + layout.scale_slot_size());
  }
  return layout.bytes_per_unit(/*pool=*/BlockType::KV);
}

void init_standard_counts(const KVCacheEstimateOptions& options,
                          KVCacheCapacity* kv_cache_cap) {
  const ModelCacheLayout& layout = *kv_cache_cap->model_layout();
  kv_cache_cap->num_full_attention_layers(layout.full_layers().size())
      .num_linear_attention_layers(layout.linear_layers().size())
      .num_indexer_layers(layout.indexer_layers().size());

  if (options.enable_shared_kv_cache) {
    CHECK_GT(kv_cache_cap->num_full_attention_layers(), 0);
    CHECK_GT(kv_cache_cap->num_linear_attention_layers(), 0);
    CHECK_EQ(layout.layerwise_split_size(), 1);
    CHECK_EQ(layout.index_block_bytes(), 0);
    CHECK_EQ(layout.scale_slot_size(), 0);
    CHECK_EQ(layout.kpool_tail_slot_size(), 0);
    CHECK(!layout.enable_mla());
    CHECK_EQ(layout.linear_key_head_dim(), layout.linear_value_head_dim());
    set_shared_capacity(*kv_cache_cap);
    return;
  }

  const int64_t full_cache_block_size_in_bytes = standard_block_bytes(layout);
  CHECK_GT(full_cache_block_size_in_bytes, 0)
      << "logical block bytes must be positive";
  const int64_t total_state_bytes = layout.bytes_per_unit(BlockType::LINEAR);
  const int64_t num_linear_state_blocks = calculate_linear_state_blocks(
      total_state_bytes, full_cache_block_size_in_bytes, options);
  kv_cache_cap->num_linear_state_blocks(num_linear_state_blocks);
  kv_cache_cap->linear_cache_size_in_bytes(num_linear_state_blocks *
                                           total_state_bytes);
  const int64_t available_full_cache_size_in_bytes =
      kv_cache_cap->cache_size_in_bytes() -
      kv_cache_cap->linear_cache_size_in_bytes();
  CHECK_GT(available_full_cache_size_in_bytes, 0)
      << "No KV cache memory left after reserving linear states";
  if (layout.layerwise_split_size() > 1) {
    kv_cache_cap->n_blocks(estimate_layerwise_split_block_count(
        layout, available_full_cache_size_in_bytes));
  } else {
    kv_cache_cap->n_blocks(available_full_cache_size_in_bytes /
                           full_cache_block_size_in_bytes);
  }
  CHECK_GT(kv_cache_cap->n_blocks(), 0) << "no n_blocks for kv cache";
}

int64_t estimate_memory_budget(const ModelArgs& model_args,
                               const runtime::Options& options,
                               const KVCacheEstimateContext& context) {
  if (context.virtual_memory_cache_size.has_value()) {
    CHECK_GT(*context.virtual_memory_cache_size, 0)
        << "VirtualMemory KV cache budget must be positive";
    LOG(INFO) << "VirtualMemory mode: available memory from PhysicalPagePool: "
              << readable_size(*context.virtual_memory_cache_size);
    return *context.virtual_memory_cache_size;
  }

  CHECK(!context.worker_memory.empty())
      << "KV cache estimation requires worker memory snapshots";
  const int64_t encoder_cache_reserved_bytes =
      options.encoder_cache_size_bytes(model_args);
  int64_t cache_size_in_bytes = std::numeric_limits<int64_t>::max();
  for (size_t i = 0; i < context.worker_memory.size(); ++i) {
    const KVCacheMemorySnapshot& memory = context.worker_memory[i];
    int64_t available_memory =
        memory.available_memory - context.reserved_memory_bytes;
    const int64_t total_memory = memory.total_memory;
    LOG(INFO) << "worker #" << i
              << ": available memory: " << readable_size(available_memory)
              << ", total memory: " << readable_size(total_memory)
              << ". Using max_memory_utilization: "
              << options.max_memory_utilization()
              << ", max_cache_size: " << readable_size(options.max_cache_size())
              << ", encoder_cache_reserved: "
              << readable_size(encoder_cache_reserved_bytes);
    GAUGE_SET(weight_size_in_kilobytes,
              (total_memory - available_memory) / 1024);
    GAUGE_SET(total_memory_size_in_kilobytes, total_memory / 1024);
    if (options.max_memory_utilization() < 1.0) {
      const int64_t buffer_memory = static_cast<int64_t>(
          std::ceil(total_memory * (1.0 - options.max_memory_utilization())));
      available_memory -= buffer_memory;
    }
    if (options.max_cache_size() > 0) {
      available_memory = std::min(available_memory, options.max_cache_size());
    }
    available_memory -= encoder_cache_reserved_bytes;
    cache_size_in_bytes = std::min(cache_size_in_bytes, available_memory);
  }
  return cache_size_in_bytes;
}

}  // namespace

KVCacheEstimateOptions create_kv_cache_estimate_options(
    const ModelArgs& model_args,
    const runtime::Options& options) {
  KVCacheEstimateOptions result;
  result.cache_namespace = options.cache_namespace();
  result.layerwise_split_size = options.layerwise_split_size();
  result.kv_cache_dtype = options.kv_cache_dtype();
  result.indexer_cache_dtype = options.indexer_cache_dtype();
  result.block_size = options.block_size();
  result.max_seqs_per_batch = options.max_seqs_per_batch();
  result.max_tokens_per_batch = options.max_tokens_per_batch();
  result.max_tokens_per_chunk_for_prefill =
      options.max_tokens_per_chunk_for_prefill();
  result.max_linear_state_cache_slots = options.max_linear_state_cache_slots();
  result.enable_chunked_prefill = options.enable_chunked_prefill();
  result.use_npu_nz_layout = use_npu_nz_kv_cache_layout(
      model_args.model_type(), options.enable_prefix_cache());
  result.instance_role = options.instance_role();
  result.num_speculative_tokens = options.num_speculative_tokens();
  result.dp_size = options.dp_size();
  result.enable_dp_fair_token_budget = options.enable_dp_fair_token_budget();
  return result;
}

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const runtime::Options& options,
    const KVCacheEstimateContext& context) {
  const auto budget = estimate_memory_budget(model_args, options, context);
  auto estimate_options = create_kv_cache_estimate_options(model_args, options);
  estimate_options.dtype = context.dtype;
  estimate_options.cache_size_in_bytes = budget;
  estimate_options.shared_kpool_tail_len = context.shared_kpool_tail_len;
  // The MTP single-rank process group collapses TP and CP together.
  const bool single_rank = options.uses_single_rank_draft();
  const int32_t cp_size = single_rank ? 1 : options.cp_size();
  estimate_options.kv_split_size =
      options.kv_split_size() > 0 ? options.kv_split_size() : cp_size;
  estimate_options.world_size = single_rank ? 1 : context.world_size;
  estimate_options.max_concurrent_requests = options.max_concurrent_requests();
  estimate_options.linear_state_cache_block_limit =
      context.linear_state_cache_block_limit;
  estimate_options.enable_prefix_cache = options.enable_prefix_cache();
  if (estimate_options.cache_namespace == CacheNamespace::MAIN) {
    estimate_options.enable_shared_kv_cache =
        KVCacheConfig::get_instance().enable_shared_kv_cache();
  }
  return estimate_kv_cache_capacity(model_args, estimate_options);
}

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options) {
  CHECK_GT(options.cache_size_in_bytes, 0)
      << "Available kv cache size must be greater than 0";
  const bool has_draft = options.draft_model_args != nullptr;
  CHECK_EQ(has_draft, options.draft_options != nullptr)
      << "DeepSeek V4 draft model args and options must be provided together";
  if (has_draft) {
    CHECK(is_deepseek_v4_family(model_args.model_type()))
        << "DSV4 speculative kv cache estimation only supports DeepSeek V4 "
           "target";
    CHECK(is_deepseek_v4_family(options.draft_model_args->model_type()))
        << "DSV4 speculative kv cache estimation only supports DeepSeek V4 "
           "draft";
  }
  KVCacheCapacity kv_cache_cap;
  kv_cache_cap.model_layout(std::make_shared<ModelCacheLayout>(
      model_args, cache_layout_options(model_args, options)));
  const auto& layout = *kv_cache_cap.model_layout();
  if (layout.kpool_tail_slot_size() > 0) {
    CHECK_EQ(layout.layerwise_split_size(), 1)
        << "Compressed KPool requires owned layer caches.";
  }

  kv_cache_cap.cache_size_in_bytes(options.cache_size_in_bytes)
      .slot_size(layout.slot_size())
      .scale_slot_size(layout.scale_slot_size())
      .full_kv_dtype(layout.full_kv_dtype())
      .index_slot_size(layout.index_slot_size())
      .index_block_bytes(layout.index_block_bytes())
      .kpool_layout(layout.kpool_layout())
      .enable_indexer_cache_quant(layout.enable_indexer_cache_quant())
      .enable_mla_kv_cache_quant(layout.enable_mla_kv_cache_quant())
      .linear_slot_size(layout.linear_slot_size())
      .linear_conv_state_len(layout.linear_conv_state_len())
      .linear_ssm_checkpoint_stride(layout.linear_ssm_checkpoint_stride())
      .kpool_tail_len(layout.kpool_tail_len())
      .kpool_tail_slot_size(layout.kpool_tail_slot_size())
      .n_layers(layout.num_layers())
      .block_size(layout.block_size())
      .kv_split_size(layout.kv_split_size());

  if (layout.is_grouped()) {
    init_dsv4_counts(options, kv_cache_cap);
  } else {
    init_standard_counts(options, &kv_cache_cap);
  }
  return kv_cache_cap;
}

KVCacheCapacity estimate_speculative_kv_cache_capacity(
    KVCacheCapacity target_cap,
    const KVCacheCapacity& draft_cap) {
  CHECK_EQ(target_cap.block_size(), draft_cap.block_size());
  const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                  draft_cap.cache_size_in_bytes());
  if (target_cap.shared_slot_bytes() > 0) {
    CHECK_EQ(draft_cap.shared_slot_bytes(), 0);
    CHECK_EQ(draft_cap.linear_cache_size_in_bytes(), 0);
    CHECK_EQ(draft_cap.num_full_attention_layers(), draft_cap.n_layers());
    CHECK_EQ(draft_cap.index_block_bytes(), 0);
    CHECK_EQ(draft_cap.scale_slot_size(), 0);
    CHECK_EQ(target_cap.slot_size(), draft_cap.slot_size())
        << "Shared draft requires the target Full row geometry";
    target_cap.shared_draft_layers(draft_cap.n_layers())
        .cache_size_in_bytes(budget);
    set_shared_capacity(target_cap);
    return target_cap;
  }

  int64_t draft_state_bytes = draft_cap.linear_cache_size_in_bytes();
  if (target_cap.kpool_tail_slot_size() > 0 &&
      draft_cap.kpool_tail_slot_size() > 0) {
    CHECK_EQ(draft_cap.num_linear_attention_layers(), 0);
    draft_state_bytes = draft_cap.num_indexer_layers() *
                        target_cap.num_linear_state_blocks() *
                        draft_cap.model_layout()->shared_kpool_tail_slot_size(
                            target_cap.kpool_tail_len());
  }
  const int64_t full_cache_bytes =
      budget - target_cap.linear_cache_size_in_bytes() - draft_state_bytes;
  CHECK_GT(full_cache_bytes, 0)
      << "no memory left after reserving target and draft state caches";

  const auto& target_layout = *target_cap.model_layout();
  const int64_t draft_block_bytes =
      standard_block_bytes(*draft_cap.model_layout());
  const int64_t n_blocks =
      target_layout.layerwise_split_size() > 1
          ? estimate_layerwise_split_block_count(
                target_layout, full_cache_bytes, draft_block_bytes)
          : full_cache_bytes /
                (standard_block_bytes(target_layout) + draft_block_bytes);
  CHECK_GT(n_blocks, 0) << "no memory for kv cache";
  target_cap.n_blocks(n_blocks).cache_size_in_bytes(budget);
  return target_cap;
}

}  // namespace xllm
