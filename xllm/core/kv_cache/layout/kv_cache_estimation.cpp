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
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/util/tensor_helper.h"
#include "framework/model/model_args.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

namespace {

CacheLayoutOptions cache_layout_options(const KVCacheEstimateOptions& options) {
  if (options.kv_cache_dtype == "fp8_e4m3") {
    CHECK(!options.enable_shared_kv_cache)
        << "Shared static storage requires model-dtype Full KV rows.";
  }
  CacheLayoutOptions layout;
  layout.dtype = options.dtype;
  layout.kv_cache_dtype = options.kv_cache_dtype;
  layout.indexer_cache_dtype = options.indexer_cache_dtype;
  if (!Platform::is_npu()) {
    layout.kpool_layout = options.kpool_layout;
  }
  layout.block_size = options.block_size;
  layout.kv_split_size = options.kv_split_size;
  layout.world_size = options.world_size;
  layout.n_local_kv_heads = options.n_local_kv_heads;
  layout.n_local_linear_k_heads = options.n_local_linear_k_heads;
  layout.n_local_linear_v_heads = options.n_local_linear_v_heads;
  layout.num_speculative_tokens = options.num_speculative_tokens;
  layout.is_draft_engine = options.is_draft_engine;
  layout.enable_prefix_cache = options.enable_prefix_cache;
  layout.instance_role = options.instance_role;
  return layout;
}

int64_t standard_full_cache_block_size_in_bytes(
    const KVCacheCapacity& kv_cache_cap) {
  const int64_t full_attention_layers =
      std::max<int64_t>(kv_cache_cap.num_full_attention_layers(), 1);
  const int64_t indexer_layers = kv_cache_cap.num_indexer_layers();
  CHECK_GE(indexer_layers, 0) << "num_indexer_layers must be non-negative";
  CHECK_LE(indexer_layers, full_attention_layers)
      << "num_indexer_layers cannot exceed full-attention layers";
  const int64_t logical_block_bytes =
      kv_cache_cap.block_size() *
          (full_attention_layers *
           (kv_cache_cap.slot_size() + kv_cache_cap.scale_slot_size())) +
      indexer_layers * kv_cache_cap.index_block_bytes();
  CHECK_GT(logical_block_bytes, 0) << "logical block bytes must be positive";
  return logical_block_bytes;
}

int64_t max_linear_state_blocks(int64_t cache_size_in_bytes,
                                int64_t state_slot_bytes,
                                int64_t full_cache_block_size_in_bytes) {
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }

  CHECK_GT(cache_size_in_bytes, 0);
  CHECK_GT(full_cache_block_size_in_bytes, 0);

  int64_t max_linear_blocks = (cache_size_in_bytes - 1) / state_slot_bytes;
  const int64_t balanced_max_linear_blocks =
      (cache_size_in_bytes +
       kPaddingLinearStateBlocks * full_cache_block_size_in_bytes) /
      (state_slot_bytes + full_cache_block_size_in_bytes);
  max_linear_blocks = std::min(max_linear_blocks, balanced_max_linear_blocks);

  return std::max<int64_t>(max_linear_blocks, kPaddingLinearStateBlocks);
}

int64_t calculate_linear_state_blocks(int64_t cache_size_in_bytes,
                                      int64_t state_slot_bytes,
                                      int64_t full_cache_block_size_in_bytes,
                                      const KVCacheEstimateOptions& options) {
  CHECK_GE(options.max_linear_state_cache_slots, 0)
      << "max_linear_state_cache_slots must be greater than or equal to 0.";
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }
  const int64_t max_blocks = max_linear_state_blocks(
      cache_size_in_bytes, state_slot_bytes, full_cache_block_size_in_bytes);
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
    if (running_seqs_upper_bound <= 0) {
      return max_blocks;
    }
    if (running_seqs_upper_bound > max_blocks - kPaddingLinearStateBlocks) {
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
  // Both bounds already sit at or above kPaddingLinearStateBlocks (auto_blocks
  // is floored above; max_blocks is floored in max_linear_state_blocks), so the
  // min of the two cannot drop below it.
  return std::min<int64_t>(auto_blocks, max_blocks);
}

int64_t dsv4_common_unit_bytes(const DeepSeekV4KVCacheEstimateCost& cache_cost,
                               int64_t common_blocks_per_unit) {
  CHECK_GT(cache_cost.manager_blocks_per_unit, 0);
  CHECK_EQ(common_blocks_per_unit % cache_cost.manager_blocks_per_unit, 0);
  const int64_t compressed_units =
      common_blocks_per_unit / cache_cost.manager_blocks_per_unit;
  return compressed_units * cache_cost.token_unit_bytes;
}

int64_t dsv4_swa_block_count(const ModelCacheLayout& layout,
                             const KVCacheEstimateOptions& options) {
  const int64_t block_size = options.block_size;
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
    const int64_t bytes = layout.grouped_block_bytes(partition);
    if (partition.is_sliding_window()) {
      cost.swa_bytes_per_block = bytes;
      continue;
    }
    const int64_t layers = static_cast<int64_t>(
        partition.find_component(CacheComponentRole::KEY)->layers.size());
    switch (partition.compression_ratio()) {
      case 1:
        cost.n_c1_layers = layers;
        c1_bytes = bytes;
        break;
      case 2:
        cost.n_c2_layers = layers;
        c2_bytes = bytes;
        break;
      case 4:
        cost.n_c4_layers = layers;
        c4_bytes = bytes;
        break;
      case 128:
        cost.n_c128_layers = layers;
        c128_bytes = bytes;
        break;
      default:
        LOG(FATAL) << "Unsupported compressed cache ratio";
    }
  }
  cost.constant_swa_bytes = cost.swa_count * cost.swa_bytes_per_block;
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

void init_dsv4_counts(const ModelCacheLayout& layout,
                      const KVCacheEstimateOptions& options,
                      KVCacheCapacity& kv_cache_cap) {
  const DeepSeekV4KVCacheEstimateCost cache_cost =
      estimate_dsv4_kv_cache_cost(layout, options);
  CHECK_GE(kv_cache_cap.cache_size_in_bytes(), cache_cost.constant_swa_bytes)
      << "no memory for the minimum DSV4 SWA cache, required="
      << readable_size(cache_cost.constant_swa_bytes)
      << ", available=" << readable_size(kv_cache_cap.cache_size_in_bytes());
  int64_t token_mem =
      kv_cache_cap.cache_size_in_bytes() - cache_cost.constant_swa_bytes;
  if (options.draft_model_args != nullptr) {
    CHECK(options.draft_options != nullptr)
        << "DSV4 draft options must be provided with draft model args";
    const ModelCacheLayout draft_layout(
        *options.draft_model_args,
        cache_layout_options(*options.draft_options));
    CHECK(draft_layout.is_grouped())
        << "DSV4 speculative kv cache estimation only supports DeepSeek V4 "
           "draft";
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
        dsv4_common_unit_bytes(cache_cost, common_blocks_per_unit);
    const int64_t draft_common_unit_bytes =
        dsv4_common_unit_bytes(draft_cost, common_blocks_per_unit);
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
    CHECK(options.draft_options == nullptr)
        << "DSV4 draft options require draft model args";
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
  kv_cache_cap.c1_count(0);
  kv_cache_cap.c2_count(0);
  kv_cache_cap.c4_count(0);
  kv_cache_cap.c128_count(0);
  // Keep SWA at the operational minimum calculated above. Prefix-cache entries
  // share this pool; any remaining memory is reserved for compressed history.
  if (cache_cost.token_unit_bytes > 0 && token_mem > 0) {
    const int64_t token_unit_count = token_mem / cache_cost.token_unit_bytes;
    set_dsv4_compressed_counts(cache_cost, token_unit_count, kv_cache_cap);
  }

  CHECK_GT(kv_cache_cap.swa_count(), 0) << "DSV4 swa_count must be > 0";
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

  int64_t manager_base_blocks = 0;
  if (cache_cost.n_c1_layers > 0) {
    manager_base_blocks =
        std::max(manager_base_blocks, kv_cache_cap.c1_count());
  }
  if (cache_cost.n_c2_layers > 0) {
    manager_base_blocks =
        std::max(manager_base_blocks, kv_cache_cap.c2_count() * 2);
  }
  if (cache_cost.n_c4_layers > 0) {
    manager_base_blocks =
        std::max(manager_base_blocks, kv_cache_cap.c4_count() * 4);
  }
  if (cache_cost.n_c128_layers > 0) {
    manager_base_blocks =
        std::max(manager_base_blocks, kv_cache_cap.c128_count() * 128);
  }
  kv_cache_cap.n_blocks(std::max<int64_t>(manager_base_blocks, 1));
}

StaticKVLayoutSpec shared_layout_spec(const ModelCacheLayout& layout) {
  StaticKVLayoutSpec spec;
  spec.dtype = layout.dtype();
  spec.ssm_dtype = layout.ssm_dtype();
  spec.full_row_bytes =
      static_cast<size_t>(layout.slot_size() / 2 * layout.block_size());
  spec.conv_row_bytes = static_cast<size_t>(layout.conv_row_bytes());
  spec.ssm_row_bytes = static_cast<size_t>(layout.ssm_row_bytes());
  spec.checkpoint_stride =
      static_cast<size_t>(layout.linear_ssm_checkpoint_stride());
  spec.full_layer_ids.reserve(layout.full_layers().size());
  spec.linear_layer_ids.reserve(layout.linear_layers().size());
  spec.full_layer_ids.assign(layout.full_layers().begin(),
                             layout.full_layers().end());
  spec.linear_layer_ids.assign(layout.linear_layers().begin(),
                               layout.linear_layers().end());
  return spec;
}

void init_shared_counts(const ModelCacheLayout& model_layout,
                        const KVCacheEstimateOptions& options,
                        KVCacheCapacity* capacity) {
  CHECK_GT(capacity->num_full_attention_layers(), 0);
  CHECK_GT(capacity->num_linear_attention_layers(), 0);
  CHECK_EQ(options.layerwise_split_size, 1);
  CHECK_EQ(options.max_linear_state_cache_slots, 0)
      << "Shared static storage derives linear capacity from its arena.";
  CHECK_EQ(options.kv_cache_dtype, "auto")
      << "Shared static storage requires model-dtype Full KV rows.";
  CHECK_EQ(options.embedding_context_bytes_per_block, 0);
  CHECK_EQ(capacity->index_block_bytes(), 0);
  CHECK_EQ(capacity->scale_slot_size(), 0);
  CHECK_EQ(capacity->kpool_tail_slot_size(), 0);
  CHECK(!model_layout.enable_mla());
  CHECK_EQ(model_layout.linear_key_head_dim(),
           model_layout.linear_value_head_dim());
  StaticKVLayoutSpec spec = shared_layout_spec(model_layout);
  const StaticKVLayout layout(std::move(spec));
  CHECK_LE(layout.slab_bytes(),
           static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  const int64_t slab_bytes = static_cast<int64_t>(layout.slab_bytes());
  int64_t slabs = std::min(capacity->cache_size_in_bytes() / slab_bytes,
                           static_cast<int64_t>(layout.max_slab_count()));
  // Native token slots and recurrent row indices use int32. Bound the dense
  // arena, not the unrelated logical-ID mapping-table length.
  const size_t max_index = std::numeric_limits<int32_t>::max();
  const size_t full_rows = layout.rows_per_slab(KVCacheTensorRole::KEY);
  CHECK_LE(full_rows, max_index / capacity->block_size());
  slabs = std::min(
      slabs,
      static_cast<int64_t>(max_index / capacity->block_size() / full_rows));
  for (const KVCacheTensorRole role :
       {KVCacheTensorRole::CONV, KVCacheTensorRole::SSM}) {
    slabs = std::min(
        slabs, static_cast<int64_t>(max_index / layout.rows_per_slab(role)));
  }
  const auto slabs_for = [&layout](size_t count, KVCacheTensorRole role) {
    const size_t objects_per_slab = layout.objects_per_slab(role);
    return count / objects_per_slab +
           static_cast<size_t>(count % objects_per_slab != 0);
  };
  // Mirrored groups supply every bank together, preserving shared role leases.
  const int64_t minimum_slabs = static_cast<int64_t>(
      layout.num_reserved_slabs() + slabs_for(1, KVCacheTensorRole::KEY) +
      slabs_for(layout.linear_objects_per_state(), KVCacheTensorRole::CONV) +
      slabs_for(layout.linear_objects_per_state(), KVCacheTensorRole::SSM));
  CHECK_GE(slabs, minimum_slabs)
      << "Static shared KV budget cannot fit padding and one hybrid sequence.";
  const int64_t full_block_bytes = static_cast<int64_t>(
      layout.full_layer_count() * layout.full_pair_bytes());
  const int64_t linear_state_bytes = static_cast<int64_t>(
      layout.linear_layer_count() *
      (layout.conv_row_bytes() + layout.ssm_bundle_bytes()));
  const int64_t allocatable_slabs =
      slabs - static_cast<int64_t>(layout.num_reserved_slabs());
  const int64_t logical_capacity =
      std::min<int64_t>(1 + allocatable_slabs * slab_bytes /
                                std::min(full_block_bytes, linear_state_bytes),
                        std::numeric_limits<int32_t>::max());
  CHECK_LE(layout.num_linear_groups(), std::numeric_limits<uint32_t>::max());
  capacity->n_blocks(logical_capacity)
      .num_linear_state_blocks(logical_capacity)
      .shared_slot_bytes(slab_bytes)
      .shared_slab_count(slabs)
      .shared_min_slab_count(minimum_slabs)
      .shared_reserved_slab_count(
          static_cast<int64_t>(layout.num_reserved_slabs()))
      .shared_linear_state_slots(
          static_cast<uint32_t>(layout.num_linear_groups()))
      .cache_size_in_bytes(slabs * slab_bytes)
      .linear_cache_size_in_bytes(0);
}

void init_standard_counts(const ModelCacheLayout& layout,
                          const KVCacheEstimateOptions& options,
                          KVCacheCapacity* kv_cache_cap) {
  kv_cache_cap->num_full_attention_layers(layout.full_layers().size())
      .num_linear_attention_layers(layout.linear_layers().size())
      .num_indexer_layers(layout.indexer_layers().size());

  if (options.enable_shared_kv_cache) {
    init_shared_counts(layout, options, kv_cache_cap);
    return;
  }

  CHECK_GE(options.embedding_context_bytes_per_block, 0);
  const int64_t full_cache_block_size_in_bytes =
      standard_full_cache_block_size_in_bytes(*kv_cache_cap) +
      options.embedding_context_bytes_per_block;
  const int64_t gdn_state_bytes = kv_cache_cap->num_linear_attention_layers() *
                                  kv_cache_cap->linear_slot_size();
  const int64_t kpool_state_bytes =
      kv_cache_cap->num_indexer_layers() * kv_cache_cap->kpool_tail_slot_size();
  const int64_t total_state_bytes = gdn_state_bytes + kpool_state_bytes;
  int64_t num_linear_state_blocks =
      calculate_linear_state_blocks(kv_cache_cap->cache_size_in_bytes(),
                                    total_state_bytes,
                                    full_cache_block_size_in_bytes,
                                    options);
  CHECK_GE(options.linear_state_cache_block_limit, 0);
  if (options.linear_state_cache_block_limit > 0 &&
      kv_cache_cap->num_linear_attention_layers() > 0) {
    CHECK_LE(options.max_linear_state_cache_slots + kPaddingLinearStateBlocks,
             options.linear_state_cache_block_limit)
        << "Selected backend supports at most "
        << options.linear_state_cache_block_limit
        << " physical linear-state slots, including "
        << kPaddingLinearStateBlocks << " padding slots.";
    num_linear_state_blocks = std::min(num_linear_state_blocks,
                                       options.linear_state_cache_block_limit);
  }
  kv_cache_cap->num_linear_state_blocks(num_linear_state_blocks);
  kv_cache_cap->linear_cache_size_in_bytes(
      kv_cache_cap->num_linear_state_blocks() * total_state_bytes);
  const int64_t available_full_cache_size_in_bytes =
      kv_cache_cap->cache_size_in_bytes() -
      kv_cache_cap->linear_cache_size_in_bytes();
  if (total_state_bytes > 0) {
    CHECK_GT(kv_cache_cap->cache_size_in_bytes(),
             kv_cache_cap->linear_cache_size_in_bytes())
        << "failed to reserve linear state cache for linear-attention "
           "layers: "
        << "max_seqs_per_batch (" << options.max_seqs_per_batch
        << ") is too large. Please reduce max_seqs_per_batch to less than "
        << kv_cache_cap->cache_size_in_bytes() / total_state_bytes - 2;
  }
  CHECK_GT(available_full_cache_size_in_bytes, 0)
      << "no memory left for full-attention kv cache after reserving linear "
         "state cache";
  if (options.layerwise_split_size > 1) {
    kv_cache_cap->n_blocks(estimate_layerwise_split_block_count(
        layout,
        options.layerwise_split_size,
        *kv_cache_cap,
        available_full_cache_size_in_bytes,
        options.embedding_context_bytes_per_block));
  } else {
    kv_cache_cap->n_blocks(available_full_cache_size_in_bytes /
                           full_cache_block_size_in_bytes);
  }
  CHECK_GT(kv_cache_cap->n_blocks(), 0) << "no n_blocks for kv cache";
}

}  // namespace

SharedKPoolPlan plan_shared_kpool(KVCacheCapacity target_cap,
                                  KVCacheCapacity draft_cap,
                                  const ModelArgs& draft_args) {
  CHECK_EQ(target_cap.block_size(), draft_cap.block_size());
  CHECK_GT(target_cap.kpool_tail_slot_size(), 0);
  CHECK_GT(draft_cap.kpool_tail_slot_size(), 0);
  CHECK_EQ(draft_cap.num_linear_attention_layers(), 0);
  // The draft serves the target's requests, so it keeps the target's request
  // slots and verify window instead of its standalone estimate.
  const int64_t draft_tail_len =
      std::max<int64_t>(target_cap.kpool_tail_len(), draft_args.index_kpool());
  auto draft_layout = std::make_shared<ModelCacheLayout>(
      draft_cap.model_layout()->with_kpool_tail_len(draft_tail_len));
  const int64_t draft_tail_slot_size = draft_layout->kpool_tail_slot_size();
  draft_cap.model_layout(std::move(draft_layout));
  draft_cap.num_linear_state_blocks(target_cap.num_linear_state_blocks())
      .kpool_tail_len(draft_tail_len)
      .kpool_tail_slot_size(draft_tail_slot_size)
      .linear_cache_size_in_bytes(draft_cap.num_indexer_layers() *
                                  target_cap.num_linear_state_blocks() *
                                  draft_tail_slot_size);
  const int64_t state_bytes = target_cap.linear_cache_size_in_bytes() +
                              draft_cap.linear_cache_size_in_bytes();
  const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                  draft_cap.cache_size_in_bytes());
  CHECK_GT(budget, state_bytes)
      << "no memory left after reserving target and draft KPool request state";
  const int64_t block_bytes =
      standard_full_cache_block_size_in_bytes(target_cap) +
      standard_full_cache_block_size_in_bytes(draft_cap);
  const int64_t n_blocks = (budget - state_bytes) / block_bytes;
  CHECK_GT(n_blocks, 0) << "no memory for a shared KPool block";
  target_cap.n_blocks(n_blocks).cache_size_in_bytes(budget);
  draft_cap.n_blocks(n_blocks).cache_size_in_bytes(budget);
  return {std::move(target_cap), std::move(draft_cap)};
}

SharedStaticKVCachePlan plan_shared_static_kv_cache(KVCacheCapacity target_cap,
                                                    KVCacheCapacity draft_cap) {
  CHECK_GT(target_cap.shared_slot_bytes(), 0);
  CHECK_EQ(target_cap.linear_cache_size_in_bytes(), 0);
  CHECK_EQ(draft_cap.shared_slot_bytes(), 0);
  CHECK_EQ(draft_cap.num_linear_attention_layers(), 0);
  CHECK_EQ(draft_cap.linear_cache_size_in_bytes(), 0);
  CHECK_EQ(draft_cap.num_full_attention_layers(), draft_cap.n_layers());
  CHECK_GT(draft_cap.n_layers(), 0);
  CHECK_EQ(draft_cap.index_block_bytes(), 0);
  CHECK_EQ(draft_cap.scale_slot_size(), 0);
  CHECK_EQ(target_cap.block_size(), draft_cap.block_size());
  CHECK_EQ(target_cap.slot_size(), draft_cap.slot_size())
      << "Shared draft requires the target Full row geometry";
  const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                  draft_cap.cache_size_in_bytes());
  StaticKVLayoutSpec spec = shared_layout_spec(*target_cap.model_layout());
  spec.draft_layer_count = static_cast<size_t>(draft_cap.n_layers());
  const StaticKVLayout layout(std::move(spec));
  const int64_t slab_bytes = static_cast<int64_t>(layout.slab_bytes());
  int64_t slabs = std::min(budget / slab_bytes,
                           static_cast<int64_t>(layout.max_slab_count()));
  const int64_t full_pages = static_cast<int64_t>(layout.full_pages_per_slab());
  slabs = std::min(slabs,
                   std::numeric_limits<int32_t>::max() /
                       target_cap.block_size() / full_pages);
  const auto slabs_for = [&layout](size_t count, KVCacheTensorRole role) {
    const size_t per_slab = layout.objects_per_slab(role);
    return count / per_slab + static_cast<size_t>(count % per_slab != 0);
  };
  const int64_t reserved_slabs =
      static_cast<int64_t>(layout.num_reserved_slabs());
  const int64_t minimum_slabs = static_cast<int64_t>(
      reserved_slabs + slabs_for(1, KVCacheTensorRole::KEY) +
      slabs_for(layout.linear_objects_per_state(), KVCacheTensorRole::CONV) +
      slabs_for(layout.linear_objects_per_state(), KVCacheTensorRole::SSM));
  CHECK_GE(slabs, minimum_slabs)
      << "Shared target and draft budget cannot fit one hybrid sequence";
  const int64_t full_block_bytes =
      static_cast<int64_t>(layout.bank_count() * layout.full_bundle_bytes());
  const int64_t state_bytes = static_cast<int64_t>(
      layout.linear_layer_count() *
      (layout.conv_row_bytes() + layout.ssm_bundle_bytes()));
  const int64_t slots =
      std::min<int64_t>(1 + (slabs - reserved_slabs) * slab_bytes /
                                std::min(full_block_bytes, state_bytes),
                        std::numeric_limits<int32_t>::max());
  target_cap.n_blocks(slots)
      .num_linear_state_blocks(slots)
      .shared_draft_layers(draft_cap.n_layers())
      .shared_slot_bytes(slab_bytes)
      .shared_slab_count(slabs)
      .shared_min_slab_count(minimum_slabs)
      .shared_reserved_slab_count(reserved_slabs)
      .cache_size_in_bytes(slabs * slab_bytes);
  // Target owns the arena; the draft only borrows its companion-bank views.
  draft_cap.n_blocks(slots)
      .shared_draft_layers(draft_cap.n_layers())
      .cache_size_in_bytes(0);
  return {std::move(target_cap), std::move(draft_cap)};
}

int64_t estimate_layerwise_split_block_count(
    const ModelCacheLayout& layout,
    int32_t layerwise_split_size,
    const KVCacheCapacity& kv_cache_cap,
    int64_t available_bytes,
    int64_t additional_block_bytes) {
  const int64_t kv_bytes_per_block =
      kv_cache_cap.block_size() *
      (kv_cache_cap.slot_size() + kv_cache_cap.scale_slot_size());
  std::vector<int64_t> owned_bytes_by_rank(layerwise_split_size, /*value=*/0);
  const int64_t index_block_bytes = kv_cache_cap.index_block_bytes();
  bool any_indexer_layer = false;
  for (const int32_t layer_id : layout.full_layers()) {
    const bool has_indexer = index_block_bytes > 0 &&
                             std::binary_search(layout.indexer_layers().begin(),
                                                layout.indexer_layers().end(),
                                                layer_id);
    any_indexer_layer |= has_indexer;
    owned_bytes_by_rank[layer_id % layerwise_split_size] +=
        kv_bytes_per_block + (has_indexer ? index_block_bytes : 0);
  }

  const int64_t scratch_bytes_per_block =
      kv_bytes_per_block + (any_indexer_layer ? index_block_bytes : 0);
  CHECK_GT(scratch_bytes_per_block, 0);
  const int64_t max_owned_bytes =
      *std::max_element(owned_bytes_by_rank.begin(), owned_bytes_by_rank.end());
  CHECK_GT(max_owned_bytes, 0) << "No layerwise split rank owns a model layer.";
  const int64_t block_count =
      available_bytes /
      (max_owned_bytes + scratch_bytes_per_block + additional_block_bytes);
  CHECK_GT(block_count, 0) << "No memory for one layerwise split block.";
  return block_count;
}

int64_t KVCacheEstimator::estimate_memory_budget(
    const runtime::Options& options,
    const KVCacheEstimateContext& context) const {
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
      context.is_multimodal ? options.max_encoder_cache_size() * 1024 * 1024
                            : 0;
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

KVCacheCapacity KVCacheEstimator::estimate(
    const runtime::Options& options,
    const KVCacheEstimateContext& context) const {
  KVCacheEstimateOptions estimate_options;
  estimate_options.dtype = context.dtype;
  estimate_options.enable_shared_kv_cache =
      KVCacheConfig::get_instance().enable_shared_kv_cache() &&
      !options.is_draft_engine();
  estimate_options.kv_cache_dtype = options.kv_cache_dtype();
  estimate_options.indexer_cache_dtype = options.indexer_cache_dtype();
  estimate_options.cache_size_in_bytes =
      estimate_memory_budget(options, context);
  estimate_options.block_size = options.block_size();
  estimate_options.kv_split_size =
      options.kv_split_size() > 0 ? options.kv_split_size() : options.cp_size();
  estimate_options.world_size = context.world_size;
  estimate_options.max_seqs_per_batch =
      static_cast<int64_t>(options.max_seqs_per_batch());
  estimate_options.max_concurrent_requests = options.max_concurrent_requests();
  estimate_options.max_tokens_per_batch =
      static_cast<int64_t>(options.max_tokens_per_batch());
  estimate_options.max_tokens_per_chunk_for_prefill =
      static_cast<int64_t>(options.max_tokens_per_chunk_for_prefill());
  estimate_options.max_linear_state_cache_slots =
      options.max_linear_state_cache_slots();
  estimate_options.linear_state_cache_block_limit =
      context.linear_state_cache_block_limit;
  estimate_options.is_draft_engine = options.is_draft_engine();
  estimate_options.enable_chunked_prefill = options.enable_chunked_prefill();
  estimate_options.enable_schedule_overlap = options.enable_schedule_overlap();
  estimate_options.enable_prefix_cache =
      options.enable_prefix_cache() &&
      (!estimate_options.is_draft_engine ||
       !SpeculativeConfig::is_mtp_algorithm(options.speculative_algorithm()));
  estimate_options.enable_disagg_pd = options.enable_disagg_pd();
  estimate_options.instance_role = options.instance_role();
  estimate_options.num_speculative_tokens = options.num_speculative_tokens();
  estimate_options.dp_size = options.dp_size();
  estimate_options.enable_dp_fair_token_budget =
      options.enable_dp_fair_token_budget();
  if (!context.is_multimodal) {
    if (options.enable_mtp_draft_body_tp1() && options.is_draft_engine()) {
      estimate_options.world_size = 1;
    }
    estimate_options.layerwise_split_size =
        options.is_draft_engine() ? 1 : options.layerwise_split_size();
  }

  return estimate(std::move(estimate_options));
}

namespace {

KVCacheCapacity estimate_layout_capacity(
    std::shared_ptr<const ModelCacheLayout> model_layout,
    const KVCacheEstimateOptions& options) {
  KVCacheCapacity kv_cache_cap;
  kv_cache_cap.cache_size_in_bytes(
      std::max<int64_t>(options.cache_size_in_bytes, 0));
  CHECK_GT(kv_cache_cap.cache_size_in_bytes(), 0)
      << "Available kv cache size must be greater than 0";
  const ModelCacheLayout& layout = *model_layout;
  const bool enable_dsv4_estimation = layout.is_grouped();
  if (options.draft_model_args != nullptr) {
    CHECK(enable_dsv4_estimation) << "DSV4 speculative kv cache estimation "
                                     "only supports DeepSeek V4 target";
  }
  kv_cache_cap.model_layout(std::move(model_layout))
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
  if (layout.kpool_tail_slot_size() > 0) {
    CHECK_EQ(options.layerwise_split_size, 1)
        << "Compressed KPool requires owned layer caches.";
  }

  if (enable_dsv4_estimation) {
    init_dsv4_counts(layout, options, kv_cache_cap);
  } else {
    init_standard_counts(layout, options, &kv_cache_cap);
  }
  return kv_cache_cap;
}

}  // namespace

KVCacheCapacity KVCacheEstimator::estimate(
    KVCacheEstimateOptions options) const {
  CacheLayoutOptions layout_options = cache_layout_options(options);
  // Runtime consumers provide topology; the model adapter alone resolves heads.
  layout_options.n_local_kv_heads.reset();
  layout_options.n_local_linear_k_heads.reset();
  layout_options.n_local_linear_v_heads.reset();
  return estimate_layout_capacity(
      std::make_shared<ModelCacheLayout>(model_args_, layout_options), options);
}

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options) {
  return estimate_layout_capacity(
      std::make_shared<ModelCacheLayout>(model_args,
                                         cache_layout_options(options)),
      options);
}

KVCacheCapacity combine_target_and_draft_kv_cache_capacity(
    KVCacheCapacity target_cap,
    const KVCacheCapacity& draft_cap,
    const ModelArgs& target_args,
    const ModelArgs& draft_args,
    int32_t layerwise_split_size) {
  if (target_cap.kpool_tail_slot_size() > 0 &&
      draft_cap.kpool_tail_slot_size() > 0) {
    return plan_shared_kpool(std::move(target_cap), draft_cap, draft_args)
        .target;
  }

  CHECK_EQ(target_cap.block_size(), draft_cap.block_size())
      << "target and draft kv cache block size must be the same";
  const int64_t cache_size_in_bytes = std::min(target_cap.cache_size_in_bytes(),
                                               draft_cap.cache_size_in_bytes());
  const int64_t full_cache_bytes = cache_size_in_bytes -
                                   target_cap.linear_cache_size_in_bytes() -
                                   draft_cap.linear_cache_size_in_bytes();
  CHECK_GT(full_cache_bytes, 0)
      << "no memory left for speculative full-attention kv cache after "
         "reserving target and draft state caches";

  // The draft's block can be larger than the target's, such as full attention
  // against an MLA target.
  const int64_t draft_block_bytes =
      standard_full_cache_block_size_in_bytes(draft_cap);
  const int64_t n_blocks =
      layerwise_split_size > 1
          ? estimate_layerwise_split_block_count(target_args,
                                                 layerwise_split_size,
                                                 target_cap,
                                                 full_cache_bytes,
                                                 draft_block_bytes)
          : full_cache_bytes /
                (standard_full_cache_block_size_in_bytes(target_cap) +
                 draft_block_bytes);
  CHECK_GT(n_blocks, 0) << "no memory for kv cache";
  target_cap.n_blocks(n_blocks).cache_size_in_bytes(cache_size_in_bytes);
  return target_cap;
}

}  // namespace xllm
