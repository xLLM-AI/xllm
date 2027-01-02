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
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/metrics.h"
#include "core/common/prefill_policy.h"
#include "core/common/types.h"
#include "core/framework/allocator/vmm_arena_capacity.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/kv_cache_layout_policy.h"
#include "core/kv_cache/layout/static_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "framework/model/model_args.h"
#include "util/pretty_print.h"
#include "util/utils.h"

namespace xllm {

namespace {

CacheLayoutOptions cache_layout_options(const ModelArgs& model_args,
                                        const KVCacheEstimateOptions& options) {
  if (options.enable_shared_kv_cache) {
    CHECK_EQ(options.layerwise_split_size, 1);
    CHECK(!model_args.enable_mla() && model_args.index_n_heads() == 0);
    CHECK_EQ(options.kv_cache_dtype, "auto")
        << "Shared static storage requires model-dtype Full KV rows.";
    CHECK_EQ(options.max_linear_state_cache_slots, 0)
        << "Shared static storage derives linear capacity from its arena.";
  }
  CacheLayoutOptions layout{options};
  if (options.shared_kpool_tail_len > 0 && model_args.index_kpool_compress()) {
    // A co-located draft uses the target's request slots, even when the
    // standalone draft model would select packed history.
    layout.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;
    layout.kpool_tail_len = options.shared_kpool_tail_len;
  }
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

int64_t calculate_linear_state_blocks(std::string_view model_type,
                                      int64_t state_slot_bytes,
                                      int64_t full_cache_block_size_in_bytes,
                                      const KVCacheEstimateOptions& options) {
  CHECK_GE(options.max_linear_state_cache_slots, 0)
      << "max_linear_state_cache_slots must be greater than or equal to 0.";
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }
  int64_t max_blocks = std::max<int64_t>(
      kPaddingLinearStateBlocks,
      (options.cache_size_in_bytes +
       kPaddingLinearStateBlocks * full_cache_block_size_in_bytes) /
          (state_slot_bytes + full_cache_block_size_in_bytes));
  if (Platform::is_npu() && (is_qwen3_5_target_model_type(model_type) ||
                             is_qwen3_5_mtp_model_type(model_type))) {
    max_blocks = std::min<int64_t>(max_blocks, 1024);
  }
  if (options.max_linear_state_cache_slots > 0) {
    CHECK_LE(options.max_linear_state_cache_slots,
             max_blocks - kPaddingLinearStateBlocks)
        << "Linear-state capacity is limited to " << max_blocks
        << " physical slots including padding.";
    return options.max_linear_state_cache_slots + kPaddingLinearStateBlocks;
  }

  if (!options.enable_prefix_cache) {
    int64_t running_seqs_upper_bound = max_blocks - kPaddingLinearStateBlocks;
    for (int64_t count :
         {options.max_seqs_per_batch, options.max_concurrent_requests}) {
      if (count > 0) {
        running_seqs_upper_bound = std::min(running_seqs_upper_bound, count);
      }
    }
    return running_seqs_upper_bound + kPaddingLinearStateBlocks;
  }

  // Auto-size: allocate ~47% of cache bytes to linear-state slots (ratio 0.9
  // means linear fraction = 0.9 / 1.9).
  constexpr double kLinearStateFullKvMemoryRatio = 0.9;
  const double linear_memory_fraction =
      kLinearStateFullKvMemoryRatio / (1.0 + kLinearStateFullKvMemoryRatio);
  const double linear_memory_bytes =
      static_cast<double>(options.cache_size_in_bytes) * linear_memory_fraction;
  const int64_t auto_blocks = std::max<int64_t>(
      static_cast<int64_t>(linear_memory_bytes / state_slot_bytes),
      kPaddingLinearStateBlocks);
  return std::min<int64_t>(auto_blocks, max_blocks);
}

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

void update_grouped_capacity(KVCacheCapacity& capacity,
                             const ModelCacheLayout* peer = nullptr) {
  const ModelCacheLayout* models[] = {capacity.model_layout().get(), peer};
  const std::span layouts(models, peer ? 2 : 1);
  int64_t available = capacity.cache_size_in_bytes();
  int32_t blocks = 2;
  for (const auto* layout : layouts) {
    available -= capacity.swa_count() * layout->bytes_per_unit(BlockType::SWA);
    const auto history = layout->cache_tables().history();
    if (!history.empty()) {
      blocks = std::max(blocks, history.back().compression_ratio);
    }
  }
  int64_t unit_bytes = 0;
  for (const auto* layout : layouts) {
    for (const auto& slot : layout->cache_tables().history()) {
      unit_bytes +=
          blocks / slot.compression_ratio * layout->bytes_per_unit(slot.pool);
    }
  }
  CHECK_GE(available, unit_bytes)
      << "minimum DSV4 SWA cache leaves insufficient memory for one compressed "
         "cache unit, required="
      << readable_size(unit_bytes) << ", remaining=" << available;
  capacity.update_history_block_counts(
      unit_bytes ? available / unit_bytes * blocks : 1);
}

void update_shared_capacity(KVCacheCapacity& capacity) {
  const auto& layout = *capacity.model_layout();
  StaticKVLayoutSpec spec;
  spec.dtype = layout.dtype();
  spec.ssm_dtype = layout.ssm_dtype();
  spec.full_row_bytes = static_cast<size_t>(
      layout.find_standard_row(KVCacheTensorRole::KEY)->row_stride_bytes());
  spec.conv_row_bytes = static_cast<size_t>(layout.conv_row_bytes());
  spec.ssm_row_bytes = static_cast<size_t>(layout.ssm_row_bytes());
  spec.checkpoint_stride =
      static_cast<size_t>(layout.linear_ssm_checkpoint_stride());
  spec.full_layer_ids.assign(layout.full_layers().begin(),
                             layout.full_layers().end());
  spec.linear_layer_ids.assign(layout.linear_layers().begin(),
                               layout.linear_layers().end());
  spec.draft_layer_count = capacity.shared_draft_layers();
  const StaticKVLayout arena(std::move(spec));
  CHECK(std::in_range<int64_t>(arena.slab_bytes()));
  const int64_t slab_bytes = static_cast<int64_t>(arena.slab_bytes());
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  const int64_t slabs = std::min<int64_t>(
      {capacity.cache_size_in_bytes() / slab_bytes,
       static_cast<int64_t>(arena.max_slab_count()),
       max_index / capacity.block_size() /
           static_cast<int64_t>(arena.full_pages_per_slab())});
  const int64_t data_slabs =
      slabs - static_cast<int64_t>(arena.num_reserved_slabs());
  CHECK_GE(data_slabs,
           static_cast<int64_t>(arena.num_required_data_slabs(1, 1)))
      << "Static shared KV budget cannot fit padding and one hybrid sequence.";
  const int64_t full_block_bytes =
      arena.bank_count() * arena.full_bundle_bytes();
  const int64_t state_bytes =
      arena.linear_layer_count() * arena.linear_page_payload_bytes();
  const int64_t slots = std::min(
      1 + data_slabs * slab_bytes / std::min(full_block_bytes, state_bytes),
      max_index);
  capacity.n_blocks(slots)
      .num_linear_state_blocks(slots)
      .shared_slot_bytes(slab_bytes)
      .cache_size_in_bytes(slabs * slab_bytes);
}

int64_t kv_block_bytes(const ModelCacheLayout& layout) {
  if (layout.layerwise_split_size() <= 1) {
    return layout.full_layers().empty()
               ? layout.block_size() *
                     (layout.slot_size() + layout.scale_slot_size())
               : layout.bytes_per_unit(BlockType::KV);
  }
  std::vector<int64_t> owned_bytes_by_rank(layout.layerwise_split_size(), 0);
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
  const int64_t max_owned_bytes = std::ranges::max(owned_bytes_by_rank);
  CHECK_GT(max_owned_bytes, 0) << "No layerwise split rank owns a model layer.";
  return max_owned_bytes + scratch_bytes_per_block;
}

}  // namespace

void KVCacheCapacity::update_history_block_counts(int64_t blocks) {
  n_blocks(blocks);
  const auto history = model_layout()->cache_tables().history();
  constexpr auto ratio = &CacheTableSlot::compression_ratio;
  c1_count(std::ranges::count(history, 1, ratio) ? blocks : 0);
  c2_count(std::ranges::count(history, 2, ratio) ? blocks / 2 : 0);
  c4_count(std::ranges::count(history, 4, ratio) ? blocks / 4 : 0);
  c128_count(std::ranges::count(history, 128, ratio) ? blocks / 128 : 0);
}

int64_t KVCacheEstimator::estimate_memory_budget(
    const runtime::Options& options,
    const KVCacheEstimateContext& context) const {
  const auto& config = KVCacheConfig::get_instance();
  const bool vmm = config.enable_vmm_kvcache();
  const bool packed_mla =
      vmm && model_args_.enable_mla() &&
      util::enable_mla_packed_c8(options.kv_cache_dtype() == "int8",
                                 model_args_.model_type());
  if (packed_mla) {
    CHECK(has_dsa_indexer(model_args_) && model_args_.kv_lora_rank() > 0 &&
          model_args_.qk_rope_head_dim() > 0)
        << "Virtual packed MLA requires a sparse indexer, latent KV and RoPE";
  }
  if (context.virtual_memory_cache_size.has_value()) {
    LOG(INFO) << "VirtualMemory mode: available memory from PhysicalPagePool: "
              << readable_size(*context.virtual_memory_cache_size);
    return *context.virtual_memory_cache_size;
  }

  CHECK(!context.worker_memory.empty())
      << "KV cache estimation requires worker memory snapshots";
  const bool elastic = vmm && config.vmm_elastic();
  const bool partitioned =
      elastic &&
      (packed_mla || is_deepseek_v4_family(model_args_.model_type()) ||
       has_linear_attention_layers(model_args_));
  const auto utilization =
      vmm ? config.max_memory_utilization() : options.max_memory_utilization();
  const auto max_size =
      vmm ? config.max_cache_size() : options.max_cache_size();
  const int64_t encoder_cache_reserved_bytes =
      options.encoder_cache_size_bytes(model_args_);
  int64_t cache_size_in_bytes = std::numeric_limits<int64_t>::max();
  for (size_t i = 0; i < context.worker_memory.size(); ++i) {
    const KVCacheMemorySnapshot& memory = context.worker_memory[i];
    const int64_t available_memory =
        memory.available_memory - context.reserved_memory_bytes;
    const int64_t total_memory = memory.total_memory;
    LOG(INFO) << "worker #" << i
              << ": available memory: " << readable_size(available_memory)
              << ", total memory: " << readable_size(total_memory)
              << ". Using max_memory_utilization: " << utilization
              << ", max_cache_size: " << readable_size(max_size)
              << ", encoder_cache_reserved: "
              << readable_size(encoder_cache_reserved_bytes);
    GAUGE_SET(weight_size_in_kilobytes,
              (total_memory - available_memory) / 1024);
    GAUGE_SET(total_memory_size_in_kilobytes, total_memory / 1024);
    const auto arena =
        calculate_vmm_arena_capacity(available_memory,
                                     total_memory,
                                     utilization,
                                     elastic,
                                     max_size,
                                     encoder_cache_reserved_bytes);
    cache_size_in_bytes =
        std::min(cache_size_in_bytes,
                 partitioned ? arena.maximum_bytes : arena.initial_bytes);
  }
  return cache_size_in_bytes;
}

KVCacheCapacity KVCacheEstimator::estimate(
    const runtime::Options& options,
    const KVCacheEstimateContext& context) const {
  KVCacheEstimateOptions estimate_options;
  estimate_options.dtype = context.dtype;
  estimate_options.shared_kpool_tail_len = context.shared_kpool_tail_len;
  const CacheNamespace cache_namespace = options.cache_namespace();
  estimate_options.enable_shared_kv_cache =
      KVCacheConfig::get_instance().enable_shared_kv_cache() &&
      cache_namespace == CacheNamespace::MAIN;
  estimate_options.kv_cache_dtype = options.kv_cache_dtype();
  estimate_options.indexer_cache_dtype = options.indexer_cache_dtype();
  estimate_options.cache_size_in_bytes =
      estimate_memory_budget(options, context);
  estimate_options.block_size = options.block_size();
  const bool single_rank = options.uses_single_rank_draft();
  const int32_t cp_size = single_rank ? 1 : options.cp_size();
  estimate_options.kv_split_size =
      options.kv_split_size() > 0 ? options.kv_split_size() : cp_size;
  if (cp_size > 1 && estimate_options.kv_split_size > 1 && Platform::is_npu() &&
      !model_args_.enable_mla() &&
      ModelConfig::is_python_model_impl(options.model_impl())) {
    // Dense CP decode holds one layer of gathered KV plus its local input.
    int64_t layers = 0;
    for (int64_t i = 0; i < model_args_.n_layers(); ++i) {
      layers += is_full_attention_layer(model_args_, i);
    }
    if (layers > 0) {
      estimate_options.cache_size_in_bytes =
          estimate_options.cache_size_in_bytes / (layers + cp_size + 1) *
          layers;
    }
  }
  estimate_options.world_size = single_rank ? 1 : context.world_size;
  estimate_options.max_seqs_per_batch = options.max_seqs_per_batch();
  estimate_options.max_concurrent_requests = options.max_concurrent_requests();
  estimate_options.max_tokens_per_batch = options.max_tokens_per_batch();
  estimate_options.max_tokens_per_chunk_for_prefill =
      options.max_tokens_per_chunk_for_prefill();
  estimate_options.max_linear_state_cache_slots =
      options.max_linear_state_cache_slots();
  estimate_options.enable_chunked_prefill = options.enable_chunked_prefill();
  estimate_options.enable_prefix_cache = options.enable_prefix_cache();
  estimate_options.use_npu_nz_layout = use_npu_nz_kv_cache_layout(
      model_args_.model_type(), options.enable_prefix_cache());
  estimate_options.instance_role = options.instance_role();
  estimate_options.num_speculative_tokens = options.num_speculative_tokens();
  estimate_options.dp_size = options.dp_size();
  estimate_options.enable_dp_fair_token_budget =
      options.enable_dp_fair_token_budget();
  estimate_options.cache_namespace = cache_namespace;
  estimate_options.layerwise_split_size = options.layerwise_split_size();
  return estimate_kv_cache_capacity(model_args_, estimate_options);
}

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options) {
  CHECK_GT(options.cache_size_in_bytes, 0)
      << "Available kv cache size must be greater than 0";
  KVCacheCapacity kv_cache_cap;
  kv_cache_cap.model_layout(std::make_shared<ModelCacheLayout>(
      model_args, cache_layout_options(model_args, options)));
  const auto& layout = *kv_cache_cap.model_layout();
  kv_cache_cap.cache_size_in_bytes(options.cache_size_in_bytes)
      .kpool_layout(layout.kpool_layout())
      .enable_indexer_cache_quant(layout.enable_indexer_cache_quant())
      .linear_conv_state_len(layout.linear_conv_state_len())
      .linear_ssm_checkpoint_stride(layout.linear_ssm_checkpoint_stride())
      .kpool_tail_len(layout.kpool_tail_len())
      .block_size(layout.block_size())
      .kv_split_size(layout.kv_split_size());
  if (layout.kpool_tail_slot_size() > 0) {
    CHECK_EQ(layout.layerwise_split_size(), 1)
        << "Compressed KPool requires owned layer caches.";
  }

  if (layout.is_grouped()) {
    kv_cache_cap.swa_count(dsv4_swa_block_count(layout, options));
    update_grouped_capacity(kv_cache_cap);
  } else if (options.enable_shared_kv_cache) {
    CHECK(!layout.full_layers().empty());
    CHECK_EQ(layout.linear_key_head_dim(), layout.linear_value_head_dim());
    update_shared_capacity(kv_cache_cap);
  } else {
    const int64_t block_bytes = kv_block_bytes(layout);
    CHECK_GT(block_bytes, 0) << "logical block bytes must be positive";
    const int64_t state_bytes = layout.bytes_per_unit(BlockType::LINEAR);
    const int64_t slots = calculate_linear_state_blocks(
        model_args.model_type(), state_bytes, block_bytes, options);
    const int64_t linear_bytes = slots * state_bytes;
    kv_cache_cap.num_linear_state_blocks(slots)
        .linear_cache_size_in_bytes(linear_bytes)
        .n_blocks((options.cache_size_in_bytes - linear_bytes) / block_bytes);
    CHECK_GT(kv_cache_cap.n_blocks(), 0) << "no n_blocks for kv cache";
  }
  return kv_cache_cap;
}

KVCacheCapacity estimate_speculative_kv_cache_capacity(
    KVCacheCapacity target_cap,
    const KVCacheCapacity& draft_cap) {
  const auto& target_layout = *target_cap.model_layout();
  const auto& draft_layout = *draft_cap.model_layout();
  CHECK_EQ(target_layout.block_size(), draft_layout.block_size());
  CHECK_EQ(target_layout.is_grouped(), draft_layout.is_grouped());
  const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                  draft_cap.cache_size_in_bytes());
  target_cap.cache_size_in_bytes(budget);
  if (target_layout.is_grouped()) {
    target_cap.swa_count(
        std::max(target_cap.swa_count(), draft_cap.swa_count()));
    update_grouped_capacity(target_cap, &draft_layout);
    return target_cap;
  }
  if (target_cap.shared_slot_bytes() > 0) {
    CHECK_EQ(draft_layout.full_layers().size(), draft_layout.num_layers());
    CHECK(!draft_layout.enable_indexer_cache());
    CHECK_EQ(draft_layout.scale_slot_size(), 0);
    CHECK_EQ(target_layout.slot_size(), draft_layout.slot_size())
        << "Shared draft requires the target Full row geometry";
    target_cap.shared_draft_layers(draft_layout.num_layers());
    update_shared_capacity(target_cap);
    return target_cap;
  }

  int64_t draft_state_bytes = draft_cap.linear_cache_size_in_bytes();
  if (target_layout.kpool_tail_slot_size() > 0 &&
      draft_layout.kpool_tail_slot_size() > 0) {
    CHECK(draft_layout.linear_layers().empty());
    draft_state_bytes = target_cap.num_linear_state_blocks() *
                        draft_layout.bytes_per_unit(BlockType::LINEAR);
  }
  const int64_t available =
      budget - target_cap.linear_cache_size_in_bytes() - draft_state_bytes;
  target_cap.n_blocks(available / (kv_block_bytes(target_layout) +
                                   kv_block_bytes(draft_layout)));
  CHECK_GT(target_cap.n_blocks(), 0) << "no memory for kv cache";
  return target_cap;
}

}  // namespace xllm
