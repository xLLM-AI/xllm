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

#include "layers/common/kv_shard_batch_metadata.h"

#include <glog/logging.h>

#include "core/layers/common/attention_metadata.h"

namespace xllm::layer {

torch::Tensor localize_kv_shard_slots(const torch::Tensor& logical_slots,
                                      const KVShardLayout& layout) {
  if (!logical_slots.defined() || logical_slots.numel() == 0) {
    return logical_slots;
  }
  CHECK(logical_slots.scalar_type() == torch::kInt32 ||
        logical_slots.scalar_type() == torch::kInt64)
      << "cache-shard slot mapping must use int32 or int64";
  torch::Tensor valid_slots = logical_slots >= 0;
  torch::Tensor safe_slots = torch::clamp_min(logical_slots, 0);
  torch::Tensor logical_offsets =
      torch::remainder(safe_slots, layout.logical_block_size());
  torch::Tensor owner_ranks =
      torch::floor_divide(logical_offsets, layout.physical_block_size());
  torch::Tensor owned_slots =
      torch::logical_and(valid_slots, owner_ranks == layout.dcp_rank());
  torch::Tensor logical_block_ids =
      torch::floor_divide(safe_slots, layout.logical_block_size());
  torch::Tensor local_offsets =
      torch::remainder(logical_offsets, layout.physical_block_size());
  torch::Tensor local_slots =
      logical_block_ids * layout.physical_block_size() + local_offsets;
  return torch::where(
      owned_slots,
      local_slots,
      torch::full_like(local_slots, KVShardLayout::kInvalidSlot));
}

torch::Tensor localize_kv_shard_context_lens(
    const torch::Tensor& global_context_lens,
    const KVShardLayout& layout) {
  CHECK(global_context_lens.scalar_type() == torch::kInt32 ||
        global_context_lens.scalar_type() == torch::kInt64)
      << "cache-shard context lengths must use int32 or int64";
  torch::Tensor nonnegative_lens = torch::clamp_min(global_context_lens, 0);
  const int64_t logical_block_size = layout.logical_block_size();
  const int64_t physical_block_size = layout.physical_block_size();
  const int64_t rank_start = layout.first_token_index();
  torch::Tensor full_logical_blocks =
      torch::floor_divide(nonnegative_lens, logical_block_size);
  torch::Tensor logical_block_remainder =
      torch::remainder(nonnegative_lens, logical_block_size);
  torch::Tensor owned_remainder =
      torch::clamp(logical_block_remainder - rank_start,
                   /*min=*/0,
                   /*max=*/physical_block_size);
  return full_logical_blocks * physical_block_size + owned_remainder;
}

KVShardCausalSelectorMetadata build_kv_shard_causal_selector_metadata(
    const AttentionMetadata& attention_metadata,
    const KVShardLayout& layout) {
  const auto& query_offsets = attention_metadata.q_cu_seq_lens;
  const auto& kv_offsets = attention_metadata.kv_cu_seq_lens;
  CHECK(query_offsets.defined())
      << "cache-shard causal selector requires query cumulative lengths";
  CHECK(kv_offsets.defined())
      << "cache-shard causal selector requires KV cumulative lengths";
  CHECK(attention_metadata.block_table.defined())
      << "cache-shard causal selector requires a block table";
  CHECK(attention_metadata.slot_mapping.defined())
      << "cache-shard causal selector requires slot mapping";
  CHECK_EQ(query_offsets.dim(), 1)
      << "cache-shard causal selector query lengths must be one-dimensional";
  CHECK_EQ(kv_offsets.dim(), 1)
      << "cache-shard causal selector KV lengths must be one-dimensional";
  CHECK_EQ(query_offsets.numel(), kv_offsets.numel())
      << "cache-shard causal selector query and KV batches must match";
  CHECK_EQ(attention_metadata.block_table.size(/*dim=*/0),
           query_offsets.numel() - 1)
      << "cache-shard causal selector block-table batch must match lengths";
  CHECK_EQ(query_offsets.scalar_type(), torch::kInt32)
      << "cache-shard causal selector query lengths must be int32";
  CHECK_EQ(kv_offsets.scalar_type(), torch::kInt32)
      << "cache-shard causal selector KV lengths must be int32";

  const int64_t token_count = attention_metadata.slot_mapping.numel();
  const auto token_to_request = torch::repeat_interleave(
      torch::diff(query_offsets), std::make_optional(token_count));
  auto selector_q_cu_seq_lens =
      torch::arange(token_count + 1, query_offsets.options());
  const auto query_ends = query_offsets.slice(/*dim=*/0, /*start=*/1);
  const auto global_context_lens =
      (torch::diff(kv_offsets) - query_ends)
          .index_select(/*dim=*/0, token_to_request) +
      selector_q_cu_seq_lens.slice(/*dim=*/0, /*start=*/1);
  return KVShardCausalSelectorMetadata{
      attention_metadata.block_table.index_select(/*dim=*/0, token_to_request),
      localize_kv_shard_context_lens(global_context_lens, layout),
      std::move(selector_q_cu_seq_lens)};
}

std::shared_ptr<KVShardBatchMetadata> build_kv_shard_batch_metadata(
    const AttentionMetadata& attention_metadata,
    const KVShardLayout& layout,
    bool materialize_attention_lengths) {
  CHECK(attention_metadata.slot_mapping.defined())
      << "cache-shard batch metadata requires slot mapping";
  auto metadata = std::make_shared<KVShardBatchMetadata>();
  metadata->kv_split_size = layout.dcp_size();
  metadata->kv_split_rank = layout.dcp_rank();
  if (materialize_attention_lengths) {
    const auto& global_lengths = attention_metadata.kv_seq_lens_vec();
    const auto& query_offsets = attention_metadata.query_start_loc_host();
    CHECK_EQ(query_offsets.size(), global_lengths.size() + 1)
        << "cache-shard query and KV lengths must describe the same batch";
    const bool needs_prefix_lengths = attention_metadata.queries_are_ragged();
    metadata->local_kv_lengths.reserve(global_lengths.size());
    if (needs_prefix_lengths) {
      metadata->local_context_lengths.reserve(global_lengths.size());
    }
    for (size_t index = 0; index < global_lengths.size(); ++index) {
      const int64_t query_length =
          query_offsets[index + 1] - query_offsets[index];
      CHECK_GE(query_length, 0);
      CHECK_GE(global_lengths[index], query_length);
      metadata->local_kv_lengths.emplace_back(
          layout.local_token_count(global_lengths[index]));
      if (needs_prefix_lengths) {
        const int64_t context_length = global_lengths[index] - query_length;
        metadata->has_context |= context_length > 0;
        metadata->local_context_lengths.emplace_back(
            layout.local_token_count(context_length));
      }
    }
#if defined(USE_NPU)
    if (attention_metadata.has_paged_decode_plan()) {
      metadata->empty_shard_mask =
          (attention_metadata.kv_seq_lens <= layout.first_token_index())
              .view({-1, 1, 1});
    }
#endif
  }
  metadata->local_slot_mapping =
      localize_kv_shard_slots(attention_metadata.slot_mapping, layout);
  return metadata;
}

}  // namespace xllm::layer
