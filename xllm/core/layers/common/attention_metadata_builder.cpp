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

#include "layers/common/attention_metadata_builder.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/global_flags.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/model/seq_lens.h"
#include "framework/model/model_args.h"
#include "framework/model/model_params.h"
#include "layers/common/attention_metadata.h"

namespace xllm::layer {

namespace {

torch::TensorOptions int32_options_like(const torch::Tensor& preferred,
                                        const torch::Tensor& fallback) {
  if (preferred.defined()) {
    return preferred.options().dtype(torch::kInt32);
  }
  if (fallback.defined()) {
    return fallback.options().dtype(torch::kInt32);
  }
  return torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
}

#if defined(USE_MUSA)
torch::Tensor to_host_int32_contiguous(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return {};
  }
  torch::Tensor result =
      tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
  if (result.scalar_type() != torch::kInt32) {
    result = result.to(torch::kInt32);
  }
  return result.contiguous();
}

torch::Tensor to_int32_contiguous(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return {};
  }
  torch::Tensor result = tensor;
  if (result.scalar_type() != torch::kInt32) {
    result = result.to(torch::kInt32);
  }
  return result.contiguous();
}

void populate_fa3_attention_metadata(
    AttentionMetadata& attn_metadata,
    const ModelParams& params,
    const std::optional<torch::Tensor>& attn_mask,
    bool skip_cu_seq_lens) {
  if (!skip_cu_seq_lens) {
    attn_metadata.q_cu_seq_lens =
        to_int32_contiguous(attn_metadata.q_cu_seq_lens);
    attn_metadata.kv_cu_seq_lens =
        to_int32_contiguous(attn_metadata.kv_cu_seq_lens);
  }

  if (!attn_metadata.fa3_metadata.paged_kv_indptr_host.defined()) {
    attn_metadata.fa3_metadata.paged_kv_indptr_host =
        to_host_int32_contiguous(params.attention.device.paged_kv_indptr);
  }
  if (!attn_metadata.fa3_metadata.paged_kv_indices_host.defined()) {
    attn_metadata.fa3_metadata.paged_kv_indices_host =
        to_host_int32_contiguous(params.attention.device.paged_kv_indices);
  }
  if (!attn_metadata.fa3_metadata.paged_kv_last_page_len_host.defined()) {
    attn_metadata.fa3_metadata.paged_kv_last_page_len_host =
        to_host_int32_contiguous(
            params.attention.device.paged_kv_last_page_len);
  }

  if (attn_mask.has_value() && attn_mask->dim() == 1) {
    attn_metadata.attn_mask = attn_mask.value();
  }

  if (params.attention.device.block_tables.defined()) {
    attn_metadata.block_table =
        to_int32_contiguous(params.attention.device.block_tables);
  }
  if (params.attention.device.kv_seq_lens.defined()) {
    attn_metadata.kv_seq_lens =
        to_int32_contiguous(params.attention.device.kv_seq_lens);
  }
}
#endif

void materialize_linear_state_validity(
    const ModelParams& params,
    const AttentionMetadataBuildOptions& build_options,
    AttentionMetadata& attn_metadata) {
  const auto forward_type = params.meta.batch_forward_type;
  if (forward_type.is_decode() || forward_type.is_empty()) {
    return;
  }

  const int64_t mask_rows =
      static_cast<int64_t>(params.linear_state_validity_mask.size());
  if (mask_rows == 0 && attn_metadata.q_cu_seq_lens_host_.size() > 1) {
    // Dense batches use -1 for rows without linear state.
    CHECK(std::none_of(
        params.embedding.linear_state_ids.begin(),
        params.embedding.linear_state_ids.end(),
        [](int32_t linear_state_id) { return linear_state_id >= 0; }))
        << "linear-state metadata requires a canonical validity mask";
    return;
  }

  if (mask_rows != 0) {
    int64_t metadata_rows = mask_rows;
    if (!params.embedding.linear_state_ids.empty()) {
      metadata_rows =
          static_cast<int64_t>(params.embedding.linear_state_ids.size());
    } else if (params.embedding.linear_state_indices.defined()) {
      metadata_rows = params.embedding.linear_state_indices.numel();
    }
    CHECK_EQ(mask_rows, metadata_rows)
        << "linear state mask row count mismatch: mask_rows=" << mask_rows
        << ", metadata_rows=" << metadata_rows;
  }

  if (!build_options.materialize_linear_state_validity) {
    return;
  }

  const auto& indices = params.embedding.linear_state_indices;
  const auto options =
      (indices.defined() ? indices : attn_metadata.q_cu_seq_lens)
          .options()
          .dtype(/*dtype=*/torch::kBool);
  attn_metadata.has_initial_states =
      mask_rows == 0
          ? torch::zeros({1}, options)
          : torch::tensor(params.linear_state_validity_mask, options);
}

AttentionMetadata build_common_attention_metadata(
    const ModelParams& params,
    bool enable_mla,
    const std::string& compute_dtype,
    const std::optional<torch::Device>& device,
    const std::optional<torch::Tensor>& attn_mask,
    const AttentionMetadataBuildOptions& build_options) {
  const auto& q_cu_seq_lens_host = params.attention.host.q_cu_seq_lens;
  bool is_dummy = q_cu_seq_lens_host.back() == 0;
#if defined(USE_NPU)
  if (params.enable_graph) {
    is_dummy = params.multi_block_tables.empty() &&
               (is_dummy || params.meta.actual_num_sequences == 0);
  }
#endif
  AttentionMetadata attn_metadata(
      is_dummy ? std::vector<int64_t>{0}
               : std::vector<int64_t>(q_cu_seq_lens_host.begin(),
                                      q_cu_seq_lens_host.end()));
  const auto forward_type = params.meta.batch_forward_type;
  attn_metadata.use_ragged_kv_ = forward_type.is_prefill();
  attn_metadata.is_causal = params.attention.host.is_causal;
#if defined(USE_MUSA)
  if (params.attn_metadata != nullptr) {
    attn_metadata.fa3_metadata = params.attn_metadata->fa3_metadata;
  }
#endif
  attn_metadata.q_cu_seq_lens = params.attention.device.q_cu_seq_lens;
#if defined(USE_NPU)
  if (!is_dummy) {
    attn_metadata.q_cu_seq_lens =
        attn_metadata.q_cu_seq_lens.to(/*dtype=*/torch::kInt32);
  }
#endif
  if (!build_options.skip_cu_seq_lens) {
    attn_metadata.kv_cu_seq_lens =
        util::make_query_start_loc(params.attention.device.kv_seq_lens);
  }
  attn_metadata.max_seq_len = params.meta.kv_max_seq_len;
  attn_metadata.total_kv_len =
      std::accumulate(params.attention.host.kv_seq_lens.begin(),
                      params.attention.host.kv_seq_lens.end(),
                      int64_t{0});
  attn_metadata.kv_seq_lens_vec = params.attention.host.kv_seq_lens;
  attn_metadata.use_paged_prefill_ =
      forward_type.is_chunked_prefill() || forward_type.is_mixed();
  attn_metadata.slot_mapping = params.attention.device.new_cache_slots;
  attn_metadata.shared_full_block_table =
      params.attention.device.shared_full_block_table;
  attn_metadata.shared_full_slot_mapping =
      params.attention.device.shared_full_slot_mapping;
  attn_metadata.linear_state_indices = params.embedding.linear_state_indices;
  attn_metadata.compute_dtype = compute_dtype;
#if defined(USE_DCU)
  attn_metadata.use_dense_flash_attention =
      params.graph.use_dense_flash_attention;
#endif

  // for flashinfer
  attn_metadata.paged_kv_indptr = params.attention.device.paged_kv_indptr;
  attn_metadata.paged_kv_indices = params.attention.device.paged_kv_indices;
  attn_metadata.paged_kv_last_page_len =
      params.attention.device.paged_kv_last_page_len;
#if defined(USE_CUDA) || defined(USE_MUSA)
  attn_metadata.plan_info = std::make_shared<PlanInfo>();
#endif

#if defined(USE_CUDA) || defined(USE_DCU) || defined(USE_NPU) || \
    defined(USE_MLU)
  // Use explicit attn_mask if provided; otherwise fall back to
  // graph_buffer.attn_mask (e.g. Qwen2_5_VL sets graph_buffer.attn_mask for
  // LongCat text encoding)
  std::optional<torch::Tensor> mask_to_use = attn_mask;
  if (!mask_to_use.has_value() && params.graph.attn_mask.defined()) {
    mask_to_use = params.graph.attn_mask;
  }
  if (mask_to_use.has_value()) {
    attn_metadata.attn_mask = mask_to_use.value();
  }
#endif

#if defined(USE_NPU)
  attn_metadata.acl_graph_task_update_context =
      params.graph.acl_graph_task_update_context;
  bool use_acl_graph = ::xllm::ExecutionConfig::get_instance().enable_graph() &&
                       params.enable_graph && forward_type.is_decode() &&
                       params.graph.tiling_data.defined();
  if (use_acl_graph) {
    // ACL graph mode: use CustomPagedAttention with tiling_data on device
    attn_metadata.paged_attention_tiling_data = params.graph.tiling_data;
    attn_metadata.paged_attention_mask = params.graph.paged_attention_mask;
  }
  const auto& kv_seq_lens_host = params.attention.host.kv_seq_lens;
  if (!kv_seq_lens_host.empty()) {
    attn_metadata.kv_seq_lens_host =
        torch::tensor(kv_seq_lens_host, /*options=*/torch::kInt);
    auto& lengths = attn_metadata.kv_seq_lens_host_vec;
    lengths.assign(kv_seq_lens_host.begin(), kv_seq_lens_host.end());
    attn_metadata.kv_cu_seq_lens_host_vec.resize(lengths.size());
    std::partial_sum(lengths.begin(),
                     lengths.end(),
                     attn_metadata.kv_cu_seq_lens_host_vec.begin());
  }
  if (build_options.materialize_fia_attn_mask_ &&
      (attn_metadata.is_prefill() || attn_metadata.is_chunked_prefill() ||
       (util::max_query_len(attn_metadata.q_cu_seq_lens_host_) > 1 &&
        !attn_metadata.paged_attention_mask.defined()))) {
    constexpr int64_t kFiaSplitFuseMaskSize = 2048;
    torch::Device mask_device = torch::kCPU;
    if (params.attention.device.q_cu_seq_lens.defined()) {
      mask_device = params.attention.device.q_cu_seq_lens.device();
    } else if (params.embedding.input_embedding.defined()) {
      mask_device = params.embedding.input_embedding.device();
    }
    torch::TensorOptions mask_options =
        torch::TensorOptions().dtype(torch::kFloat32).device(mask_device);
    attn_metadata.fia_attn_mask =
        torch::triu(torch::ones({kFiaSplitFuseMaskSize, kFiaSplitFuseMaskSize},
                                mask_options),
                    1)
            .to(torch::kInt8)
            .contiguous();
  }
#endif
  attn_metadata.prefill_without_cache = params.prefill_without_cache;

  // MLA-family MLU paths require per-sequence q/kv lengths during prefill.
  if (!attn_metadata.is_prefill() || enable_mla) {
    attn_metadata.block_table = params.attention.device.block_tables;
#if !defined(USE_NPU) && !defined(USE_CUDA) && !defined(USE_MUSA)
    attn_metadata.kv_seq_lens = params.attention.device.kv_seq_lens;
#endif
  }
#if defined(USE_NPU)
  attn_metadata.kv_seq_lens = params.attention.device.kv_seq_lens;
#endif

  if (is_dummy) {
    torch::TensorOptions options =
        int32_options_like(params.attention.device.new_cache_slots,
                           params.attention.device.q_cu_seq_lens);
    if (!params.attention.device.new_cache_slots.defined() &&
        !params.attention.device.q_cu_seq_lens.defined()) {
      CHECK(device.has_value())
          << "dummy attention requires device when new_cache_slots is "
             "undefined";
      options = options.device(device.value());
    }
    attn_metadata.q_cu_seq_lens = torch::arange(2, options);
    attn_metadata.kv_cu_seq_lens = torch::arange(2, options);
    attn_metadata.slot_mapping = torch::full(/*size=*/{1}, kPadSlotId, options);
    attn_metadata.kv_seq_lens = torch::ones({1}, options);
    attn_metadata.kv_seq_lens_vec = {1};
    attn_metadata.paged_kv_indptr = torch::arange(2, options);
    attn_metadata.paged_kv_indices = torch::zeros({1}, options);
    attn_metadata.paged_kv_last_page_len = torch::ones({1}, options);
    attn_metadata.block_table = torch::zeros({1, 1}, options);
    attn_metadata.max_seq_len = std::max<int64_t>(attn_metadata.max_seq_len, 1);
    attn_metadata.total_kv_len = 1;
  }
  materialize_linear_state_validity(params, build_options, attn_metadata);

  // Copy graph mode flag from params. AttentionMetadata keeps the historical
  // CUDA-oriented name for CUDA/MUSA attention plan handling.
  attn_metadata.enable_cuda_graph = params.enable_graph;

#if defined(USE_MUSA)
  populate_fa3_attention_metadata(
      attn_metadata, params, attn_mask, build_options.skip_cu_seq_lens);
#endif

#if defined(USE_ILU)
  attn_metadata.block_table = params.attention.device.block_tables;
#endif

  if (build_options.kv_shard_layout.has_value()) {
    attn_metadata.kv_shard_batch_metadata =
        build_kv_shard_batch_metadata(attn_metadata,
                                      build_options.kv_shard_layout.value(),
                                      /*materialize_attention_lengths=*/true);
  }
  return attn_metadata;
}

}  // namespace

AttentionMetadata AttentionMetadataBuilder::build(
    const ModelParams& params,
    bool enable_mla,
    const std::optional<torch::Tensor>& attn_mask,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options) {
  return AttentionMetadataBuilder::build(
      params, enable_mla, "float", attn_mask, device, build_options);
}

AttentionMetadata AttentionMetadataBuilder::build(
    const ModelParams& params,
    bool enable_mla,
    const std::string& compute_dtype,
    const std::optional<torch::Tensor>& attn_mask,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options) {
  return build_common_attention_metadata(
      params, enable_mla, compute_dtype, device, attn_mask, build_options);
}

torch::Tensor AttentionMetadataBuilder::build_chunk_indices(
    const torch::Tensor& cu_seqlens,
    int64_t chunk_size) {
  CHECK_GT(chunk_size, 0);
  torch::Tensor sequence_lengths = cu_seqlens.diff();
  torch::Tensor num_chunks =
      ((sequence_lengths + chunk_size - 1) / chunk_size).to(torch::kInt64);
  torch::Tensor sequence_ids =
      torch::arange(num_chunks.size(0), num_chunks.options());
  torch::Tensor batch = torch::repeat_interleave(sequence_ids, num_chunks);
  torch::Tensor local_chunks =
      torch::arange(batch.size(0), num_chunks.options());
  if (num_chunks.numel() > 1) {
    torch::Tensor chunk_starts = num_chunks.cumsum(0) - num_chunks;
    local_chunks.sub_(chunk_starts.index_select(0, batch));
  }
  return torch::stack({batch, local_chunks}, /*dim=*/1).to(torch::kInt32);
}

void AttentionMetadataBuilder::build_linear_prefill(
    AttentionMetadata& attn_metadata,
    int64_t block_size) {
  constexpr int64_t kDefaultMaxNumPrograms = 1024;
  attn_metadata.chunk_indices =
      build_chunk_indices(attn_metadata.q_cu_seq_lens, block_size);
  const int64_t schedule_size = attn_metadata.chunk_indices.size(0);
  const int64_t max_num_programs =
      std::max(kDefaultMaxNumPrograms, schedule_size) * 2;
  torch::Tensor batch_ptr = torch::full(
      {max_num_programs}, kPadSlotId, attn_metadata.chunk_indices.options());
  torch::Tensor token_block_offset_ptr = torch::full(
      {max_num_programs}, kPadSlotId, attn_metadata.chunk_indices.options());
  batch_ptr.narrow(/*dim=*/0, /*start=*/0, /*length=*/schedule_size)
      .copy_(attn_metadata.chunk_indices.select(/*dim=*/1, /*index=*/0));
  token_block_offset_ptr
      .narrow(/*dim=*/0, /*start=*/0, /*length=*/schedule_size)
      .copy_(attn_metadata.chunk_indices.select(/*dim=*/1, /*index=*/1));

  attn_metadata.batch = std::move(batch_ptr);
  attn_metadata.token_block_offset = std::move(token_block_offset_ptr);
  attn_metadata.tot = static_cast<int32_t>(schedule_size);
}

}  // namespace xllm::layer
