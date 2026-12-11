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
#include "core/framework/batch/batch_forward_type.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/model/model_type.h"
#include "core/framework/model/seq_lens.h"
#include "core/layers/common/attention_metadata.h"
#include "framework/model/model_args.h"
#include "framework/model/model_params.h"

namespace xllm::layer {

namespace {

#if defined(USE_MUSA)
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

#endif

void materialize_linear_state_validity(
    const ModelParams& params,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options,
    AttentionMetadata& attn_metadata) {
  const auto forward_type = params.meta.batch_forward_type;
  if (forward_type.is_decode() || forward_type.is_empty()) {
    return;
  }

  const int64_t mask_rows =
      static_cast<int64_t>(params.linear_state_validity_mask.size());
  if (mask_rows == 0 && attn_metadata.has_query_tokens()) {
    // Dense batches use -1 for rows without linear state.
    CHECK(std::none_of(
        params.embedding.linear_state_ids.begin(),
        params.embedding.linear_state_ids.end(),
        [](int32_t linear_state_id) { return linear_state_id >= 0; }))
        << "linear-state metadata requires a canonical validity mask";
    return;
  }

  if (mask_rows != 0) {
    if (!params.embedding.linear_state_ids.empty()) {
      CHECK_EQ(mask_rows, params.embedding.linear_state_ids.size());
    } else if (params.embedding.linear_state_indices.defined()) {
      CHECK_EQ(mask_rows, params.embedding.linear_state_indices.numel());
    }
  }

  if (!build_options.materialize_linear_state_validity) {
    return;
  }

  torch::TensorOptions options;
  if (params.embedding.linear_state_indices.defined()) {
    options = params.embedding.linear_state_indices.options();
  } else if (params.attention.device.q_seq_lens.defined()) {
    options = params.attention.device.q_seq_lens.options();
  } else {
    CHECK(device.has_value())
        << "linear state metadata requires a target device";
    options = torch::TensorOptions().device(device.value());
  }
  options = options.dtype(torch::kBool);
  attn_metadata.has_initial_states =
      mask_rows == 0
          ? torch::zeros({1}, options)
          : torch::tensor(params.linear_state_validity_mask, options);
}

}  // namespace

AttentionMetadata AttentionMetadataBuilder::build(
    const ModelParams& params,
    const ModelArgs* args,
    const std::optional<torch::Device>& device,
    const AttentionMetadataBuildOptions& build_options) {
  const auto forward_type = params.meta.batch_forward_type;
  const bool has_query_shape = params.meta.q_max_seq_len != 0;
  std::optional<torch::Device> dummy_device;
  if (!has_query_shape) {
    const auto& tensors = params.attention.device;
    if (tensors.new_cache_slots.defined()) {
      dummy_device = tensors.new_cache_slots.device();
    } else if (tensors.q_seq_lens.defined()) {
      dummy_device = tensors.q_seq_lens.device();
    } else {
      CHECK(device) << "dummy attention requires a target device";
      dummy_device = device;
    }
  }
  const auto& attention = params.attention.host;
  const auto& tensors = params.attention.device;
  torch::Tensor q_cu_seq_lens;
  torch::Tensor kv_offsets;
  if (dummy_device) {
    const auto options =
        torch::dtype(/*dtype=*/torch::kInt32).device(*dummy_device);
    q_cu_seq_lens = torch::arange(/*end=*/2, options);
    kv_offsets = torch::arange(/*end=*/2, options);
  } else {
#if defined(USE_NPU)
    q_cu_seq_lens = tensors.q_cu_seq_lens.defined()
                        ? tensors.q_cu_seq_lens.to(/*dtype=*/torch::kInt32)
                        : util::make_query_start_loc(tensors.q_seq_lens);
#endif
    if (!build_options.skip_cu_seq_lens) {
#if !defined(USE_NPU)
      q_cu_seq_lens = util::make_query_start_loc(tensors.q_seq_lens);
#endif
      kv_offsets = util::make_query_start_loc(tensors.kv_seq_lens);
#if defined(USE_MUSA)
      q_cu_seq_lens = to_int32_contiguous(
          q_cu_seq_lens.defined() ? q_cu_seq_lens : tensors.q_cu_seq_lens);
      kv_offsets = to_int32_contiguous(kv_offsets);
#endif
    }
  }
  const AttentionHostInput* host_lengths = &attention;
  if (dummy_device) {
    static const AttentionHostInput dummy_lengths{
        .q_cu_seq_lens = {0, 1},
        .kv_seq_lens = {1},
    };
    host_lengths = &dummy_lengths;
  }
  const auto kv_len_bound = build_options.kv_len_bound_.value_or(
      dummy_device ? std::max<int64_t>(params.meta.kv_max_seq_len, /*b=*/1)
                   : params.meta.kv_max_seq_len);
  AttentionMetadata attn_metadata(*host_lengths,
                                  std::move(q_cu_seq_lens),
                                  std::move(kv_offsets),
                                  kv_len_bound);
  attn_metadata.is_causal = attention.is_causal;
  attn_metadata.padding_ranges_ = attention.padding_ranges_;
#if !defined(USE_NPU)
  attn_metadata.use_ragged_kv_ = forward_type.is_prefill();
  attn_metadata.use_paged_prefill_ =
      forward_type.is_chunked_prefill() || forward_type.is_mixed();
  attn_metadata.is_dummy = !has_query_shape;
#endif
#if defined(USE_DCU)
  attn_metadata.use_dense_flash_attention =
      params.graph.use_dense_flash_attention;
#endif
  if (args) {
    attn_metadata.sliding_window_ = std::max(args->sliding_window(), /*b=*/0);
  }
  const bool use_block_table = !forward_type.is_prefill() ||
                               (args && is_mla_model_type(args->model_type()));
  if (dummy_device ||
      (attn_metadata.q_cu_seq_lens_host_ && !params.enable_graph &&
       !build_options.skip_cu_seq_lens && params.meta.num_sequences == 0 &&
       !params.parallel.dp_global_sequence_nums.empty())) {
    attn_metadata.has_query_tokens_ = false;
  }
  if (use_block_table) {
    attn_metadata.block_table = params.attention.device.block_tables;
  }
  materialize_linear_state_validity(params,
                                    dummy_device ? dummy_device : device,
                                    build_options,
                                    attn_metadata);
  attn_metadata.slot_mapping = params.attention.device.new_cache_slots;
  attn_metadata.shared_full_block_table =
      params.attention.device.shared_full_block_table;
  attn_metadata.shared_full_slot_mapping =
      params.attention.device.shared_full_slot_mapping;
  attn_metadata.linear_state_indices = params.embedding.linear_state_indices;

  attn_metadata.paged_kv_indptr = params.attention.device.paged_kv_indptr;
  attn_metadata.paged_kv_indices = params.attention.device.paged_kv_indices;
  attn_metadata.paged_kv_last_page_len =
      params.attention.device.paged_kv_last_page_len;
#if defined(USE_CUDA) || defined(USE_MUSA)
  attn_metadata.plan_info = std::make_shared<PlanInfo>();
#endif

#if defined(USE_NPU)
  attn_metadata.acl_graph_task_update_context =
      params.graph.acl_graph_task_update_context;
  if (params.enable_graph && forward_type.is_decode() &&
      ::xllm::ExecutionConfig::get_instance().enable_graph()) {
    attn_metadata.paged_attention_tiling_ = params.graph.paged_attention_tiling;
  }
#endif
  attn_metadata.prefill_without_cache = params.prefill_without_cache;

#if !defined(USE_NPU) && !defined(USE_CUDA) && !defined(USE_MUSA)
  if (use_block_table) {
    attn_metadata.kv_seq_lens = params.attention.device.kv_seq_lens;
    attn_metadata.q_seq_lens = params.attention.device.q_seq_lens;
  }
#endif
#if defined(USE_NPU)
  attn_metadata.kv_seq_lens = tensors.kv_seq_lens;
  attn_metadata.q_seq_lens = tensors.q_seq_lens;
#endif

  if (!has_query_shape) {
    const auto options = torch::TensorOptions()
                             .dtype(/*dtype=*/torch::kInt32)
                             .device(*dummy_device);
    attn_metadata.q_seq_lens = torch::ones({1}, options);
    attn_metadata.slot_mapping =
        torch::full_like(attn_metadata.q_seq_lens, kPadSlotId);
    attn_metadata.kv_seq_lens = torch::ones({1}, options);
    attn_metadata.paged_kv_indptr = torch::arange(2, options);
    attn_metadata.paged_kv_indices = torch::zeros({1}, options);
    attn_metadata.paged_kv_last_page_len = torch::ones({1}, options);
    attn_metadata.block_table = torch::zeros({1, 1}, options);
  }
  attn_metadata.enable_cuda_graph = params.enable_graph;

#if defined(USE_MUSA)
  auto& fa3 = attn_metadata.fa3_metadata;
  if (params.attn_metadata != nullptr) {
    fa3 = params.attn_metadata->fa3_metadata;
  }
  auto fill_host_mirror = [](torch::Tensor& host, const torch::Tensor& device) {
    if (!host.defined() && device.defined()) {
      host = to_int32_contiguous(device.cpu());
    }
  };
  fill_host_mirror(fa3.paged_kv_indptr_host, tensors.paged_kv_indptr);
  fill_host_mirror(fa3.paged_kv_indices_host, tensors.paged_kv_indices);
  fill_host_mirror(fa3.paged_kv_last_page_len_host,
                   tensors.paged_kv_last_page_len);

  if (tensors.block_tables.defined()) {
    attn_metadata.block_table = to_int32_contiguous(tensors.block_tables);
  }
  if (tensors.q_seq_lens.defined()) {
    attn_metadata.q_seq_lens = to_int32_contiguous(tensors.q_seq_lens);
  }
  if (tensors.kv_seq_lens.defined()) {
    attn_metadata.kv_seq_lens = to_int32_contiguous(tensors.kv_seq_lens);
  }
#endif

#if defined(USE_ILU)
  attn_metadata.block_table = params.attention.device.block_tables;
#endif

  if (!build_options.skip_cu_seq_lens) {
    if (forward_type.is_prefill() && attn_metadata.kv_cu_seq_lens.defined()) {
      attn_metadata.layout_ = AttentionMetadata::QueryLayout::PACKED;
    } else if ((forward_type.is_chunked_prefill() || forward_type.is_mixed()) &&
               attn_metadata.q_cu_seq_lens.defined()) {
      attn_metadata.layout_ = AttentionMetadata::QueryLayout::PAGED;
    }
  }
#if defined(USE_CUDA) || defined(USE_MUSA)
  if (!attn_metadata.enable_cuda_graph &&
      (attn_metadata.queries_are_ragged() ||
       attn_metadata.max_query_len() > 1) &&
      attn_metadata.q_cu_seq_lens.defined()) {
#if defined(USE_CUDA)
    attn_metadata.q_cu_seq_lens =
        attn_metadata.q_cu_seq_lens.to(/*device=*/torch::kCUDA);
#else
    attn_metadata.q_cu_seq_lens =
        attn_metadata.q_cu_seq_lens.to(/*device=*/torch::kPrivateUse1);
#endif
  }
#endif
  if (build_options.kv_shard_layout.has_value()) {
    attn_metadata.kv_shard_batch_metadata =
        build_kv_shard_batch_metadata(attn_metadata,
                                      build_options.kv_shard_layout.value(),
                                      /*materialize_attention_lengths=*/true);
  }
  return attn_metadata;
}

AttentionMetadata::HostLengths::HostLengths(std::vector<int32_t> values)
    : values_(std::move(values)), maximum_(0) {
#if defined(USE_NPU)
  npu_kv_lengths_.reserve(values_.size());
  npu_kv_end_offsets_.reserve(values_.size());
#endif
  for (int32_t length : values_) {
    num_valid_tokens_ += length;
    maximum_ = std::max(maximum_, length);
#if defined(USE_NPU)
    npu_kv_lengths_.push_back(length);
    npu_kv_end_offsets_.push_back(num_valid_tokens_);
#endif
  }
}

torch::Tensor AttentionMetadata::host_lengths_tensor(
    const std::shared_ptr<HostLengths>& lengths) {
  return torch::from_blob(
      lengths->values_.data(),
      {static_cast<int64_t>(lengths->values_.size())},
      [owner = lengths](void*) mutable { owner.reset(); },
      torch::TensorOptions()
          .dtype(/*dtype=*/torch::kInt32)
          .device(/*device=*/torch::kCPU));
}

AttentionMetadata::AttentionMetadata(const AttentionHostInput& host_lengths,
                                     torch::Tensor q_offsets,
                                     torch::Tensor kv_offsets,
                                     std::optional<int64_t> kv_len_bound)
    : q_cu_seq_lens(std::move(q_offsets)),
      kv_cu_seq_lens(std::move(kv_offsets)),
      host_kv_lengths_(
          host_lengths.kv_seq_lens.empty()
              ? nullptr
              : std::make_shared<HostLengths>(host_lengths.kv_seq_lens)),
      kv_len_bound_(kv_len_bound) {
  if (!host_lengths.q_cu_seq_lens.empty()) {
    update_host_query_offsets(
        {host_lengths.q_cu_seq_lens.begin(), host_lengths.q_cu_seq_lens.end()});
  } else if (!host_lengths.q_seq_lens.empty()) {
    std::vector<int64_t> offsets;
    util::fill_query_start_loc(offsets, host_lengths.q_seq_lens);
    update_host_query_offsets(std::move(offsets));
  }
#if defined(USE_NPU)
  if (host_kv_lengths_) {
    kv_lengths_host_cache_ = host_lengths_tensor(host_kv_lengths_);
  }
#endif
}

void AttentionMetadata::update_host_query_offsets(
    std::vector<int64_t> offsets) {
  max_query_len_ = 0;
#if !defined(USE_NPU)
  std::vector<int32_t> lengths;
  lengths.reserve(offsets.size() - 1);
#endif
  for (size_t i = 1; i < offsets.size(); ++i) {
    const int64_t length = offsets[i] - offsets[i - 1];
    max_query_len_ = std::max(max_query_len_, length);
#if !defined(USE_NPU)
    lengths.push_back(static_cast<int32_t>(length));
#endif
  }
#if !defined(USE_NPU)
  host_query_lengths_ = std::make_shared<HostLengths>(std::move(lengths));
#endif
  has_query_tokens_ = offsets.back() > 0;
  q_cu_seq_lens_host_ =
      std::make_shared<const std::vector<int64_t>>(std::move(offsets));
}

torch::Tensor AttentionMetadata::kv_lengths_host_tensor() const {
#if defined(USE_NPU)
  return kv_lengths_host_cache_;
#else
  return host_kv_lengths_ ? host_lengths_tensor(host_kv_lengths_)
                          : torch::Tensor();
#endif
}

#if defined(USE_NPU)
const std::vector<int64_t>& AttentionMetadata::npu_kv_lengths() const {
  static const std::vector<int64_t> empty;
  return host_kv_lengths_ ? host_kv_lengths_->npu_kv_lengths_ : empty;
}

const std::vector<int64_t>& AttentionMetadata::npu_kv_end_offsets() const {
  static const std::vector<int64_t> empty;
  return host_kv_lengths_ ? host_kv_lengths_->npu_kv_end_offsets_ : empty;
}
#endif

void AttentionMetadata::use_query_layout(const AttentionMetadata& source) {
  q_cu_seq_lens = source.q_cu_seq_lens;
  q_cu_seq_lens_host_ = source.q_cu_seq_lens_host_;
#if !defined(USE_NPU)
  host_query_lengths_ = source.host_query_lengths_;
#endif
  max_query_len_ = source.max_query_len_;
  has_query_tokens_ = source.has_query_tokens_;
}

AttentionMetadata AttentionMetadata::with_local_sequences(
    const std::vector<int32_t>& q_offsets,
    const std::vector<int32_t>& kv_lengths) const {
  const auto device = q_cu_seq_lens.device();
  const auto options = torch::TensorOptions()
                           .dtype(/*dtype=*/torch::kInt32)
                           .device(/*device=*/torch::kCPU);
  AttentionMetadata local = *this;
  local.q_cu_seq_lens = torch::tensor(q_offsets, options).to(device);
  local.kv_cu_seq_lens =
      torch::tensor(util::query_start_loc(kv_lengths), options).to(device);
  local.kv_seq_lens = torch::tensor(kv_lengths, options).to(device);
  local.update_host_query_offsets({q_offsets.begin(), q_offsets.end()});
  local.kv_len_bound_ = util::max_len(kv_lengths);
  return local;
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

  attn_metadata.batch = batch_ptr.narrow(/*dim=*/0, /*start=*/0, schedule_size);
  attn_metadata.token_block_offset =
      token_block_offset_ptr.narrow(/*dim=*/0, /*start=*/0, schedule_size);
}

}  // namespace xllm::layer
