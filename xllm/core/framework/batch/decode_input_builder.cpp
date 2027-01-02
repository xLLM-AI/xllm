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

#include "core/framework/batch/decode_input_builder.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <limits>

#include "core/common/constants.h"
#include "core/framework/model/model_input_types.h"
#include "core/framework/model/seq_lens.h"
#include "core/runtime/forward_params.h"
#include "core/util/tensor_helper.h"

namespace xllm {
namespace {

Slice<int32_t> block_table_row(const torch::Tensor& table, size_t request_id) {
  const size_t width = static_cast<size_t>(table.size(1));
  return {table.const_data_ptr<int32_t>() + request_id * width, width};
}

}  // namespace

DecodeBatchContext make_decode_batch_context(const ForwardInput& input) {
  DecodeBatchContext ctx;
  ctx.num_requests = input.input_params.meta.num_sequences;
  ctx.build_execution_batch =
      input.input_params.meta.is_prefilling_.has_value();

  if (input.token_ids_host.defined()) {
    ctx.token_ids = tensor_slice(input.token_ids_host);
  }
  const auto& positions = input.positions_host;
  const auto stride = positions.size(/*dim=*/-1);
  CHECK_GE(stride, ctx.num_requests);
  const auto axes = positions.dim() == 2 ? positions.size(/*dim=*/0) : 1;
  CHECK(axes == 1 || axes == 3) << "Expected one or three position axes";
  ctx.mrope_stride_ = axes == 3 ? stride : 0;
  ctx.positions = tensor_slice(positions);
  ctx.kv_seq_lens = input.input_params.attention.host.kv_seq_lens;
  CHECK_GE(ctx.kv_seq_lens.size(), static_cast<size_t>(ctx.num_requests));
  const auto& multi_block_tables = input.input_params.multi_block_tables;
  if (!multi_block_tables.empty()) {
    ctx.multi_block_tables.reserve(multi_block_tables.size());
    for (const auto& table : multi_block_tables) {
      CHECK_EQ(table.dim(), 2);
      CHECK_LE(ctx.num_requests, table.size(0));
      ctx.multi_block_tables.emplace_back(to_cpu_contiguous(table));
    }
    return ctx;
  }

  const auto& block_tables = input.input_params.attention.host.block_tables;
  CHECK(block_tables.defined() && block_tables.dim() == 2)
      << "Expected a two-dimensional decode block table";
  CHECK_LE(ctx.num_requests, block_tables.size(/*dim=*/0))
      << "Decode request count exceeds block table rows";
  ctx.block_tables_owner = to_cpu_contiguous(block_tables);
  ctx.block_table_stride = static_cast<int32_t>(ctx.block_tables_owner.size(1));
  ctx.block_tables = tensor_slice(ctx.block_tables_owner);
  const auto& shared_full_block_table =
      input.input_params.attention.host.shared_full_block_table;
  if (shared_full_block_table.defined()) {
    CHECK(shared_full_block_table.sizes() == block_tables.sizes());
    ctx.shared_full_block_tables_owner =
        to_cpu_contiguous(shared_full_block_table);
    ctx.shared_full_block_tables =
        tensor_slice(ctx.shared_full_block_tables_owner);
  }
  return ctx;
}

void prepare_decode_buffers(DecodeBuildBuffers& buffers,
                            const DecodeBatchContext& ctx,
                            size_t num_tokens,
                            bool emit_block_tables,
                            bool emit_token) {
  buffers.emit_token_ = emit_token;
  buffers.emit_block_tables = emit_block_tables;
  buffers.build_execution_batch = ctx.build_execution_batch;
  buffers.out_token_ids.reserve(emit_token ? num_tokens : 0);
  buffers.out_positions.reserve(num_tokens);
  if (ctx.mrope_stride_ != 0) {
    buffers.out_mrope_positions_.resize(3 * num_tokens);
  }
  buffers.out_new_cache_slots.reserve(num_tokens);
  if (!ctx.shared_full_block_tables.empty()) {
    buffers.out_shared_full_slot_mapping.reserve(num_tokens);
  }
  const size_t num_requests = static_cast<size_t>(ctx.num_requests);
  if (emit_block_tables) {
    buffers.out_kv_seq_lens.reserve(num_requests);
    buffers.out_q_cu_seq_lens_.reserve(num_requests + 1);
    buffers.out_multi_block_tables.reserve(ctx.multi_block_tables.size());
    for (const auto& table : ctx.multi_block_tables) {
      auto& out = buffers.out_multi_block_tables.emplace_back();
      out.width = table.size(1);
      out.block_ids.reserve(num_requests * out.width);
    }
    const size_t block_table_stride =
        static_cast<size_t>(ctx.block_table_stride);
    if (block_table_stride > 0) {
      buffers.out_block_table_stride = ctx.block_table_stride;
      buffers.out_block_tables.reserve(num_requests * block_table_stride);
      if (!ctx.shared_full_block_tables.empty()) {
        buffers.out_shared_full_block_tables.reserve(num_requests *
                                                     block_table_stride);
      }
      buffers.out_paged_kv_indices.reserve(num_requests * block_table_stride);
      buffers.out_paged_kv_indptr.reserve(num_requests + 1);
      buffers.out_paged_kv_last_page_len.reserve(num_requests);
    }
  }
}

int32_t append_decode_token(const DecodeBatchContext& ctx,
                            const DecodeTokenInput& token_input,
                            int32_t block_size,
                            DecodeBuildBuffers& buf) {
  const int32_t kv_len_base = ctx.kv_seq_lens[token_input.req_id];
  const int32_t model_position =
      ctx.positions[token_input.req_id] + token_input.position_offset;
  const int32_t cache_position = kv_len_base + token_input.position_offset - 1;
  CHECK_GE(model_position, 0) << "invalid decode model position";
  CHECK_GE(cache_position, 0) << "invalid decode cache position";

  const size_t request_id = static_cast<size_t>(token_input.req_id);
  const size_t request_stride = static_cast<size_t>(ctx.block_table_stride);
  const size_t request_offset = request_id * request_stride;
  const bool use_ring_table = !ctx.multi_block_tables.empty();
  const Slice<int32_t> flat_block_table_slice =
      use_ring_table
          ? block_table_row(ctx.multi_block_tables.front(), request_id)
          : ctx.block_tables.slice(request_offset,
                                   request_offset + request_stride);
  int32_t cache_slot;
  if (token_input.cache_slot_override) {
    cache_slot = *token_input.cache_slot_override;
  } else if (use_ring_table) {
    cache_slot =
        util::slot_for_position</*Ring=*/true>(flat_block_table_slice,
                                               cache_position,
                                               block_size,
                                               flat_block_table_slice.size());
  } else {
    cache_slot = util::compute_slot_mapping</*Ring=*/false>(
        flat_block_table_slice, cache_position, block_size);
  }

  if (buf.emit_token_) {
    buf.out_token_ids.emplace_back(token_input.token_id);
  }
  if (!buf.out_mrope_positions_.empty()) {
    const size_t stride = buf.out_mrope_positions_.size() / 3;
    const size_t offset = buf.out_positions.size();
    buf.out_mrope_positions_[offset] = model_position;
    for (size_t axis = 1; axis < 3; ++axis) {
      buf.out_mrope_positions_[axis * stride + offset] =
          ctx.positions[axis * ctx.mrope_stride_ + request_id] +
          token_input.position_offset;
    }
  }
  buf.out_positions.emplace_back(model_position);
  buf.out_new_cache_slots.emplace_back(cache_slot);
  if (!ctx.shared_full_block_tables.empty()) {
    const Slice<int32_t> final_pages = ctx.shared_full_block_tables.slice(
        request_offset, request_offset + request_stride);
    // Padding rows and explicit padding overrides must not write the finite
    // shared read page or the source request's live KV pages.
    buf.out_shared_full_slot_mapping.emplace_back(
        flat_block_table_slice[0] > 0 && cache_slot > 0
            ? util::compute_slot_mapping</*Ring=*/false>(
                  final_pages, cache_position, block_size)
            : kPadSlotId);
  }
  return cache_position;
}

void append_decode_request(const DecodeBatchContext& ctx,
                           int32_t request_id,
                           int32_t block_size,
                           DecodeBuildBuffers& buf) {
  const int32_t kv_seq_len = ctx.kv_seq_lens[request_id] +
                             buf.out_positions.back() -
                             ctx.positions[request_id];
  buf.out_kv_seq_lens.emplace_back(kv_seq_len);
  if (!buf.emit_block_tables) {
    return;
  }
  buf.out_q_cu_seq_lens_.emplace_back(buf.out_positions.size());
  if (!ctx.multi_block_tables.empty()) {
    for (size_t slot = 0; slot < ctx.multi_block_tables.size(); ++slot) {
      const auto row =
          block_table_row(ctx.multi_block_tables[slot], request_id);
      auto& ids = buf.out_multi_block_tables[slot].block_ids;
      ids.insert(ids.end(), row.begin(), row.end());
    }
    return;
  }
  const size_t width = static_cast<size_t>(ctx.block_table_stride);
  const size_t start = static_cast<size_t>(request_id) * width;
  const auto table = ctx.block_tables.slice(start, start + width);
  buf.out_block_tables.insert(
      buf.out_block_tables.end(), table.begin(), table.end());
  if (!ctx.shared_full_block_tables.empty()) {
    const auto shared_table =
        ctx.shared_full_block_tables.slice(start, start + width);
    buf.out_shared_full_block_tables.insert(
        buf.out_shared_full_block_tables.end(),
        shared_table.begin(),
        shared_table.end());
  }
  util::append_paged_kv_entry(table,
                              kv_seq_len,
                              block_size,
                              buf.out_paged_kv_indptr,
                              buf.out_paged_kv_indices,
                              buf.out_paged_kv_last_page_len);
}

std::pair<int32_t, int32_t> resolve_token_with_position_offset(
    int32_t input_token_id,
    const Slice<int64_t>& last_step_tokens,
    int32_t last_step_decode_num) {
  CHECK_GT(last_step_decode_num, 0);
  if (input_token_id >= 0) {
    return {input_token_id, 0};
  }

  const int32_t placeholder_idx = -input_token_id - 1;
  const int32_t base_idx = placeholder_idx * last_step_decode_num;
  CHECK_LE(base_idx + last_step_decode_num,
           static_cast<int32_t>(last_step_tokens.size()));

  int32_t token_id = 0;
  int32_t position_offset = -1;
  for (int32_t i = 0; i < last_step_decode_num; ++i) {
    const int64_t candidate = last_step_tokens[base_idx + i];
    if (candidate >= 0) {
      CHECK_LE(candidate,
               static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
      token_id = static_cast<int32_t>(candidate);
      ++position_offset;
    }
  }
  return {token_id, position_offset};
}

bool has_distinct_mrope_axes(const DecodeBuildBuffers& buf) {
  return !buf.out_mrope_positions_.empty() &&
         !std::equal(
             buf.out_mrope_positions_.begin() + buf.out_positions.size(),
             buf.out_mrope_positions_.end(),
             buf.out_mrope_positions_.begin());
}
void set_token_position_tensors(ForwardInput& input,
                                const DecodeBuildBuffers& buf) {
  const auto& mrope_positions = buf.out_mrope_positions_;
  if (!has_distinct_mrope_axes(buf)) {
    input.positions_host = make_pinned_cpu_tensor(buf.out_positions);
  } else {
    input.positions_host =
        make_pinned_cpu_tensor(mrope_positions)
            .view({3, static_cast<int64_t>(buf.out_positions.size())});
  }
  if (buf.emit_token_) {
    input.token_ids_host = make_pinned_cpu_tensor(buf.out_token_ids);
    input.token_ids = safe_to(input.token_ids_host,
                              input.token_ids.options(),
                              /*non_blocking=*/true);
  }
  input.positions = safe_to(input.positions_host,
                            input.positions.options(),
                            /*non_blocking=*/true);
  input.runtime.device_tensors_ready = buf.emit_token_;
}

DecodeBuildBuffers expand_decode_inputs(const ForwardInput& input,
                                        int32_t num_decode_tokens_per_req,
                                        int32_t block_size,
                                        std::optional<int32_t> mask_token_id) {
  CHECK_GT(num_decode_tokens_per_req, 0);
  const DecodeBatchContext ctx = make_decode_batch_context(input);
  const int32_t num_reqs = ctx.num_requests;
  CHECK_GE(ctx.token_ids.size(), static_cast<size_t>(num_reqs));
  DecodeBuildBuffers buf;
  prepare_decode_buffers(
      buf,
      ctx,
      static_cast<size_t>(num_reqs) * num_decode_tokens_per_req,
      /*emit_block_tables=*/false);
  buf.out_kv_seq_lens.reserve(num_reqs);
  buf.out_q_cu_seq_lens_.reserve(num_reqs + 1);

#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU)
  const bool build_paged_kv = !ctx.block_tables.empty();
#endif
  for (int32_t req_id = 0; req_id < num_reqs; ++req_id) {
    for (int32_t query_idx = 0; query_idx < num_decode_tokens_per_req;
         ++query_idx) {
      DecodeTokenInput token_input;
      token_input.req_id = req_id;
      token_input.token_id = query_idx == 0
                                 ? ctx.token_ids[req_id]
                                 : mask_token_id.value_or(-query_idx);
      token_input.position_offset = query_idx;
      append_decode_token(ctx, token_input, block_size, buf);
    }
    buf.out_q_cu_seq_lens_.emplace_back(buf.out_positions.size());
    const int32_t kv_len =
        ctx.kv_seq_lens[req_id] + num_decode_tokens_per_req - 1;
    buf.out_kv_seq_lens.emplace_back(kv_len);
#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU)
    if (build_paged_kv) {
      const size_t stride = static_cast<size_t>(ctx.block_table_stride);
      const size_t offset = static_cast<size_t>(req_id) * stride;
      util::append_paged_kv_entry(
          ctx.block_tables.slice(offset, offset + stride),
          kv_len,
          block_size,
          buf.out_paged_kv_indptr,
          buf.out_paged_kv_indices,
          buf.out_paged_kv_last_page_len);
    }
#endif
  }
  return buf;
}

void build_decode_metadata(ModelParams& input_params, DecodeBuildBuffers& buf) {
  auto& meta = input_params.meta;
  meta.batch_forward_type = BatchForwardType::DECODE;
  auto& q_cu_seq_lens = input_params.attention.host.q_cu_seq_lens;
  q_cu_seq_lens = std::move(buf.out_q_cu_seq_lens_);
  meta.num_sequences = static_cast<int32_t>(q_cu_seq_lens.size()) - 1;
  meta.q_max_seq_len = util::max_query_len(q_cu_seq_lens);
  update_kv_lengths_and_slots(input_params, buf);
  if (!buf.out_multi_block_tables.empty()) {
    auto& tables = input_params.multi_block_tables;
    tables.clear();
    tables.reserve(buf.out_multi_block_tables.size());
    for (const auto& table : buf.out_multi_block_tables) {
      tables.emplace_back(make_pinned_cpu_tensor(table.block_ids)
                              .view({meta.num_sequences, table.width}));
    }
    input_params.attention.host.block_tables = torch::Tensor();
  } else if (buf.out_block_table_stride > 0) {
    const int32_t num_block_tables = static_cast<int32_t>(
        buf.out_block_tables.size() / buf.out_block_table_stride);
    input_params.attention.host.block_tables =
        make_pinned_cpu_tensor(buf.out_block_tables)
            .view({num_block_tables, buf.out_block_table_stride});
    input_params.multi_block_tables.clear();
    if (!buf.out_shared_full_block_tables.empty()) {
      input_params.attention.host.shared_full_block_table =
          make_pinned_cpu_tensor(buf.out_shared_full_block_tables)
              .view({num_block_tables, buf.out_block_table_stride});
    }
  }
  if (!buf.out_paged_kv_indptr.empty()) {
    input_params.attention.device.paged_kv_indptr =
        make_pinned_cpu_tensor(buf.out_paged_kv_indptr);
    input_params.attention.device.paged_kv_indices =
        make_pinned_cpu_tensor(buf.out_paged_kv_indices);
    input_params.attention.device.paged_kv_last_page_len =
        make_pinned_cpu_tensor(buf.out_paged_kv_last_page_len);
  } else {
    input_params.attention.device.paged_kv_indptr = torch::Tensor();
    input_params.attention.device.paged_kv_indices = torch::Tensor();
    input_params.attention.device.paged_kv_last_page_len = torch::Tensor();
  }
  if (buf.build_execution_batch) {
    meta.is_prefilling_.emplace(meta.num_sequences);
  }
}

void build_decode_input(ForwardInput& input, DecodeBuildBuffers& buf) {
  set_token_position_tensors(input, buf);
  build_decode_metadata(input.input_params, buf);
  input.input_params.attention.rebuild_device_buffer(input.positions.device());
}

}  // namespace xllm
