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

#include <ATen/ops/scaled_dot_product_attention.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>

#include "core/kernels/npu/aclnn/fused_infer_attention.h"
#include "core/kernels/npu/npu_ops_api.h"
#include "core/kernels/npu/utils.h"
#include "core/layers/common/attention_metadata.h"
#include "core/platform/npu/acl_graph_task_update_context.h"
#include "core/platform/platform.h"

namespace {

torch::Tensor ascend950_packed_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::IntArrayRef q_cu_seq_lens,
    std::optional<torch::IntArrayRef> kv_end_offsets,
    bool is_causal) {
  if (kv_end_offsets) {
    CHECK(q_cu_seq_lens.slice(/*start=*/1).equals(*kv_end_offsets))
        << "Ascend950 torch attention fallback only supports non-chunked "
           "prefill";
  }
  const int64_t token_count = q_cu_seq_lens.back();
  CHECK_EQ(token_count, query.size(/*dim=*/0));
  CHECK_EQ(token_count, key.size(/*dim=*/0));
  CHECK_EQ(token_count, value.size(/*dim=*/0));
  const int64_t num_heads = query.size(/*dim=*/1);
  torch::Tensor output =
      torch::empty({query.size(/*dim=*/0), num_heads, value.size(/*dim=*/-1)},
                   query.options());
  int64_t start = 0;
  for (const int64_t end : q_cu_seq_lens.slice(/*start=*/1)) {
    const int64_t length = end - start;
    const torch::Tensor query_slice = query.narrow(/*dim=*/0, start, length);
    const torch::Tensor key_slice = xllm::kernel::npu::expand_kv_heads(
        key.narrow(/*dim=*/0, start, length), num_heads);
    const torch::Tensor value_slice = xllm::kernel::npu::expand_kv_heads(
        value.narrow(/*dim=*/0, start, length), num_heads);

    const torch::Tensor query_4d = query_slice.permute({1, 0, 2}).unsqueeze(0);
    const torch::Tensor key_4d = key_slice.permute({1, 0, 2}).unsqueeze(0);
    const torch::Tensor value_4d = value_slice.permute({1, 0, 2}).unsqueeze(0);
    const torch::Tensor sequence_output =
        torch::scaled_dot_product_attention(query_4d,
                                            key_4d,
                                            value_4d,
                                            /*attn_mask=*/std::nullopt,
                                            /*dropout_p=*/0.0,
                                            is_causal)
            .squeeze(0)
            .permute({1, 0, 2});
    output.narrow(/*dim=*/0, start, length).copy_(sequence_output);
    start = end;
  }
  return output;
}

class FusedInferAttentionDecodeWorkspaceSignature {
 public:
  c10::DeviceIndex device_index = -1;
  torch::ScalarType query_dtype = torch::kFloat32;
  torch::ScalarType key_dtype = torch::kFloat32;
  torch::ScalarType value_dtype = torch::kFloat32;
  torch::ScalarType block_table_dtype = torch::kInt32;
  int64_t query_heads = 0;
  int64_t head_dim = 0;
  int64_t key_num_blocks = 0;
  int64_t key_block_size = 0;
  int64_t key_hidden_size = 0;
  int64_t value_num_blocks = 0;
  int64_t value_block_size = 0;
  int64_t value_hidden_size = 0;
  int64_t sliding_window_ = 0;

  bool operator==(const FusedInferAttentionDecodeWorkspaceSignature&) const =
      default;
};

struct FusedInferAttentionDecodeWorkspaceEntry {
  FusedInferAttentionDecodeWorkspaceSignature signature;
  std::shared_ptr<const xllm::kernel::npu::FusedInferAttentionDecodeWorkspace>
      workspace;
};

class FusedInferAttentionDecodeWorkspaceCache final {
 public:
  const xllm::kernel::npu::FusedInferAttentionDecodeWorkspace& get(
      const torch::Tensor& query,
      const torch::Tensor& key,
      const torch::Tensor& value,
      const torch::Tensor& block_table,
      const std::vector<int64_t>& actual_seq_lengths_kv,
      int64_t sliding_window) {
    CHECK_EQ(query.dim(), 3) << "FIA decode query must use TND layout";
    CHECK_EQ(key.dim(), 3) << "FIA decode key cache must be three-dimensional";
    CHECK_EQ(value.dim(), 3)
        << "FIA decode value cache must be three-dimensional";
    CHECK_EQ(block_table.dim(), 2)
        << "FIA decode block table must be two-dimensional";
    CHECK_EQ(static_cast<int64_t>(actual_seq_lengths_kv.size()),
             query.size(/*dim=*/0))
        << "FIA decode KV lengths must match query tokens";
    const c10::DeviceIndex device_index = query.device().index();
    const aclrtStream stream =
        c10_npu::getCurrentNPUStream(device_index).stream();
    const FusedInferAttentionDecodeWorkspaceSignature signature{
        .device_index = device_index,
        .query_dtype = query.scalar_type(),
        .key_dtype = key.scalar_type(),
        .value_dtype = value.scalar_type(),
        .block_table_dtype = block_table.scalar_type(),
        .query_heads = query.size(/*dim=*/1),
        .head_dim = query.size(/*dim=*/2),
        .key_num_blocks = key.size(/*dim=*/0),
        .key_block_size = key.size(/*dim=*/1),
        .key_hidden_size = key.size(/*dim=*/2),
        .value_num_blocks = value.size(/*dim=*/0),
        .value_block_size = value.size(/*dim=*/1),
        .value_hidden_size = value.size(/*dim=*/2),
        .sliding_window_ = sliding_window,
    };
    std::vector<FusedInferAttentionDecodeWorkspaceEntry>& stream_entries =
        entries_[stream];
    for (FusedInferAttentionDecodeWorkspaceEntry& entry : stream_entries) {
      if (entry.signature == signature) {
        return *entry.workspace;
      }
    }

    stream_entries.emplace_back(FusedInferAttentionDecodeWorkspaceEntry{
        .signature = signature,
        .workspace =
            xllm::kernel::npu::aclnn::prepare_fused_infer_attention_decode(
                query,
                key,
                value,
                block_table,
                actual_seq_lengths_kv,
                sliding_window,
                /*query_offsets=*/std::nullopt,
                /*softmax_lse_flag=*/false,
                /*is_causal=*/true),
    });
    return *stream_entries.back().workspace;
  }

 private:
  std::unordered_map<aclrtStream,
                     std::vector<FusedInferAttentionDecodeWorkspaceEntry>>
      entries_;
};

}  // namespace

namespace xllm::kernel::npu {

static std::tuple<torch::Tensor, torch::Tensor> fused_infer_attention(
    const torch::Tensor& query,
    const torch::Tensor& input_key,
    const torch::Tensor& input_value,
    const std::optional<torch::Tensor>& block_table,
    torch::IntArrayRef q_cu_seq_lens,
    std::optional<torch::IntArrayRef> actual_seq_lengths_kv,
    bool softmax_lse_flag,
    bool is_causal,
    int64_t sliding_window) {
  const bool paged = block_table && block_table->defined();
  const bool use_torch_fallback = !paged && Platform::is_ascend950();
  if (use_torch_fallback) {
    CHECK_EQ(sliding_window, 0) << "Ascend950 torch attention fallback does "
                                   "not support sliding windows";
    CHECK(!softmax_lse_flag)
        << "Ascend950 torch attention fallback does not return softmax_lse";
  }
  CHECK(!paged || actual_seq_lengths_kv)
      << "paged FIA requires per-request KV lengths";
  CHECK_GT(q_cu_seq_lens.size(), 1);
  if (actual_seq_lengths_kv) {
    CHECK_EQ(q_cu_seq_lens.size(), actual_seq_lengths_kv->size() + 1);
  }

  check_tensor(query, /*name=*/"query", __func__);
  check_tensor(input_key, /*name=*/"key", __func__);
  check_tensor(input_value, /*name=*/"value", __func__);

  const auto lse_options = query.options().dtype(/*dtype=*/torch::kFloat32);
  if (use_torch_fallback) {
    return {ascend950_packed_attention(query,
                                       input_key,
                                       input_value,
                                       q_cu_seq_lens,
                                       actual_seq_lengths_kv,
                                       is_causal),
            torch::empty(/*size=*/{0}, lse_options)};
  }

  return aclnn::fused_infer_attention(query,
                                      input_key,
                                      input_value,
                                      block_table,
                                      q_cu_seq_lens,
                                      actual_seq_lengths_kv,
                                      softmax_lse_flag,
                                      is_causal,
                                      sliding_window);
}

torch::Tensor npu_fused_infer_attention(const torch::Tensor& query,
                                        const torch::Tensor& key,
                                        const torch::Tensor& value,
                                        c10::ArrayRef<int32_t> q_cu_seq_lens) {
  const std::vector<int64_t> offsets(q_cu_seq_lens.begin(),
                                     q_cu_seq_lens.end());
  return std::get<0>(
      fused_infer_attention(query,
                            key,
                            value,
                            /*block_table=*/std::nullopt,
                            offsets,
                            /*actual_seq_lengths_kv=*/std::nullopt,
                            /*softmax_lse_flag=*/false,
                            /*is_causal=*/false,
                            /*sliding_window=*/0));
}

std::tuple<torch::Tensor, torch::Tensor> dcp_prefill_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const layer::AttentionMetadata& metadata) {
  const torch::IntArrayRef query_offsets = metadata.query_start_loc_host();
  return fused_infer_attention(
      query,
      key,
      value,
      /*block_table=*/std::nullopt,
      query_offsets,
      /*actual_seq_lengths_kv=*/std::nullopt,
      /*softmax_lse_flag=*/metadata.kv_shard_batch_metadata->has_context,
      metadata.is_causal,
      /*sliding_window=*/0);
}

static const std::vector<int64_t>& fused_infer_shard_lengths(
    const layer::KVShardBatchMetadata& shard) {
  return shard.local_context_lengths.empty() ? shard.local_kv_lengths
                                             : shard.local_context_lengths;
}

static std::pair<torch::Tensor, torch::Tensor> capture_fused_infer_attention(
    torch::Tensor query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const layer::AttentionMetadata& metadata,
    const torch::Tensor* physical_block_table,
    const layer::KVShardBatchMetadata* shard) {
  const auto& block_table =
      physical_block_table ? *physical_block_table : metadata.block_table;
  const auto& graph_context = metadata.acl_graph_task_update_context;
  CHECK(graph_context != nullptr && graph_context->capturing)
      << "FIA graph update can only be registered during capture";
  auto key = key_cache.view(
      {key_cache.size(/*dim=*/0), key_cache.size(/*dim=*/1), -1});
  auto value = value_cache.view(
      {value_cache.size(/*dim=*/0), value_cache.size(/*dim=*/1), -1});
  const int32_t dcp_size = shard ? shard->kv_split_size : 1;
  const bool softmax_lse_flag = dcp_size > 1;
  const int64_t sliding_window = shard ? 0 : metadata.sliding_window();
  const bool is_causal = !shard && metadata.is_causal;
  const auto& kv_lengths =
      shard ? fused_infer_shard_lengths(*shard) : metadata.npu_kv_lengths();
  xllm::npu::FusedInferAttentionWorkspaceSignature workspace_signature{
      .query_dtype = query.scalar_type(),
      .key_dtype = key.scalar_type(),
      .value_dtype = value.scalar_type(),
      .block_table_dtype = block_table.scalar_type(),
      .device_index = query.device().index(),
      .query_shape = query.sizes().vec(),
      .key_shape = key.sizes().vec(),
      .value_shape = value.sizes().vec(),
      .block_table_shape = block_table.sizes().vec(),
      .query_offsets_ =
          shard ? metadata.query_start_loc_host() : std::vector<int64_t>(),
      .actual_seq_lengths_kv =
          softmax_lse_flag ? std::vector<int64_t>(kv_lengths.size(),
                                                  block_table.size(/*dim=*/1) *
                                                      key.size(/*dim=*/1))
                           : kv_lengths,
      .softmax_lse_flag = softmax_lse_flag,
      .sliding_window_ = sliding_window,
      .is_causal_ = is_causal,
  };
  auto& workspace = graph_context->fused_infer_attention_workspace;
  if (workspace) {
    CHECK(graph_context->fused_infer_attention_workspace_signature ==
          workspace_signature)
        << "FIA graph layers in one bucket require different workspaces";
  } else {
    workspace = aclnn::prepare_fused_infer_attention_decode(
        query,
        key,
        value,
        block_table,
        workspace_signature.actual_seq_lengths_kv,
        sliding_window,
        torch::IntArrayRef(workspace_signature.query_offsets_),
        softmax_lse_flag,
        is_causal);
    graph_context->fused_infer_attention_workspace_signature =
        std::move(workspace_signature);
  }
  auto output = torch::empty_like(query);
  const auto lse_options = query.options().dtype(/*dtype=*/torch::kFloat32);
  torch::Tensor softmax_lse =
      softmax_lse_flag
          ? torch::empty({query.size(/*dim=*/0), query.size(/*dim=*/1), 1},
                         lse_options)
          : torch::empty(/*size=*/{0}, lse_options);
  c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
  auto event = std::make_shared<c10_npu::NPUEvent>(ACL_EVENT_EXTERNAL);
  event->block(stream);
  event->reset(stream);

  c10_npu::graph_task_group_begin(stream);
  aclnn::npu_fused_infer_attention_decode_out(query,
                                              key,
                                              value,
                                              block_table,
                                              kv_lengths,
                                              *workspace,
                                              softmax_lse,
                                              output);
  c10_npu::NPUTaskGroupHandle handle = c10_npu::graph_task_group_end(stream);

  xllm::npu::FusedInferAttentionGraphTask task;
  task.output = output;
  task.softmax_lse = softmax_lse;
  task.query = std::move(query);
  task.key = std::move(key);
  task.value = std::move(value);
  task.block_table = block_table;
  task.dcp_size = dcp_size;
  task.dcp_rank = shard ? shard->kv_split_rank : 0;
  task.capture_order = graph_context->next_capture_order++;
  task.handle = handle;
  task.event = std::move(event);
  graph_context->fused_infer_attention_tasks.emplace_back(std::move(task));
  return {std::move(output), std::move(softmax_lse)};
}

std::pair<torch::Tensor, torch::Tensor> dcp_paged_attention(
    const torch::Tensor& gathered_query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const layer::AttentionMetadata& attention_metadata) {
  const auto& shard_metadata = *attention_metadata.kv_shard_batch_metadata;
  if (attention_metadata.has_paged_decode_plan()) {
    auto [partial_output, partial_lse] =
        capture_fused_infer_attention(gathered_query,
                                      key_cache,
                                      value_cache,
                                      attention_metadata,
                                      /*physical_block_table=*/nullptr,
                                      &shard_metadata);
    partial_lse.masked_fill_(shard_metadata.empty_shard_mask,
                             -std::numeric_limits<float>::infinity());
    return {partial_output, partial_lse};
  }

  const torch::IntArrayRef query_offsets =
      attention_metadata.query_start_loc_host();
  const auto& local_lengths = fused_infer_shard_lengths(shard_metadata);
  auto [partial_output, partial_lse] =
      fused_infer_attention(gathered_query,
                            key_cache,
                            value_cache,
                            attention_metadata.block_table,
                            query_offsets,
                            local_lengths,
                            /*softmax_lse_flag=*/true,
                            /*is_causal=*/false,
                            /*sliding_window=*/0);
  const size_t request_count = local_lengths.size();
  for (size_t request_index = 0; request_index < request_count;
       ++request_index) {
    if (local_lengths[request_index] == 0) {
      const auto start = query_offsets[request_index];
      partial_lse
          .narrow(/*dim=*/0, start, query_offsets[request_index + 1] - start)
          .fill_(-std::numeric_limits<float>::infinity());
    }
  }
  return {partial_output, partial_lse};
}

torch::Tensor npu_fused_infer_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const layer::AttentionMetadata& metadata,
    const torch::Tensor* block_table) {
  if (block_table != nullptr && metadata.acl_graph_task_update_context) {
    return capture_fused_infer_attention(
               query, key, value, metadata, block_table, /*shard=*/nullptr)
        .first;
  }
  const int64_t sliding_window = metadata.sliding_window();
  if (block_table == nullptr ||
      (metadata.queries_are_ragged() &&
       !metadata.packed_kv_cu_seq_lens().defined()) ||
      (sliding_window > 0 && !metadata.has_paged_decode_plan()) ||
      metadata.max_query_len() > 1) {
    return std::get<0>(fused_infer_attention(
        query,
        key,
        value,
        block_table ? std::make_optional(*block_table) : std::nullopt,
        metadata.query_start_loc_host(),
        block_table ? metadata.npu_kv_lengths() : metadata.npu_kv_end_offsets(),
        /*softmax_lse_flag=*/false,
        metadata.is_causal,
        sliding_window));
  }

  const auto key_cache =
      key.view({key.size(/*dim=*/0), key.size(/*dim=*/1), -1});
  const auto value_cache =
      value.view({value.size(/*dim=*/0), value.size(/*dim=*/1), -1});
  thread_local FusedInferAttentionDecodeWorkspaceCache cache;
  const auto& kv_lengths = metadata.npu_kv_lengths();
  const auto& cached_workspace = cache.get(
      query, key_cache, value_cache, *block_table, kv_lengths, sliding_window);
  return aclnn::fused_infer_attention_decode(query,
                                             key_cache,
                                             value_cache,
                                             *block_table,
                                             kv_lengths,
                                             cached_workspace);
}

}  // namespace xllm::kernel::npu
