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

#include "core/kernels/npu/aclnn/fused_infer_attention.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <glog/logging.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "core/framework/model/model_params.h"
#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/npu_ops_api.h"
#include "core/kv_cache/layout/kv_shard_layout.h"
#include "core/layers/common/attention_metadata.h"
#include "core/platform/npu/acl_graph_task_update_context.h"

namespace {

using OptionalTensorRef = const std::optional<at::Tensor>&;
using OptionalSymIntArrayRef = c10::OptionalArrayRef<c10::SymInt>;
using FusedInferAttentionOutSignature =
    std::tuple<at::Tensor, at::Tensor>(const at::Tensor&,
                                       const at::Tensor&,
                                       const at::Tensor&,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalSymIntArrayRef,
                                       OptionalSymIntArrayRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalSymIntArrayRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       OptionalTensorRef,
                                       int64_t,
                                       double,
                                       int64_t,
                                       int64_t,
                                       c10::string_view,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       int64_t,
                                       bool,
                                       OptionalTensorRef,
                                       c10::ArrayRef<at::Tensor>);

std::vector<c10::SymInt> to_sym_ints(torch::IntArrayRef values) {
  std::vector<c10::SymInt> sym_ints;
  sym_ints.reserve(values.size());
  for (int64_t value : values) {
    sym_ints.emplace_back(value);
  }
  return sym_ints;
}

c10::SymIntArrayRef single_token_query_end_offsets(int64_t num_tokens) {
  thread_local std::vector<c10::SymInt> ends;
  if (num_tokens > static_cast<int64_t>(ends.size())) {
    ends.reserve(num_tokens);
    while (static_cast<int64_t>(ends.size()) < num_tokens) {
      ends.emplace_back(static_cast<int64_t>(ends.size()) + 1);
    }
  }
  return c10::SymIntArrayRef(ends).slice(/*start=*/0, num_tokens);
}

const torch::Tensor& fused_infer_causal_mask(const torch::Device& device) {
  const auto index = device.index();
  thread_local std::pair<c10::DeviceIndex, const torch::Tensor*> last_mask{};
  if (last_mask.second && last_mask.first == index) {
    return *last_mask.second;
  }
  static std::mutex mutex;
  static std::unordered_map<c10::DeviceIndex, torch::Tensor> masks;
  std::lock_guard<std::mutex> lock(mutex);
  auto& mask = masks[index];
  if (!mask.defined()) {
    constexpr int64_t kMaskSize = 2048;
    static const auto host_mask = torch::triu(
        torch::ones({kMaskSize, kMaskSize}, /*options=*/torch::kInt8),
        /*diagonal=*/1);
    mask = host_mask.to(device);
  }
  last_mask = {index, &mask};
  return mask;
}

class FusedInferAttentionMask final {
 public:
  FusedInferAttentionMask(const torch::Device& device,
                          int64_t sliding_window,
                          bool use_causal_mask)
      : pre_tokens_(sliding_window > 0 ? sliding_window - 1 : INT32_MAX),
        sparse_mode_(sliding_window > 0 ? 4 : (use_causal_mask ? 3 : 0)) {
    if (sparse_mode_ != 0) {
      tensor_ = fused_infer_causal_mask(device);
    }
  }

  std::optional<torch::Tensor> tensor_;
  int64_t pre_tokens_;
  int64_t sparse_mode_;
};

}  // namespace

namespace xllm::kernel::npu {

class FusedInferAttentionDecodeWorkspace final {
 public:
  FusedInferAttentionDecodeWorkspace(const torch::Tensor& query,
                                     int64_t sliding_window,
                                     bool use_causal_mask)
      : mask_(query.device(), sliding_window, use_causal_mask),
        scale_(std::sqrt(1.0f / query.size(/*dim=*/-1))) {}

  torch::Tensor buffer_;
  torch::Tensor eager_lse_;
  FusedInferAttentionMask mask_;
  std::vector<c10::SymInt> query_end_offsets_;
  double scale_;
};

torch::Tensor npu_packed_bidirectional_attention(const torch::Tensor& query,
                                                 const torch::Tensor& key,
                                                 const torch::Tensor& value,
                                                 int64_t live_sequence_length) {
  const int64_t batch_size = query.size(/*dim=*/0);
  const int64_t sequence_length = query.size(/*dim=*/1);
  std::vector<c10::SymInt> sequence_ends;
  sequence_ends.reserve(2 * batch_size);
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    sequence_ends.emplace_back(batch * sequence_length + live_sequence_length);
    if (live_sequence_length < sequence_length) {
      sequence_ends.emplace_back((batch + 1) * sequence_length);
    }
  }
  auto result = at_npu::native::custom_ops::npu_fused_infer_attention_score(
      query.reshape({-1, query.size(/*dim=*/2), query.size(/*dim=*/3)}),
      key.reshape({-1, key.size(/*dim=*/2), key.size(/*dim=*/3)}),
      value.reshape({-1, value.size(/*dim=*/2), value.size(/*dim=*/3)}),
      /*pse_shift=*/std::nullopt,
      /*atten_mask=*/std::nullopt,
      /*actual_seq_lengths=*/sequence_ends,
      /*actual_seq_lengths_kv=*/sequence_ends,
      /*dequant_scale1=*/std::nullopt,
      /*quant_scale1=*/std::nullopt,
      /*dequant_scale2=*/std::nullopt,
      /*quant_scale2=*/std::nullopt,
      /*quant_offset2=*/std::nullopt,
      /*antiquant_scale=*/std::nullopt,
      /*antiquant_offset=*/std::nullopt,
      /*key_antiquant_scale=*/std::nullopt,
      /*key_antiquant_offset=*/std::nullopt,
      /*value_antiquant_scale=*/std::nullopt,
      /*value_antiquant_offset=*/std::nullopt,
      /*block_table=*/std::nullopt,
      /*query_padding_size=*/std::nullopt,
      /*kv_padding_size=*/std::nullopt,
      /*key_shared_prefix=*/std::nullopt,
      /*value_shared_prefix=*/std::nullopt,
      /*actual_shared_prefix_len=*/std::nullopt,
      /*query_rope=*/std::nullopt,
      /*key_rope=*/std::nullopt,
      /*key_rope_antiquant_scale=*/std::nullopt,
      /*num_heads=*/query.size(/*dim=*/2),
      /*scale=*/std::pow(query.size(/*dim=*/-1), /*exponent=*/-0.5),
      /*pre_tokens=*/INT32_MAX,
      /*next_tokens=*/INT32_MAX,
      /*input_layout=*/"TND",
      /*num_key_value_heads=*/key.size(/*dim=*/2));
  return std::get<0>(result).view(query.sizes());
}

namespace aclnn {

std::shared_ptr<const FusedInferAttentionDecodeWorkspace>
prepare_fused_infer_attention_decode(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    const std::vector<int64_t>& actual_seq_lengths_kv,
    int64_t sliding_window,
    std::optional<torch::IntArrayRef> query_offsets,
    bool softmax_lse_flag,
    bool is_causal) {
  const int64_t tokens = query.size(/*dim=*/0);
  const bool uniform_bucket = query_offsets && query_offsets->empty();
  const int64_t requests = uniform_bucket ? block_table.size(/*dim=*/0) : 0;
  if (uniform_bucket) {
    CHECK_GT(requests, 0);
    CHECK_EQ(tokens % requests, 0);
  }
  const bool causal_mask =
      is_causal && query_offsets &&
      tokens >= (uniform_bucket ? requests + 1 : std::ssize(*query_offsets));
  auto workspace = std::make_shared<FusedInferAttentionDecodeWorkspace>(
      query, sliding_window, causal_mask);
  if (query_offsets && !uniform_bucket) {
    workspace->query_end_offsets_ =
        to_sym_ints(query_offsets->slice(/*start=*/1));
  } else if (uniform_bucket && tokens != requests) {
    const int64_t query_width = tokens / requests;
    auto& query_ends = workspace->query_end_offsets_;
    query_ends.reserve(requests);
    for (int64_t request = 1; request <= requests; ++request) {
      query_ends.emplace_back(request * query_width);
    }
  }
  const auto query_ends =
      workspace->query_end_offsets_.empty()
          ? single_token_query_end_offsets(query.size(/*dim=*/0))
          : c10::SymIntArrayRef(workspace->query_end_offsets_);
  std::vector<c10::SymInt> actual_seq_lengths_kv_sym =
      to_sym_ints(actual_seq_lengths_kv);
  const std::optional<torch::Tensor> none_tensor = std::nullopt;
  const at::OptionalSymIntArrayRef none_int_array = std::nullopt;

  workspace->buffer_ = at_npu::native::custom_ops::
      _npu_fused_infer_attention_score_get_max_workspace(
          query,
          key,
          value,
          none_tensor,
          workspace->mask_.tensor_,
          query_ends,
          actual_seq_lengths_kv_sym,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          block_table,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_int_array,
          none_tensor,
          none_tensor,
          none_tensor,
          /*num_heads=*/query.size(/*dim=*/1),
          workspace->scale_,
          workspace->mask_.pre_tokens_,
          /*next_tokens=*/0,
          /*input_layout=*/"TND",
          /*num_key_value_heads=*/key.size(/*dim=*/-1) / query.size(/*dim=*/-1),
          workspace->mask_.sparse_mode_,
          /*inner_precise=*/0,
          /*block_size=*/key.size(/*dim=*/1),
          /*antiquant_mode=*/0,
          /*key_antiquant_mode=*/0,
          /*value_antiquant_mode=*/0,
          softmax_lse_flag);
  CHECK(workspace->buffer_.defined()) << "FIA workspace must be defined";
  if (!query_offsets) {
    workspace->eager_lse_ = torch::empty(/*size=*/{0}, query.options());
  }
  return workspace;
}

static void npu_fused_infer_attention_decode_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    c10::SymIntArrayRef actual_seq_lengths_kv,
    const FusedInferAttentionDecodeWorkspace& workspace,
    const torch::Tensor& softmax_lse,
    const torch::Tensor& output) {
  const auto query_ends =
      workspace.query_end_offsets_.empty()
          ? single_token_query_end_offsets(query.size(/*dim=*/0))
          : c10::SymIntArrayRef(workspace.query_end_offsets_);
  const std::optional<torch::Tensor> none_tensor = std::nullopt;
  const at::OptionalSymIntArrayRef none_int_array = std::nullopt;
  const std::optional<at::Tensor> workspace_tensor = workspace.buffer_;
  const std::array<at::Tensor, 2> outputs = {output, softmax_lse};
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(/*name=*/"npu::npu_fused_infer_attention_score",
                             /*overload_name=*/"out")
          .typed<FusedInferAttentionOutSignature>();

  op.call(query,
          key,
          value,
          none_tensor,
          workspace.mask_.tensor_,
          query_ends,
          actual_seq_lengths_kv,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          block_table,
          none_tensor,
          none_tensor,
          none_tensor,
          none_tensor,
          none_int_array,
          none_tensor,
          none_tensor,
          none_tensor,
          /*num_heads=*/query.size(/*dim=*/1),
          workspace.scale_,
          workspace.mask_.pre_tokens_,
          /*next_tokens=*/0,
          /*input_layout=*/"TND",
          /*num_key_value_heads=*/key.size(/*dim=*/-1) / query.size(/*dim=*/-1),
          workspace.mask_.sparse_mode_,
          /*inner_precise=*/0,
          /*block_size=*/key.size(/*dim=*/1),
          /*antiquant_mode=*/0,
          /*key_antiquant_mode=*/0,
          /*value_antiquant_mode=*/0,
          /*softmax_lse_flag=*/softmax_lse.numel() != 0,
          workspace_tensor,
          outputs);
}

torch::Tensor fused_infer_attention_decode(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef kv_lengths,
    const FusedInferAttentionDecodeWorkspace& workspace) {
  auto output = torch::empty_like(query);
  npu_fused_infer_attention_decode_out(query,
                                       key,
                                       value,
                                       block_table,
                                       to_sym_ints(kv_lengths),
                                       workspace,
                                       workspace.eager_lse_,
                                       output);
  return output;
}

void npu_fused_infer_attention_decode_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef kv_lengths,
    const FusedInferAttentionDecodeWorkspace& workspace,
    torch::Tensor& softmax_lse,
    torch::Tensor& output) {
  npu_fused_infer_attention_decode_out(query,
                                       key,
                                       value,
                                       block_table,
                                       to_sym_ints(kv_lengths),
                                       workspace,
                                       softmax_lse,
                                       output);
}

std::tuple<torch::Tensor, torch::Tensor> fused_infer_attention(
    const torch::Tensor& query,
    const torch::Tensor& input_key,
    const torch::Tensor& input_value,
    const std::optional<torch::Tensor>& block_table,
    torch::IntArrayRef q_cu_seq_lens,
    std::optional<torch::IntArrayRef> actual_seq_lengths_kv,
    bool softmax_lse_flag,
    bool is_causal,
    int64_t sliding_window) {
  const auto query_end_offsets = q_cu_seq_lens.slice(/*start=*/1);
  const auto kv_lengths = actual_seq_lengths_kv.value_or(query_end_offsets);
  const bool paged = block_table && block_table->defined();
  const auto lse_options = query.options().dtype(/*dtype=*/torch::kFloat32);
  torch::Tensor paged_key, paged_value;
  if (paged) {
    paged_key = input_key.view(
        {input_key.size(/*dim=*/0), input_key.size(/*dim=*/1), -1});
    paged_value = input_value.view(
        {input_value.size(/*dim=*/0), input_value.size(/*dim=*/1), -1});
  }
  const auto& key = paged ? paged_key : input_key;
  const auto& value = paged ? paged_value : input_value;
  const int64_t head_dim = query.size(/*dim=*/-1);
  const double scale = std::sqrt(1.0f / head_dim);
  const int64_t num_heads = query.size(/*dim=*/1);
  const int64_t value_dim = paged ? head_dim : value.size(/*dim=*/-1);
  const int64_t num_key_value_heads =
      paged ? key.size(/*dim=*/-1) / head_dim : key.size(/*dim=*/1);
  auto output = torch::empty({query.size(/*dim=*/0), num_heads, value_dim},
                             query.options());
  auto softmax_lse =
      softmax_lse_flag
          ? torch::empty({query.size(/*dim=*/0), num_heads, 1}, lse_options)
          : torch::empty(/*size=*/{0}, lse_options);

  const torch::TensorList key_tensors(key);
  const torch::TensorList value_tensors(value);

  std::optional<torch::Tensor> none_tensor = std::nullopt;

  const std::optional<torch::IntArrayRef> actual_seq_lengths_opt =
      query_end_offsets;
  const std::optional<torch::IntArrayRef> actual_seq_lengths_kv_opt =
      kv_lengths;
  std::optional<torch::IntArrayRef> none_int_array = std::nullopt;

  char input_layout[] = "TND";
  bool use_sliding_window = sliding_window > 0;
  if (use_sliding_window && is_causal) {
    use_sliding_window = false;
    int64_t previous_end = 0;
    for (const int64_t end : kv_lengths) {
      if (end - previous_end > sliding_window) {
        use_sliding_window = true;
        break;
      }
      if (!paged) {
        previous_end = end;
      }
    }
  }
  const int64_t block_size = paged ? key.size(/*dim=*/1) : 0;
  bool causal_mask = is_causal;
  if (paged && causal_mask && !use_sliding_window &&
      query.size(/*dim=*/0) == static_cast<int64_t>(query_end_offsets.size())) {
    causal_mask = query_end_offsets.front() != 1 ||
                  std::adjacent_find(query_end_offsets.begin(),
                                     query_end_offsets.end(),
                                     [](int64_t first, int64_t second) {
                                       return second - first != 1;
                                     }) != query_end_offsets.end();
  }
  const int64_t next_tokens = is_causal ? 0 : INT32_MAX;
  const FusedInferAttentionMask mask(
      query.device(), use_sliding_window ? sliding_window : 0, causal_mask);

  constexpr int64_t inner_precise = 0;
  constexpr int64_t antiquant_mode = 0;
  constexpr int64_t key_antiquant_mode = 0;
  constexpr int64_t value_antiquant_mode = 0;

  EXEC_NPU_CMD(aclnnFusedInferAttentionScoreV3,
               query,
               key_tensors,
               value_tensors,
               none_tensor,  // pse_shift
               mask.tensor_,
               actual_seq_lengths_opt,
               actual_seq_lengths_kv_opt,
               none_tensor,  // dequant_scale1
               none_tensor,  // quant_scale1
               none_tensor,  // dequant_scale2
               none_tensor,  // quant_scale2
               none_tensor,  // quant_offset2
               none_tensor,  // antiquant_scale
               none_tensor,  // antiquant_offset
               paged ? block_table : std::nullopt,
               none_tensor,     // query_padding_size
               none_tensor,     // kv_padding_size
               none_tensor,     // key_antiquant_scale
               none_tensor,     // key_antiquant_offset
               none_tensor,     // value_antiquant_scale
               none_tensor,     // value_antiquant_offset
               none_tensor,     // key_shared_prefix
               none_tensor,     // value_shared_prefix
               none_int_array,  // actual_shared_prefix_len
               none_tensor,     // query_rope
               none_tensor,     // key_rope
               none_tensor,     // key_rope_antiquant_scale
               num_heads,
               scale,
               mask.pre_tokens_,
               next_tokens,
               input_layout,
               num_key_value_heads,
               mask.sparse_mode_,
               inner_precise,
               block_size,
               antiquant_mode,
               softmax_lse_flag,
               key_antiquant_mode,
               value_antiquant_mode,
               output,
               softmax_lse);

  return {std::move(output), std::move(softmax_lse)};
}

}  // namespace aclnn
}  // namespace xllm::kernel::npu

namespace xllm::npu {

AclGraphTaskUpdateContext::AclGraphTaskUpdateContext(
    const torch::Device& device,
    const ModelParams& capture_params,
    bool use_fia_decode) {
  if ((use_fia_decode && capture_params.meta.q_max_seq_len > 1 &&
       capture_params.attention.host.is_causal) ||
      (capture_params.attn_metadata &&
       capture_params.attn_metadata->sliding_window() > 0)) {
    fused_infer_causal_mask(device);
  }
}

std::vector<c10::SymInt>
AclGraphTaskUpdateContext::prepare_fused_infer_attention_update(
    c10::ArrayRef<int32_t> kv_lengths) const {
  const auto& task = fused_infer_attention_tasks.front();
  const auto batch_size = static_cast<size_t>(task.block_table.size(/*dim=*/0));
  CHECK_LE(kv_lengths.size(), batch_size)
      << "FIA graph update KV lengths exceed the captured batch";
  const auto& query_ends = fused_infer_attention_workspace->query_end_offsets_;
  const int64_t padding_length =
      query_ends.empty() ? 1 : query_ends.front().expect_int();
  std::vector<c10::SymInt> lengths;
  lengths.reserve(batch_size);
  if (task.dcp_size > 1) {
    const KVShardLayout layout(static_cast<int32_t>(task.key.size(/*dim=*/1)),
                               task.dcp_size,
                               task.dcp_rank);
    for (int32_t length : kv_lengths) {
      lengths.emplace_back(layout.local_token_count(length));
    }
    lengths.resize(batch_size, layout.local_token_count(padding_length));
  } else {
    lengths.assign(kv_lengths.begin(), kv_lengths.end());
    lengths.resize(batch_size, padding_length);
  }
  return lengths;
}

void AclGraphTaskUpdateContext::update_fused_infer_attention_task(
    size_t index,
    c10::SymIntArrayRef kv_lengths,
    const c10_npu::NPUStream& update_stream) {
  auto& task = fused_infer_attention_tasks[index];
  c10_npu::graph_task_update_begin(update_stream, task.handle);
  kernel::npu::aclnn::npu_fused_infer_attention_decode_out(
      task.query,
      task.key,
      task.value,
      task.block_table,
      kv_lengths,
      *fused_infer_attention_workspace,
      task.softmax_lse,
      task.output);
  c10_npu::graph_task_update_end(update_stream);
  task.event->record(update_stream);
}

}  // namespace xllm::npu
