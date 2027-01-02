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

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/core/SymIntArrayRef.h>
#include <glog/logging.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include "core/kernels/npu/npu_ops_api.h"
#include "core/platform/platform.h"
#include "csrc/npu/aclnn/pytorch_npu_helper.hpp"
#include "csrc/npu/utils.h"

namespace {

using OptionalTensorRef = const std::optional<torch::Tensor>&;
using OptionalSymIntArrayRef = c10::OptionalArrayRef<c10::SymInt>;
using FusedInferAttentionOutSignature =
    std::tuple<torch::Tensor, torch::Tensor>(const torch::Tensor&,
                                             const torch::Tensor&,
                                             const torch::Tensor&,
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
                                             c10::ArrayRef<torch::Tensor>);

std::optional<torch::Tensor> to_optional_tensor(
    const std::optional<torch::Tensor>& tensor_opt) {
  if (tensor_opt.has_value() && tensor_opt.value().defined()) {
    return tensor_opt.value();
  }
  return std::nullopt;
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
  double scale = 0.0;

  bool operator==(const FusedInferAttentionDecodeWorkspaceSignature&) const =
      default;
};

struct FusedInferAttentionDecodeWorkspaceEntry {
  FusedInferAttentionDecodeWorkspaceSignature signature;
  torch::Tensor workspace;
  torch::Tensor softmax_lse;
};

class FusedInferAttentionDecodeWorkspaceCache final {
 public:
  FusedInferAttentionDecodeWorkspaceEntry& get(
      const torch::Tensor& query,
      const torch::Tensor& key,
      const torch::Tensor& value,
      const torch::Tensor& block_table,
      torch::IntArrayRef actual_seq_lengths,
      torch::IntArrayRef actual_seq_lengths_kv,
      double scale) {
    const c10::DeviceIndex device_index = query.device().index();
    const aclrtStream stream =
        c10_npu::getCurrentNPUStream(device_index).stream();
    CHECK_EQ(query.dim(), 3) << "FIA decode query must use TND layout";
    CHECK_EQ(key.dim(), 3) << "FIA decode key cache must be three-dimensional";
    CHECK_EQ(value.dim(), 3)
        << "FIA decode value cache must be three-dimensional";
    CHECK_EQ(block_table.dim(), 2)
        << "FIA decode block table must be two-dimensional";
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
        .scale = scale,
    };
    std::vector<FusedInferAttentionDecodeWorkspaceEntry>& stream_entries =
        entries_[stream];
    for (FusedInferAttentionDecodeWorkspaceEntry& entry : stream_entries) {
      if (entry.signature == signature) {
        return entry;
      }
    }

    torch::Tensor workspace =
        xllm::kernel::npu::npu_fused_infer_attention_decode_get_max_workspace(
            query,
            key,
            value,
            block_table,
            actual_seq_lengths,
            actual_seq_lengths_kv,
            scale);
    CHECK(workspace.defined()) << "FIA eager workspace must be defined";
    CHECK_EQ(workspace.device(), query.device())
        << "FIA eager workspace must be on the query device";

    stream_entries.emplace_back(FusedInferAttentionDecodeWorkspaceEntry{
        .signature = signature,
        .workspace = std::move(workspace),
        .softmax_lse = torch::empty({0}, query.options()),
    });
    return stream_entries.back();
  }

 private:
  std::unordered_map<aclrtStream,
                     std::vector<FusedInferAttentionDecodeWorkspaceEntry>>
      entries_;
};

}  // namespace

namespace xllm::kernel::npu {

torch::Tensor npu_fused_infer_attention_decode_get_max_workspace(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef actual_seq_lengths,
    torch::IntArrayRef actual_seq_lengths_kv,
    double scale,
    bool softmax_lse_flag,
    const torch::Tensor& mask,
    int64_t sliding_window) {
  const auto actual_seq_lengths_sym =
      c10::fromIntArrayRefKnownNonNegative(actual_seq_lengths);
  const auto actual_seq_lengths_kv_sym =
      c10::fromIntArrayRefKnownNonNegative(actual_seq_lengths_kv);
  const std::optional<torch::Tensor> none_tensor = std::nullopt;
  const auto atten_mask =
      mask.defined() ? std::make_optional(mask) : std::nullopt;
  const int64_t sparse_mode = sliding_window > 0 ? 4 : (atten_mask ? 3 : 0);
  const at::OptionalSymIntArrayRef none_int_array = std::nullopt;

  return at_npu::native::custom_ops::
      _npu_fused_infer_attention_score_get_max_workspace(
          query,
          key,
          value,
          none_tensor,
          atten_mask,
          actual_seq_lengths_sym,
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
          scale,
          sliding_window > 0 ? sliding_window - 1 : INT32_MAX,
          /*next_tokens=*/0,
          "TND",
          /*num_key_value_heads=*/key.size(/*dim=*/-1) / query.size(/*dim=*/-1),
          sparse_mode,
          /*inner_precise=*/0,
          /*block_size=*/key.size(/*dim=*/1),
          /*antiquant_mode=*/0,
          /*key_antiquant_mode=*/0,
          /*value_antiquant_mode=*/0,
          softmax_lse_flag);
}

void npu_fused_infer_attention_decode_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef actual_seq_lengths,
    torch::IntArrayRef actual_seq_lengths_kv,
    double scale,
    const torch::Tensor& workspace,
    torch::Tensor& output,
    torch::Tensor& softmax_lse,
    const torch::Tensor& mask,
    int64_t sliding_window) {
  const auto actual_seq_lengths_sym =
      c10::fromIntArrayRefKnownNonNegative(actual_seq_lengths);
  const auto actual_seq_lengths_kv_sym =
      c10::fromIntArrayRefKnownNonNegative(actual_seq_lengths_kv);
  const std::optional<torch::Tensor> none_tensor = std::nullopt;
  const auto atten_mask =
      mask.defined() ? std::make_optional(mask) : std::nullopt;
  const int64_t sparse_mode = sliding_window > 0 ? 4 : (atten_mask ? 3 : 0);
  const at::OptionalSymIntArrayRef none_int_array = std::nullopt;
  const std::optional<torch::Tensor> workspace_tensor = workspace;
  const std::array<torch::Tensor, 2> outputs = {output, softmax_lse};
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("npu::npu_fused_infer_attention_score", "out")
          .typed<FusedInferAttentionOutSignature>();

  op.call(query,
          key,
          value,
          none_tensor,
          atten_mask,
          actual_seq_lengths_sym,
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
          scale,
          sliding_window > 0 ? sliding_window - 1 : INT32_MAX,
          /*next_tokens=*/0,
          "TND",
          /*num_key_value_heads=*/key.size(/*dim=*/-1) / query.size(/*dim=*/-1),
          sparse_mode,
          /*inner_precise=*/0,
          /*block_size=*/key.size(/*dim=*/1),
          /*antiquant_mode=*/0,
          /*key_antiquant_mode=*/0,
          /*value_antiquant_mode=*/0,
          /*softmax_lse_flag=*/softmax_lse.numel() != 0,
          workspace_tensor,
          outputs);
}

void npu_fused_infer_attention_decode_out_cached(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef actual_seq_lengths,
    torch::IntArrayRef actual_seq_lengths_kv,
    double scale,
    torch::Tensor& output) {
  thread_local FusedInferAttentionDecodeWorkspaceCache cache;
  FusedInferAttentionDecodeWorkspaceEntry& cache_entry =
      cache.get(query,
                key,
                value,
                block_table,
                actual_seq_lengths,
                actual_seq_lengths_kv,
                scale);
  npu_fused_infer_attention_decode_out(query,
                                       key,
                                       value,
                                       block_table,
                                       actual_seq_lengths,
                                       actual_seq_lengths_kv,
                                       scale,
                                       cache_entry.workspace,
                                       output,
                                       cache_entry.softmax_lse);
}

std::tuple<torch::Tensor, torch::Tensor> npu_fused_infer_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const std::optional<torch::Tensor>& atten_mask,
    const std::optional<torch::Tensor>& block_table,
    const std::vector<int64_t>& actual_seq_lengths,
    const std::vector<int64_t>& actual_seq_lengths_kv,
    double scale,
    bool softmax_lse_flag,
    bool is_causal,
    int64_t sliding_window) {
  check_tensor(query, "query", "npu_fused_infer_attention");
  check_tensor(key, "key", "npu_fused_infer_attention");
  check_tensor(value, "value", "npu_fused_infer_attention");
  CHECK(!actual_seq_lengths.empty()) << "actual_seq_lengths must not be empty";
  CHECK(!actual_seq_lengths_kv.empty())
      << "actual_seq_lengths_kv must not be empty";
  torch::IntArrayRef query_end_offsets(actual_seq_lengths);
  if (query_end_offsets.size() == actual_seq_lengths_kv.size() + 1 &&
      query_end_offsets.front() == 0) {
    query_end_offsets = query_end_offsets.slice(/*start=*/1);
  }

  const int64_t num_heads = query.size(/*dim=*/1);
  const auto lse_options = query.options().dtype(/*dtype=*/torch::kFloat32);
  if (Platform::is_ascend950() && !block_table.has_value()) {
    CHECK(!softmax_lse_flag)
        << "Ascend950 torch attention fallback does not return softmax_lse";
    CHECK(query_end_offsets.equals(actual_seq_lengths_kv))
        << "Ascend950 torch attention fallback only supports non-chunked "
           "prefill";
    CHECK_EQ(query_end_offsets.back(), query.size(/*dim=*/0));
    CHECK_EQ(query_end_offsets.back(), key.size(/*dim=*/0));
    auto output = torch::empty_like(query);
    int64_t start = 0;
    for (const int64_t end : query_end_offsets) {
      const auto sequence_slice = [start, end](const torch::Tensor& tensor) {
        return tensor.narrow(/*dim=*/0, start, end - start);
      };
      const auto k = expand_kv_heads(sequence_slice(key), num_heads);
      const auto v = expand_kv_heads(sequence_slice(value), num_heads);
      auto result = torch::scaled_dot_product_attention(
          sequence_slice(query)
              .transpose(/*dim0=*/0, /*dim1=*/1)
              .unsqueeze(/*dim=*/0),
          k.transpose(/*dim0=*/0, /*dim1=*/1).unsqueeze(/*dim=*/0),
          v.transpose(/*dim0=*/0, /*dim1=*/1).unsqueeze(/*dim=*/0),
          /*attn_mask=*/std::nullopt,
          /*dropout_p=*/0.0,
          is_causal,
          scale);
      sequence_slice(output).copy_(
          result.squeeze(/*dim=*/0).transpose(/*dim0=*/0, /*dim1=*/1));
      start = end;
    }
    return {output, torch::empty(/*size=*/{0}, lse_options)};
  }

  const int64_t head_dim = query.size(/*dim=*/-1);
  const int64_t value_dim = block_table ? head_dim : value.size(/*dim=*/-1);
  const int64_t num_key_value_heads =
      block_table ? key.size(/*dim=*/-1) / head_dim : key.size(/*dim=*/1);
  auto output = torch::empty({query.size(/*dim=*/0), num_heads, value_dim},
                             query.options());
  auto softmax_lse =
      softmax_lse_flag
          ? torch::empty({query.size(/*dim=*/0), num_heads, 1}, lse_options)
          : torch::empty(/*size=*/{0}, lse_options);

  const torch::TensorList key_tensors(key);
  const torch::TensorList value_tensors(value);

  std::optional<torch::Tensor> none_tensor = std::nullopt;
  std::optional<torch::Tensor> atten_mask_tensor =
      to_optional_tensor(atten_mask);
  std::optional<torch::Tensor> block_table_tensor =
      to_optional_tensor(block_table);

  const std::optional<torch::IntArrayRef> actual_seq_lengths_opt =
      query_end_offsets;
  const std::optional<torch::IntArrayRef> actual_seq_lengths_kv_opt(
      actual_seq_lengths_kv);
  std::optional<torch::IntArrayRef> none_int_array = std::nullopt;

  char input_layout[] = "TND";
  bool use_sliding_window = sliding_window > 0;
  if (use_sliding_window && is_causal) {
    use_sliding_window = false;
    int64_t previous_end = 0;
    for (const int64_t end : actual_seq_lengths_kv) {
      if (end - previous_end > sliding_window) {
        use_sliding_window = true;
        break;
      }
      if (!block_table_tensor) {
        previous_end = end;
      }
    }
  }
  const int64_t pre_tokens =
      use_sliding_window ? sliding_window - 1 : INT32_MAX;
  const int64_t next_tokens = is_causal ? 0 : INT32_MAX;
  const int64_t block_size = block_table_tensor ? key.size(/*dim=*/1) : 0;
  const int64_t sparse_mode =
      use_sliding_window ? 4 : (atten_mask_tensor ? 3 : 0);
  int64_t inner_precise = 0;
  int64_t antiquant_mode = 0;
  int64_t key_antiquant_mode = 0;
  int64_t value_antiquant_mode = 0;

  EXEC_NPU_CMD(aclnnFusedInferAttentionScoreV3,
               query,
               key_tensors,
               value_tensors,
               none_tensor,  // pse_shift
               atten_mask_tensor,
               actual_seq_lengths_opt,
               actual_seq_lengths_kv_opt,
               none_tensor,  // dequant_scale1
               none_tensor,  // quant_scale1
               none_tensor,  // dequant_scale2
               none_tensor,  // quant_scale2
               none_tensor,  // quant_offset2
               none_tensor,  // antiquant_scale
               none_tensor,  // antiquant_offset
               block_table_tensor,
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
               pre_tokens,
               next_tokens,
               input_layout,
               num_key_value_heads,
               sparse_mode,
               inner_precise,
               block_size,
               antiquant_mode,
               softmax_lse_flag,
               key_antiquant_mode,
               value_antiquant_mode,
               output,
               softmax_lse);

  return {output, softmax_lse};
}

}  // namespace xllm::kernel::npu
