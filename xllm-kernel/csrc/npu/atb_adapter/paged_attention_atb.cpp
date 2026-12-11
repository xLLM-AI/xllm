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

#include <acl/acl.h>
#include <atb/context.h>
#include <customize/custom_paged_attention_function.h>
#include <customize/customize_op_params.h>

#include <cmath>
#include <iterator>
#include <map>
#include <mutex>
#include <span>
#include <tuple>
#include <utility>

#include "core/kernels/npu/paged_attention_plan.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "csrc/npu/atb_adapter/ops_api.h"

namespace {

torch::Tensor grouped_paged_attention_mask(
    const torch::Tensor& key_cache,
    const torch::Tensor& logical_block_table,
    int64_t num_tokens) {
  const int64_t query_width = num_tokens / logical_block_table.size(/*dim=*/0);
  if (query_width == 1) {
    return {};
  }
  const int64_t capacity = (logical_block_table.size(/*dim=*/1) -
                            xllm::kernel::npu::kGraphBlockTableSpareColumns) *
                           key_cache.size(/*dim=*/1);
  using MaskKey =
      std::tuple<c10::DeviceIndex, c10::ScalarType, int64_t, int64_t>;
  const MaskKey key{key_cache.device().index(),
                    key_cache.scalar_type(),
                    capacity,
                    query_width};
  thread_local std::pair<MaskKey, const torch::Tensor*> last_mask{};
  if (last_mask.second && last_mask.first == key) {
    return *last_mask.second;
  }
  static std::mutex mutex;
  static std::map<MaskKey, torch::Tensor> masks;
  std::lock_guard<std::mutex> lock(mutex);
  auto& mask = masks[key];
  if (!mask.defined()) {
    const auto columns = torch::arange(capacity, /*options=*/torch::kInt32);
    const auto boundary = torch::arange(
        capacity - query_width + 1, capacity + 1, /*options=*/torch::kInt32);
    mask = torch::zeros({query_width, capacity}, key_cache.scalar_type())
               .masked_fill_(columns >= boundary.unsqueeze(/*dim=*/1),
                             /*value=*/-9984.0f)
               .to(key_cache.device());
  }
  last_mask = {key, &mask};
  return mask;
}

atb::infer::PagedAttentionParam createPagedAttentionParam(
    const at::Tensor& query,
    const at::Tensor& key_cache) {
  atb::infer::PagedAttentionParam pagedparam;
  pagedparam.headNum = query.size(/*dim=*/-2);
  pagedparam.qkScale = std::sqrt(1.0f / query.size(/*dim=*/-1));
  pagedparam.kvHeadNum = key_cache.size(/*dim=*/-2);
  pagedparam.maskType = atb::infer::PagedAttentionParam::UNDEFINED;
  pagedparam.batchRunStatusEnable = false;
  pagedparam.quantType = atb::infer::PagedAttentionParam::TYPE_QUANT_UNDEFINED;
  pagedparam.outDataType = ACL_DT_UNDEFINED;
  pagedparam.hasQuantOffset = false;
  pagedparam.compressType =
      atb::infer::PagedAttentionParam::COMPRESS_TYPE_UNDEFINED;
  pagedparam.calcType = atb::infer::PagedAttentionParam::CALC_TYPE_UNDEFINED;
  pagedparam.scaleType = atb::infer::PagedAttentionParam::SCALE_TYPE_TOR;
  pagedparam.inputLayout = atb::infer::TYPE_BSND;
  pagedparam.mlaVHeadSize = 0;
  return pagedparam;
}

}  // namespace

namespace xllm::kernel::npu {

torch::Tensor PagedAttentionPlan::forward(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& logical_block_table,
    const at::Tensor* physical_block_table,
    const at::Tensor& context_lens,
    const PagedAttentionTiling* tiling) {
  const c10::OptionalDeviceGuard device_guard(device_of(query));
  const auto& block_table =
      physical_block_table ? *physical_block_table : logical_block_table;
  auto output = at::empty_like(query);
  auto params = createPagedAttentionParam(query, key_cache);

  atb::ParamSetter setter;
  setter.Input(query, /*format_trans=*/true)
      .Input(key_cache)
      .Input(value_cache)
      .Input(block_table, /*format_trans=*/true)
      .Input(context_lens, /*format_trans=*/true);
  if (!tiling) {
    setter.Output(output);
    auto* operation =
        atb::OpParamCache<atb::infer::PagedAttentionParam>::getInstance()
            .get_operation(params, /*name=*/"PagedAttentionOperation");
    atb::run_atb_cmd(operation, setter, /*op_name=*/"PagedAttentionOperation");
    return output;
  }

  const auto mask = grouped_paged_attention_mask(
      key_cache, logical_block_table, query.size(/*dim=*/0));
  if (mask.defined()) {
    params.maskType = atb::infer::PagedAttentionParam::MASK_TYPE_SPEC;
    params.calcType = atb::infer::PagedAttentionParam::CALC_TYPE_SPEC;
    setter.Input(mask);
  }
  setter.Input(tiling->data_, /*format_trans=*/true);
  if (mask.defined()) {
    setter.Input(at::full({block_table.size(/*dim=*/0)},
                          mask.size(/*dim=*/0),
                          at::TensorOptions().dtype(/*dtype=*/at::kInt)),
                 /*format_trans=*/true);
  }
  setter.Output(output);
  auto* operation =
      atb::OpParamCache<
          atb::customize::CustomPagedAttentionParam>::getInstance()
          .get_operation(atb::customize::CustomPagedAttentionParam(params),
                         /*name=*/"CustomPagedAttentionOperation");
  atb::run_atb_cmd(
      operation, setter, /*op_name=*/"CustomPagedAttentionOperation");
  return output;
}

namespace {

constexpr int64_t kCustomPagedAttentionTilingCapacityWords = 1024 * 256;

}  // namespace

PagedAttentionPlan::PagedAttentionPlan(int32_t num_heads,
                                       aclDataType query_dtype,
                                       const torch::Device& device)
    : num_heads_(num_heads),
      query_dtype_(query_dtype),
      tiling_(std::make_shared<PagedAttentionTiling>(torch::zeros(
          /*size=*/{kCustomPagedAttentionTilingCapacityWords},
          torch::dtype(/*dtype=*/torch::kInt32).device(device)))) {
  CHECK_EQ(atb::customize::CreatePlanContext(&context_), atb::NO_ERROR)
      << "Failed to create ATB context for paged attention plan";
  CHECK_EQ(aclrtCreateStream(&stream_), ACL_SUCCESS)
      << "Failed to create ACL stream for paged attention plan";
  context_->SetExecuteStream(stream_);
  CHECK_EQ(context_->SetLaunchMode(
               /*launchMode=*/atb::LaunchMode::GRAPH_LAUNCH_MODE),
           atb::NO_ERROR)
      << "Failed to set launch mode to GRAPH_LAUNCH_MODE";
}

PagedAttentionPlan::~PagedAttentionPlan() {
  if (single_) {
    atb::DestroyOperation(single_);
    atb::DestroyOperation(grouped_);
  }
  aclrtDestroyStream(stream_);
  atb::DestroyContext(context_);
}

std::optional<PagedAttentionPlanDescriptor> PagedAttentionPlan::setup(
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_seq_lens,
    const std::vector<int32_t>& host_kv_seq_lens,
    int64_t num_tokens,
    bool copy_to_device) {
  const int64_t num_requests = std::ssize(host_kv_seq_lens);
  CHECK_GT(num_requests, 0);
  const int64_t query_width = num_tokens / num_requests;
  if (!copy_to_device && query_width <= 1) {
    return std::nullopt;
  }
  const int64_t head_dim = key_cache.size(/*dim=*/-1);
  if (!single_) {
    atb::customize::CustomPagedAttentionParam params;
    params.headNum = num_heads_;
    params.kvHeadNum = key_cache.size(/*dim=*/-2);
    params.qkScale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    params.outDataType = query_dtype_;
    CHECK_EQ(atb::CreateOperation(params, &single_), atb::NO_ERROR)
        << "Failed to create custom paged attention plan operation";
    params.maskType = atb::infer::PagedAttentionParam::MASK_TYPE_SPEC;
    params.calcType = atb::infer::PagedAttentionParam::CALC_TYPE_SPEC;
    CHECK_EQ(atb::CreateOperation(params, &grouped_), atb::NO_ERROR)
        << "Failed to create grouped paged attention plan operation";
  }
  atb::Tensor atb_k_cache = atb::at_tensor_to_atb_tensor(key_cache);
  atb::Tensor atb_v_cache = atb::at_tensor_to_atb_tensor(value_cache);
  atb::Tensor atb_block_tables = atb::at_tensor_to_atb_tensor(block_table);
  atb::Tensor atb_context_lens = atb::at_tensor_to_atb_tensor(kv_seq_lens);
  atb_context_lens.hostData = const_cast<int32_t*>(host_kv_seq_lens.data());
  atb::Tensor atb_tiling_data = atb::at_tensor_to_atb_tensor(tiling_->data_);

  atb_tiling_data.desc.dtype = ACL_UINT32;

  // Setup needs the query layout, not query data.
  atb::Tensor atb_query;
  atb_query.desc.dtype = query_dtype_;
  atb_query.desc.format = ACL_FORMAT_ND;
  atb_query.desc.shape.dimNum = 3;
  atb_query.desc.shape.dims[0] = num_tokens;
  atb_query.desc.shape.dims[1] = num_heads_;
  atb_query.desc.shape.dims[2] = head_dim;
  atb_query.deviceData = atb_k_cache.deviceData;
  atb_query.hostData = nullptr;
  atb_query.dataSize = static_cast<uint64_t>(num_tokens) *
                       static_cast<uint64_t>(num_heads_) *
                       static_cast<uint64_t>(head_dim) * sizeof(uint16_t);

  atb::VariantPack variant;
  variant.inTensors = {
      atb_query, atb_k_cache, atb_v_cache, atb_block_tables, atb_context_lens};
  variant.outTensors = {atb_query};
  atb::Operation* operation = single_;
  torch::Tensor mask;
  torch::Tensor host_q_lengths;
  if (query_width > 1) {
    operation = grouped_;
    mask = grouped_paged_attention_mask(key_cache, block_table, num_tokens);
    variant.inTensors.push_back(atb::at_tensor_to_atb_tensor(mask));
    variant.inTensors.push_back(atb_tiling_data);
    host_q_lengths = torch::full(
        {num_requests}, query_width, torch::dtype(/*dtype=*/torch::kInt32));
    variant.inTensors.push_back(atb::at_tensor_to_atb_tensor(host_q_lengths));
  } else {
    variant.inTensors.push_back(atb_tiling_data);
  }

  uint64_t workspace_size = 0;
  const atb::Status status =
      operation->Setup(variant, workspace_size, context_);
  CHECK_EQ(status, atb::NO_ERROR)
      << "Failed to setup custom paged attention operation for tiling";

  const auto tiling_buffer_info =
      atb::customize::GetHostTilingBufferFromCustomPagedAttentionOperation(
          operation);
  CHECK(tiling_buffer_info.tilingBuffer);
  CHECK_GT(tiling_buffer_info.tilingBufferSize, 0);
  if (query_width > 1) {
    std::span<uint32_t> words(
        reinterpret_cast<uint32_t*>(tiling_buffer_info.tilingBuffer),
        tiling_buffer_info.tilingBufferSize / sizeof(uint32_t));
    const bool request_count_matches =
        !words.empty() && words.front() == num_requests;
    if (!copy_to_device && !request_count_matches) {
      return std::nullopt;
    }
    const auto layout = parse_custom_paged_attention_tiling_layout(words);
    if (!layout ||
        !paged_attention_tiling_required_words(*layout, num_requests)) {
      CHECK(!copy_to_device) << "Invalid grouped paged attention tiling layout";
      return std::nullopt;
    }
    if (!copy_to_device) {
      PagedAttentionPlanDescriptor descriptor{workspace_size,
                                              {words.begin(), words.end()}};
      auto& normalized = descriptor.normalized_tiling_;
      normalized[layout->max_kv_seq_len_offset] = 0;
      for (auto i = layout->row_kv_seq_len_offset; i < layout->buffer_words;
           i += layout->row_stride_words) {
        normalized[i] = 0;
      }
      for (auto i = layout->request_mask_word_idx_; i < layout->buffer_words;
           i += layout->row_stride_words) {
        normalized[i] = 0;
      }
      return descriptor;
    }
    tiling_->layout_ = request_count_matches ? layout : std::nullopt;
    const int64_t capacity = words[layout->mask_capacity_word_idx_];
    for (int64_t request = 0; request < num_requests; ++request) {
      words[layout->request_mask_high_word_idx_ +
            request * layout->row_stride_words] = 0;
      words[layout->request_mask_word_idx_ +
            request * layout->row_stride_words] =
          capacity - host_kv_seq_lens[request];
    }
  } else {
    tiling_->layout_.reset();
  }

  const aclError acl_status =
      aclrtMemcpyAsync(tiling_->data_.data_ptr(),
                       tiling_->data_.numel() * sizeof(uint32_t),
                       tiling_buffer_info.tilingBuffer,
                       tiling_buffer_info.tilingBufferSize,
                       ACL_MEMCPY_HOST_TO_DEVICE,
                       c10_npu::getCurrentNPUStream().stream());
  CHECK_EQ(acl_status, ACL_SUCCESS) << "Failed to copy tiling buffer to device";
  return std::nullopt;
}

std::shared_ptr<PagedAttentionTiling> PagedAttentionPlan::clone_replay_tiling()
    const {
  if (!tiling_->layout_) {
    return nullptr;
  }
  auto tiling = std::make_shared<PagedAttentionTiling>(tiling_->data_.clone());
  tiling->layout_ = tiling_->layout_;
  return tiling;
}

void PagedAttentionTiling::update(const torch::Tensor& kv_seq_lens,
                                  int32_t max_kv_seq_len) {
  tilelang::decode_paged_attention_tiling_update(
      kv_seq_lens, data_, layout_.value(), max_kv_seq_len);
}

}  // namespace xllm::kernel::npu
