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
#include <customize/customize_op_params.h>
#include <glog/logging.h>

#include "csrc/npu/atb_adapter/atb_common.h"

namespace atb {

namespace {

// Helper function to create PagedAttentionParam with common settings
static atb::infer::PagedAttentionParam createPagedAttentionParam(
    int64_t num_heads,
    int64_t num_kv_heads,
    double scale_value) {
  atb::infer::PagedAttentionParam pagedparam;
  pagedparam.headNum = num_heads;
  pagedparam.qkScale = scale_value;
  pagedparam.kvHeadNum = num_kv_heads;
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

uint64_t getChunkedPagedAttentionHash(
    const atb::infer::PagedAttentionParam& pagedparam,
    const at::Tensor& query,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    const at::Tensor& mask,
    const at::Tensor& q_lens,
    const at::Tensor& out) {
  g_hash_offset = 0;
  HashOpParam<atb::infer::PagedAttentionParam>{}(pagedparam);
  add_param_to_buf("chunked_paged_attention");
  auto add_tensor_shape = [](const char* name, const at::Tensor& tensor) {
    add_param_to_buf(name);
    const int64_t dim = tensor.dim();
    add_param_to_buf(dim);
    for (int64_t i = 0; i < dim; ++i) {
      const int64_t size = tensor.size(i);
      add_param_to_buf(size);
    }
    const int64_t dtype = static_cast<int64_t>(tensor.scalar_type());
    add_param_to_buf(dtype);
  };
  add_tensor_shape("query", query);
  add_tensor_shape("block_table", block_table);
  add_tensor_shape("context_lens", context_lens);
  add_tensor_shape("mask", mask);
  add_tensor_shape("q_lens", q_lens);
  add_tensor_shape("out", out);
  return calc_hash_id();
}

atb::Operation* getChunkedPagedAttentionOperation(
    const atb::infer::PagedAttentionParam& pagedparam,
    const at::Tensor& query,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    const at::Tensor& mask,
    const at::Tensor& q_lens,
    const at::Tensor& out) {
  const auto is_capturing =
      static_cast<int>(c10_npu::currentStreamCaptureStatusMayInitCtx());
  if (is_capturing) {
    return create_atb_operation(pagedparam, "PagedAttentionOperation");
  }

  OpParamCache<atb::infer::PagedAttentionParam>& pagedAttentionParamCache =
      OpParamCache<atb::infer::PagedAttentionParam>::getInstance();
  const uint64_t hash_id = getChunkedPagedAttentionHash(
      pagedparam, query, block_table, context_lens, mask, q_lens, out);
  atb::Operation* op = pagedAttentionParamCache.get_operation(hash_id);
  if (op == nullptr) {
    op = create_atb_operation(pagedparam, "PagedAttentionOperation");
    pagedAttentionParamCache.save_operation(hash_id, op);
  }
  return op;
}

}  // namespace

void npu_paged_attention(const at::Tensor& query,
                         const at::Tensor& key_cache,
                         const at::Tensor& value_cache,
                         int64_t num_kv_heads,
                         int64_t num_heads,
                         double scale_value,
                         const at::Tensor& block_table,
                         const at::Tensor& context_lens,
                         at::Tensor& out) {
  const c10::OptionalDeviceGuard device_guard(device_of(query));
  OpParamCache<atb::infer::PagedAttentionParam>& pagedAttentionParamCache =
      OpParamCache<atb::infer::PagedAttentionParam>::getInstance();
  atb::infer::PagedAttentionParam pagedparam =
      createPagedAttentionParam(num_heads, num_kv_heads, scale_value);

  ParamSetter paramsetter;
  paramsetter.Input(query, true)
      .Input(key_cache)
      .Input(value_cache)
      .Input(block_table, true)
      .Input(context_lens, true)
      .Output(out);
  auto opPaged = pagedAttentionParamCache.get_operation(
      pagedparam, "PagedAttentionOperation");
  run_atb_cmd(opPaged, paramsetter, "PagedAttentionOperation");

  return;
}

void npu_chunked_paged_attention(const at::Tensor& query,
                                 const at::Tensor& key_cache,
                                 const at::Tensor& value_cache,
                                 int64_t num_kv_heads,
                                 int64_t num_heads,
                                 double scale_value,
                                 const at::Tensor& block_table,
                                 const at::Tensor& context_lens,
                                 const at::Tensor& mask,
                                 const at::Tensor& q_lens,
                                 at::Tensor& out) {
  const c10::OptionalDeviceGuard device_guard(device_of(query));
  atb::infer::PagedAttentionParam pagedparam =
      createPagedAttentionParam(num_heads, num_kv_heads, scale_value);
  pagedparam.maskType = atb::infer::PagedAttentionParam::MASK_TYPE_SPEC;
  pagedparam.calcType = atb::infer::PagedAttentionParam::CALC_TYPE_SPEC;

  ParamSetter paramsetter;
  paramsetter.Input(query, true)
      .Input(key_cache)
      .Input(value_cache)
      .Input(block_table, true)
      .Input(context_lens, true)
      .Input(mask)
      .Input(q_lens, true)
      .Output(out);
  auto opPaged = getChunkedPagedAttentionOperation(
      pagedparam, query, block_table, context_lens, mask, q_lens, out);
  run_atb_cmd(opPaged, paramsetter, "PagedAttentionOperation");
}

void npu_custom_paged_attention(const at::Tensor& query,
                                const at::Tensor& key_cache,
                                const at::Tensor& value_cache,
                                int64_t num_kv_heads,
                                int64_t num_heads,
                                double scale_value,
                                const at::Tensor& block_table,
                                const at::Tensor& context_lens,
                                const at::Tensor& tiling_data,
                                at::Tensor& out) {
  const c10::OptionalDeviceGuard device_guard(device_of(query));
  OpParamCache<atb::customize::CustomPagedAttentionParam>&
      customPagedAttentionParamCache = OpParamCache<
          atb::customize::CustomPagedAttentionParam>::getInstance();

  // Create base PagedAttentionParam and then convert to
  // CustomPagedAttentionParam
  atb::infer::PagedAttentionParam pagedparam =
      createPagedAttentionParam(num_heads, num_kv_heads, scale_value);
  atb::customize::CustomPagedAttentionParam customPagedParam(pagedparam);

  ParamSetter paramsetter;
  paramsetter.Input(query, true)
      .Input(key_cache)
      .Input(value_cache)
      .Input(block_table, true)
      .Input(context_lens, true)
      .Input(tiling_data, true)  // tiling_data for ACL graph execution
      .Output(out);
  auto opCustomPaged = customPagedAttentionParamCache.get_operation(
      customPagedParam, "CustomPagedAttentionOperation");
  run_atb_cmd(opCustomPaged, paramsetter, "CustomPagedAttentionOperation");

  return;
}

}  // namespace atb
