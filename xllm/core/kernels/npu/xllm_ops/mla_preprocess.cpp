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

#include <torch/library.h>

#include <tuple>

#include "csrc/npu/aclnn/pytorch_npu_helper.hpp"
#include "xllm_ops_api.h"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kQOutDimCacheMode0 = 576;
constexpr int64_t kQOutDimOtherCacheMode = 512;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
construct_mla_preprocess_output_tensor(const torch::Tensor& input,
                                       const torch::Tensor& wuk,
                                       const torch::Tensor& kv_cache,
                                       const torch::Tensor& kv_cache_rope,
                                       int64_t cache_mode,
                                       int64_t q_rope_dim) {
  TORCH_CHECK(input.dim() >= 1,
              "input's dim num should be at least 1, actual ",
              input.dim(),
              ".");
  TORCH_CHECK(wuk.dim() >= 1,
              "wuk's dim num should be at least 1, actual ",
              wuk.dim(),
              ".");

  int64_t token_num = input.size(0);
  int64_t head_num = wuk.size(0);
  int64_t q_out_dim =
      (cache_mode == 0) ? kQOutDimCacheMode0 : kQOutDimOtherCacheMode;

  torch::Tensor q_out = at::empty({token_num, head_num, q_out_dim},
                                  kv_cache.options().dtype(kv_cache.dtype()));
  torch::Tensor kv_cache_out =
      at::empty(kv_cache.sizes(), kv_cache.options().dtype(kv_cache.dtype()));
  torch::Tensor q_rope_out = at::empty({token_num, head_num, q_rope_dim},
                                       input.options().dtype(input.dtype()));
  torch::Tensor kr_cache_out =
      at::empty(kv_cache_rope.sizes(), input.options().dtype(input.dtype()));
  return std::make_tuple(q_out, kv_cache_out, q_rope_out, kr_cache_out);
}

void check_mla_preprocess_shape_and_dtype(const torch::Tensor& input,
                                          const torch::Tensor& wuk,
                                          int64_t q_rope_dim,
                                          int64_t k_rope_dim,
                                          int64_t cache_mode,
                                          int64_t quant_mode,
                                          int64_t wdkv_split_count) {
  TORCH_CHECK(input.dtype() == at::kHalf || input.dtype() == at::kBFloat16,
              "input should be FLOAT16 or BFLOAT16.");
  TORCH_CHECK(wuk.dim() >= 1,
              "wuk's dim num should be at least 1, actual ",
              wuk.dim(),
              ".");
  TORCH_CHECK(q_rope_dim > 0,
              "q_rope_dim should be greater than 0, actual ",
              q_rope_dim,
              ".");
  TORCH_CHECK(k_rope_dim > 0,
              "k_rope_dim should be greater than 0, actual ",
              k_rope_dim,
              ".");
  TORCH_CHECK(cache_mode >= 0,
              "cache_mode should be non-negative, actual ",
              cache_mode,
              ".");
  TORCH_CHECK(quant_mode >= 0,
              "quant_mode should be non-negative, actual ",
              quant_mode,
              ".");
  TORCH_CHECK(wdkv_split_count > 0,
              "wdkv_split_count should be greater than 0, actual ",
              wdkv_split_count,
              ".");
}

}  // namespace

bool has_mla_preprocess_v2() {
  static const bool is_available =
      aclnn::detail::get_op_api_func_addr(
          "aclnnMlaPreprocessV2GetWorkspaceSize") != nullptr &&
      aclnn::detail::get_op_api_func_addr("aclnnMlaPreprocessV2") != nullptr;
  return is_available;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mla_preprocess(const torch::Tensor& input,
               const torch::Tensor& gamma0,
               const torch::Tensor& beta0,
               const torch::Tensor& quant_scale0,
               const torch::Tensor& quant_offset0,
               const torch::Tensor& wdqkv,
               const torch::Tensor& descale0,
               const torch::Tensor& bias0,
               const torch::Tensor& gamma1,
               const torch::Tensor& beta1,
               const torch::Tensor& quant_scale1,
               const torch::Tensor& quant_offset1,
               const torch::Tensor& wuq,
               const torch::Tensor& descale1,
               const torch::Tensor& bias1,
               const torch::Tensor& gamma2,
               const torch::Tensor& cos,
               const torch::Tensor& sin,
               const torch::Tensor& wuk,
               const torch::Tensor& kv_cache,
               const torch::Tensor& kv_cache_rope,
               const torch::Tensor& slot_mapping,
               const torch::Tensor& ctkv_scale,
               const torch::Tensor& q_nope_scale,
               int64_t wdq_dim,
               int64_t q_rope_dim,
               int64_t k_rope_dim,
               double epsilon,
               int64_t q_rotary_coeff,
               int64_t k_rotary_coeff,
               bool transepose_wdq,
               bool transepose_wuq,
               bool transepose_wuk,
               int64_t cache_mode,
               int64_t quant_mode,
               bool do_rms_norm,
               int64_t wdkv_split_count) {
  check_mla_preprocess_shape_and_dtype(input,
                                       wuk,
                                       q_rope_dim,
                                       k_rope_dim,
                                       cache_mode,
                                       quant_mode,
                                       wdkv_split_count);

  auto output_tensors = construct_mla_preprocess_output_tensor(
      input, wuk, kv_cache, kv_cache_rope, cache_mode, q_rope_dim);
  torch::Tensor q_out = std::get<0>(output_tensors);
  torch::Tensor kv_cache_out = std::get<1>(output_tensors);
  torch::Tensor q_rope_out = std::get<2>(output_tensors);
  torch::Tensor kr_cache_out = std::get<3>(output_tensors);

  EXEC_NPU_CMD(aclnnMlaPreprocess,
               input,
               gamma0,
               beta0,
               quant_scale0,
               quant_offset0,
               wdqkv,
               descale0,
               bias0,
               gamma1,
               beta1,
               quant_scale1,
               quant_offset1,
               wuq,
               descale1,
               bias1,
               gamma2,
               cos,
               sin,
               wuk,
               kv_cache,
               kv_cache_rope,
               slot_mapping,
               ctkv_scale,
               q_nope_scale,
               wdq_dim,
               q_rope_dim,
               k_rope_dim,
               epsilon,
               q_rotary_coeff,
               k_rotary_coeff,
               transepose_wdq,
               transepose_wuq,
               transepose_wuk,
               cache_mode,
               quant_mode,
               do_rms_norm,
               wdkv_split_count,
               q_out,
               kv_cache_out,
               q_rope_out,
               kr_cache_out);

  return std::make_tuple(q_out, kv_cache_out, q_rope_out, kr_cache_out);
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
mla_preprocess_v2(const torch::Tensor& input,
                  const torch::Tensor& gamma0,
                  const torch::Tensor& beta0,
                  const torch::Tensor& quant_scale0,
                  const torch::Tensor& quant_offset0,
                  const torch::Tensor& wdqkv,
                  const torch::Tensor& descale0,
                  const torch::Tensor& bias0,
                  const torch::Tensor& gamma1,
                  const torch::Tensor& beta1,
                  const torch::Tensor& quant_scale1,
                  const torch::Tensor& quant_offset1,
                  const torch::Tensor& wuq,
                  const torch::Tensor& descale1,
                  const torch::Tensor& bias1,
                  const torch::Tensor& gamma2,
                  const torch::Tensor& cos,
                  const torch::Tensor& sin,
                  const torch::Tensor& wuk,
                  torch::Tensor& kv_cache,
                  torch::Tensor& kv_cache_rope,
                  const torch::Tensor& slot_mapping,
                  const torch::Tensor& ctkv_scale,
                  const torch::Tensor& q_nope_scale,
                  int64_t wdq_dim,
                  int64_t q_rope_dim,
                  int64_t k_rope_dim,
                  double epsilon,
                  int64_t q_rotary_coeff,
                  int64_t k_rotary_coeff,
                  bool transpose_wdq,
                  bool transpose_wuq,
                  bool transpose_wuk,
                  int64_t cache_mode,
                  int64_t quant_mode,
                  bool do_rms_norm,
                  int64_t wdkv_split_count,
                  bool q_down_out_flag) {
  CHECK_GE(input.dim(), 1);
  CHECK_GE(wuk.dim(), 1);
  CHECK_GT(q_rope_dim, 0);
  CHECK_GT(k_rope_dim, 0);
  CHECK_GT(wdq_dim, 0);

  const int64_t token_num = input.size(0);
  const int64_t head_num = wuk.size(0);
  torch::Tensor q_out = torch::empty(
      {token_num, head_num, kQOutDimOtherCacheMode}, kv_cache.options());
  torch::Tensor q_rope_out =
      torch::empty({token_num, head_num, q_rope_dim}, input.options());
  torch::Tensor q_down_out =
      torch::empty({token_num, gamma1.numel()}, input.options());

  EXEC_NPU_CMD(aclnnMlaPreprocessV2,
               input,
               gamma0,
               beta0,
               quant_scale0,
               quant_offset0,
               wdqkv,
               descale0,
               bias0,
               gamma1,
               beta1,
               quant_scale1,
               quant_offset1,
               wuq,
               descale1,
               bias1,
               gamma2,
               cos,
               sin,
               wuk,
               kv_cache,
               kv_cache_rope,
               slot_mapping,
               ctkv_scale,
               q_nope_scale,
               wdq_dim,
               q_rope_dim,
               k_rope_dim,
               epsilon,
               q_rotary_coeff,
               k_rotary_coeff,
               transpose_wdq,
               transpose_wuq,
               transpose_wuk,
               cache_mode,
               quant_mode,
               do_rms_norm,
               wdkv_split_count,
               q_down_out_flag,
               q_out,
               kv_cache,
               q_rope_out,
               kv_cache_rope,
               q_down_out);

  return std::make_tuple(
      q_out, kv_cache, q_rope_out, kv_cache_rope, q_down_out);
}

}  // namespace xllm::kernel::npu
