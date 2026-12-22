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

#pragma once

#include <glog/logging.h>
#include <torch/types.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <optional>
#include <utility>

#include "core/platform/platform.h"

namespace xllm::kernel {

inline torch::Tensor get_kv_len_arr_host(const torch::Tensor& kv_seq_lens,
                                         const torch::Tensor& kv_cu_seq_lens) {
  if (kv_seq_lens.defined()) {
    return kv_seq_lens.cpu();
  }
  CHECK(kv_cu_seq_lens.defined())
      << "kv_seq_lens or kv_cu_seq_lens must be defined.";
  const auto kv_cu_seq_lens_host = kv_cu_seq_lens.cpu();
  return kv_cu_seq_lens_host.slice(/*dim=*/0, /*start=*/1) -
         kv_cu_seq_lens_host.slice(/*dim=*/0, /*start=*/0, /*end=*/-1);
}

inline tvm::ffi::Array<int64_t> copy_flashinfer_plan(
    tvm::ffi::Any&& packed_result) {
  const auto plan_info =
      std::move(packed_result).cast<tvm::ffi::Array<int64_t>>();
  return tvm::ffi::Array<int64_t>(plan_info.begin(), plan_info.end());
}

inline tvm::ffi::Array<int64_t> plan_flashinfer_prefill(
    const tvm::ffi::Function& build_attention_metadata,
    const tvm::ffi::Tensor& float_workspace,
    const tvm::ffi::Tensor& int_workspace,
    const tvm::ffi::Tensor& page_locked_int_workspace,
    const tvm::ffi::Tensor& qo_indptr,
    const tvm::ffi::Tensor& kv_lengths,
    int64_t num_query_tokens,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    bool enable_cuda_graph,
    int32_t head_dim,
    bool causal,
    int32_t sliding_window,
    bool paged,
    const std::optional<tvm::ffi::Tensor>& kv_indptr = std::nullopt) {
  const auto& kv_offsets = kv_indptr ? *kv_indptr : qo_indptr;
  const auto run_plan = [&](auto... split_options) {
    return copy_flashinfer_plan(
        build_attention_metadata(float_workspace,
                                 int_workspace,
                                 page_locked_int_workspace,
                                 qo_indptr,
                                 kv_offsets,
                                 kv_lengths,
                                 num_query_tokens,
                                 kv_offsets.size(/*idx=*/0) - 1,
                                 num_qo_heads,
                                 num_kv_heads,
                                 page_size,
                                 enable_cuda_graph,
                                 head_dim,
                                 head_dim,
                                 causal,
                                 /*window_left=*/sliding_window - 1,
                                 split_options...));
  };
  if (!paged && Platform::is_support_sm90a()) {
    return run_plan();
  }
  return run_plan(/*fixed_split_size=*/-1,
                  /*disable_split_kv=*/false,
                  /*num_colocated_ctas=*/0);
}

inline tvm::ffi::Array<int64_t> build_flashinfer_decode_metadata(
    const tvm::ffi::Function& build_attention_metadata,
    const tvm::ffi::Tensor& float_workspace,
    const tvm::ffi::Tensor& int_workspace,
    const tvm::ffi::Tensor& kv_indptr,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    bool enable_cuda_graph,
    int32_t head_dim,
    int32_t sliding_window,
    const tvm::ffi::Tensor& empty_q,
    const tvm::ffi::Tensor& empty_kv,
    const tvm::ffi::Tensor* page_locked_int_workspace = nullptr) {
  const auto run_plan = [&](const auto&... pinned_workspace) {
    return copy_flashinfer_plan(
        build_attention_metadata(float_workspace,
                                 int_workspace,
                                 pinned_workspace...,
                                 kv_indptr,
                                 kv_indptr.size(/*idx=*/0) - 1,
                                 num_qo_heads,
                                 num_kv_heads,
                                 page_size,
                                 enable_cuda_graph,
                                 /*window_left=*/sliding_window - 1,
                                 /*logits_soft_cap=*/0.0,
                                 head_dim,
                                 head_dim,
                                 empty_q,
                                 empty_kv));
  };
  return page_locked_int_workspace ? run_plan(*page_locked_int_workspace)
                                   : run_plan();
}

}  // namespace xllm::kernel
