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

#include <glog/logging.h>

#include <optional>
#include <string>

#include "core/common/global_flags.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

void batch_prefill(const std::string& uri,
                   ffi::Array<int64_t> plan_info,
                   torch::Tensor float_workspace_buffer,
                   torch::Tensor int_workspace_buffer,
                   torch::Tensor query,
                   torch::Tensor key,
                   torch::Tensor value,
                   torch::Tensor q_cu_seq_lens,
                   torch::Tensor kv_cu_seq_lens,
                   int64_t sliding_window,
                   double sm_scale,
                   torch::Tensor output,
                   std::optional<torch::Tensor>& output_lse) {
  std::string backend =
      determine_attention_backend(/*pos_encoding_mode=*/0,
                                  /*use_fp16_qk_reduction=*/false,
                                  /*use_custom_mask=*/false);

  if (backend == "fa2") {
    TvmffiStreamGuard stream_guard(query.device());
    get_function(uri, "ragged_run")(
        to_ffi_tensor(float_workspace_buffer),
        to_ffi_tensor(int_workspace_buffer),
        plan_info,
        to_ffi_tensor(query),
        to_ffi_tensor(key),
        to_ffi_tensor(value),
        to_ffi_tensor(q_cu_seq_lens),
        to_ffi_tensor(kv_cu_seq_lens),
        to_ffi_tensor(output),
        output_lse.has_value() ? to_ffi_tensor(output_lse.value())
                               : ffi::Optional<ffi::Tensor>(),
        /*mask_mode_code=*/1,
        /*kv_layout_code=*/0,
        sliding_window - 1,
        support_pdl(),
        /*maybe_custom_mask=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_mask_indptr=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_alibi_slopes=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_prefix_len_ptr=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_token_pos_in_items_ptr=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_max_item_len_ptr=*/ffi::Optional<ffi::Tensor>(),
        /*logits_soft_cap=*/0.0,
        sm_scale,
        /*rope_rcp_scale=*/1.0,
        /*rope_rcp_theta=*/1.0 / 10000.0,
        /*token_pos_in_items_len=*/0);
  } else if (backend == "fa3") {
    auto [scale_v_tensor, scale_v_scalar] = split_scale_param(torch::Tensor());

    TvmffiStreamGuard stream_guard(query.device());
    get_function(uri, "ragged_run")(
        to_ffi_tensor(float_workspace_buffer),
        to_ffi_tensor(int_workspace_buffer),
        plan_info,
        to_ffi_tensor(query),
        to_ffi_tensor(key),
        to_ffi_tensor(value),
        to_ffi_tensor(q_cu_seq_lens),
        to_ffi_tensor(kv_cu_seq_lens),
        to_ffi_tensor(output),
        output_lse.has_value() ? to_ffi_tensor(output_lse.value())
                               : ffi::Optional<ffi::Tensor>(),
        /*mask_mode_code=*/1,
        /*kv_layout_code=*/0,
        sliding_window - 1,
        support_pdl(),
        /*maybe_prefix_len_ptr=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_token_pos_in_items_ptr=*/ffi::Optional<ffi::Tensor>(),
        /*maybe_max_item_len_ptr=*/ffi::Optional<ffi::Tensor>(),
        scale_v_tensor.defined() ? to_ffi_tensor(scale_v_tensor)
                                 : ffi::Optional<ffi::Tensor>(),
        /*logits_soft_cap=*/0.0,
        sm_scale,
        scale_v_scalar,
        /*token_pos_in_items_len=*/0);
  }
}

void batch_chunked_prefill(const std::string& uri,
                           ffi::Array<int64_t> plan_info,
                           torch::Tensor float_workspace_buffer,
                           torch::Tensor int_workspace_buffer,
                           torch::Tensor query,
                           torch::Tensor k_cache,
                           torch::Tensor v_cache,
                           torch::Tensor paged_kv_indptr,
                           torch::Tensor paged_kv_indices,
                           torch::Tensor paged_kv_last_page_len,
                           int64_t sliding_window,
                           double sm_scale,
                           torch::Tensor output,
                           std::optional<torch::Tensor>& output_lse,
                           std::optional<torch::Tensor> qo_indptr,
                           const torch::Tensor& paged_kv_indptr_host,
                           const torch::Tensor& paged_kv_indices_host,
                           const torch::Tensor& paged_kv_last_page_len_host,
                           bool causal) {
  VLOG(kGraphExecutorLogVerboseLevel) << "plan_info: " << plan_info;

  // The mate FlashInfer FFI in this build requires CPU (kDLCPU) paged_kv
  // tensors for the host-side page-table build (PagedKvToPageTable). Prefer the
  // pre-staged host mirrors; fall back to a lazy D2H copy for callers that do
  // not populate them.
  const torch::Tensor paged_kv_indptr_ffi =
      paged_kv_indptr_host.defined() ? paged_kv_indptr_host
                                     : paged_kv_indptr.to(torch::kCPU);
  const torch::Tensor paged_kv_indices_ffi =
      paged_kv_indices_host.defined() ? paged_kv_indices_host
                                      : paged_kv_indices.to(torch::kCPU);
  const torch::Tensor paged_kv_last_page_len_ffi =
      paged_kv_last_page_len_host.defined()
          ? paged_kv_last_page_len_host
          : paged_kv_last_page_len.to(torch::kCPU);

  torch::Tensor qo_indptr_to_use;
  if (qo_indptr.has_value() && qo_indptr->defined()) {
    qo_indptr_to_use = qo_indptr.value();
    VLOG(kGraphExecutorLogVerboseLevel)
        << "use provided qo_indptr in CUDA graph execution";
  } else {
    const int64_t batch_size = paged_kv_last_page_len.size(0);
    torch::Tensor qo_indptr_host =
        get_cache_buffer(static_cast<int32_t>(batch_size + 1), torch::kCPU);
    qo_indptr_to_use = qo_indptr_host.to(torch::kCUDA);
  }

  TvmffiStreamGuard stream_guard(query.device());
  get_function(uri, "paged_run")(
      to_ffi_tensor(float_workspace_buffer),
      to_ffi_tensor(int_workspace_buffer),
      plan_info,
      to_ffi_tensor(query),
      to_ffi_tensor(k_cache),
      to_ffi_tensor(v_cache),
      to_ffi_tensor(qo_indptr_to_use),
      to_ffi_tensor(paged_kv_indptr_ffi),
      to_ffi_tensor(paged_kv_indices_ffi),
      to_ffi_tensor(paged_kv_last_page_len_ffi),
      to_ffi_tensor(output),
      output_lse.has_value() ? to_ffi_tensor(output_lse.value())
                             : ffi::Optional<ffi::Tensor>(),
      /*mask_mode_code=*/causal ? 1 : 0,
      /*kv_layout_code=*/0,
      sliding_window - 1,
      support_pdl(),
      /*maybe_custom_mask=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_mask_indptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_alibi_slopes=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_prefix_len_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_token_pos_in_items_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_max_item_len_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*logits_soft_cap=*/0.0,
      sm_scale,
      /*rope_rcp_scale=*/1.0,
      /*rope_rcp_theta=*/1.0 / 10000.0,
      /*token_pos_in_items_len=*/0);
}

}  // namespace xllm::kernel::musa
