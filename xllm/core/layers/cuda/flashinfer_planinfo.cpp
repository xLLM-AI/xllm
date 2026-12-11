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

#include "flashinfer_planinfo.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/kernels/flashinfer_attention_metadata.h"
#include "core/util/utils.h"
#include "flashinfer_workspace.h"
#include "kernels/cuda/utils.h"

using namespace xllm::kernel::cuda;

namespace xllm::layer::flashinfer {

void update_prefill_plan_info(const AttentionMetadata& attn_meta,
                              const std::string& backend,
                              c10::ScalarType query_dtype,
                              c10::ScalarType key_dtype,
                              c10::ScalarType output_dtype,
                              int32_t head_dim,
                              int32_t num_qo_heads,
                              int32_t num_kv_heads) {
  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->layer_id != 0) {
    return;
  }

  plan_info->uri = get_batch_prefill_uri(backend,
                                         query_dtype,
                                         key_dtype,
                                         output_dtype,
                                         attn_meta.q_cu_seq_lens.scalar_type(),
                                         head_dim,
                                         head_dim,
                                         /*pos_encoding_mode=*/0,
                                         /*use_sliding_window=*/false,
                                         /*use_logits_soft_cap=*/false,
                                         /*use_fp16_qk_reduction=*/false);

  auto& workspace = FlashinferWorkspace::get_instance();
  const auto float_workspace = workspace.get_float_workspace_buffer();
  bind_tvmffi_stream_to_current_torch_stream(float_workspace.device());

  VLOG(kGraphExecutorLogVerboseLevel)
      << "update_prefill_plan_info: layer_id=" << plan_info->layer_id
      << ", enable_cuda_graph=" << attn_meta.enable_cuda_graph;

  auto float_workspace_buffer = to_ffi_tensor(float_workspace);
  auto int_workspace_buffer =
      to_ffi_tensor(workspace.get_int_workspace_buffer());
  auto page_locked_int_workspace_buffer =
      to_ffi_tensor(workspace.get_page_locked_int_workspace_buffer());

  torch::Tensor qo_indptr_host = attn_meta.q_cu_seq_lens.cpu();
  torch::Tensor kv_cu_seq_lens_host = attn_meta.kv_cu_seq_lens.cpu();
  torch::Tensor kv_len_arr_host =
      kv_cu_seq_lens_host.slice(0, 1) - kv_cu_seq_lens_host.slice(0, 0, -1);
  const int64_t total_num_rows = qo_indptr_host[-1].item<int64_t>();

  plan_info->plan_info = kernel::plan_flashinfer_prefill(
      get_function(plan_info->uri, /*func_name=*/"plan"),
      float_workspace_buffer,
      int_workspace_buffer,
      page_locked_int_workspace_buffer,
      to_ffi_tensor(qo_indptr_host),
      to_ffi_tensor(kv_cu_seq_lens_host),
      to_ffi_tensor(kv_len_arr_host),
      total_num_rows,
      num_qo_heads,
      num_kv_heads,
      /*page_size=*/1,
      attn_meta.enable_cuda_graph,
      head_dim,
      head_dim,
      /*causal=*/true,
      /*sliding_window=*/0,
      /*paged=*/false);
}

void update_chunked_prefill_plan_info(const AttentionMetadata& attn_meta,
                                      c10::ScalarType query_dtype,
                                      c10::ScalarType key_dtype,
                                      c10::ScalarType output_dtype,
                                      int32_t head_dim,
                                      int32_t num_qo_heads,
                                      int32_t num_kv_heads,
                                      int32_t block_size,
                                      int32_t sliding_window) {
  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->layer_id != 0) {
    return;
  }

  plan_info->uri =
      get_batch_prefill_uri(/*backend=*/"fa2",
                            query_dtype,
                            key_dtype,
                            output_dtype,
                            attn_meta.paged_kv_indptr.scalar_type(),
                            head_dim,
                            head_dim,
                            /*pos_encoding_mode=*/0,
                            /*use_sliding_window=*/false,
                            /*use_logits_soft_cap=*/false,
                            /*use_fp16_qk_reduction=*/false);

  auto& workspace = FlashinferWorkspace::get_instance();
  const auto float_workspace = workspace.get_float_workspace_buffer();
  bind_tvmffi_stream_to_current_torch_stream(float_workspace.device());

  VLOG(kGraphExecutorLogVerboseLevel)
      << "update_chunked_prefill_plan_info: layer_id=" << plan_info->layer_id
      << ", enable_cuda_graph=" << attn_meta.enable_cuda_graph;

  auto float_workspace_buffer = to_ffi_tensor(float_workspace);
  auto int_workspace_buffer =
      to_ffi_tensor(workspace.get_int_workspace_buffer());
  auto page_locked_int_workspace_buffer =
      to_ffi_tensor(workspace.get_page_locked_int_workspace_buffer());

  const bool has_query_offsets =
      attn_meta.is_chunked_prefill() ||
      util::max_query_len(attn_meta.q_cu_seq_lens_host_) > 1;
  const bool causal = attn_meta.is_chunked_prefill() ||
                      (has_query_offsets && attn_meta.is_causal);
  const int64_t batch_size = attn_meta.paged_kv_last_page_len.size(/*dim=*/0);
  torch::Tensor qo_indptr_host;
  if (has_query_offsets) {
    qo_indptr_host = attn_meta.q_cu_seq_lens.cpu();
  } else {
    qo_indptr_host = get_cache_buffer(batch_size + 1, /*device=*/torch::kCPU);
  }

  torch::Tensor paged_kv_indptr_host = attn_meta.paged_kv_indptr.cpu();
  torch::Tensor kv_len_arr_host = kernel::get_kv_len_arr_host(
      attn_meta.kv_seq_lens, attn_meta.kv_cu_seq_lens);

  const int64_t num_query_tokens =
      has_query_offsets ? qo_indptr_host[-1].item<int64_t>() : batch_size;

  plan_info->plan_info = kernel::plan_flashinfer_prefill(
      get_function(plan_info->uri, /*func_name=*/"plan"),
      float_workspace_buffer,
      int_workspace_buffer,
      page_locked_int_workspace_buffer,
      to_ffi_tensor(qo_indptr_host),
      to_ffi_tensor(paged_kv_indptr_host),
      to_ffi_tensor(kv_len_arr_host),
      num_query_tokens,
      num_qo_heads,
      num_kv_heads,
      block_size,
      attn_meta.enable_cuda_graph,
      head_dim,
      head_dim,
      causal,
      sliding_window,
      /*paged=*/true);
}

void update_decode_plan_info(const AttentionMetadata& attn_meta,
                             c10::ScalarType query_dtype,
                             c10::ScalarType key_dtype,
                             c10::ScalarType output_dtype,
                             int32_t head_dim,
                             int32_t num_qo_heads,
                             int32_t num_kv_heads,
                             int32_t block_size,
                             int32_t sliding_window,
                             bool use_tensor_core) {
  if (use_tensor_core ||
      util::max_query_len(attn_meta.q_cu_seq_lens_host_) > 1) {
    update_chunked_prefill_plan_info(attn_meta,
                                     query_dtype,
                                     key_dtype,
                                     output_dtype,
                                     head_dim,
                                     num_qo_heads,
                                     num_kv_heads,
                                     block_size,
                                     sliding_window);
    return;
  }

  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->layer_id != 0) {
    return;
  }

  plan_info->uri = get_batch_decode_uri(query_dtype,
                                        key_dtype,
                                        output_dtype,
                                        attn_meta.paged_kv_indptr.scalar_type(),
                                        head_dim,
                                        head_dim,
                                        /*pos_encoding_mode=*/0,
                                        /*use_sliding_window=*/false,
                                        /*use_logits_soft_cap=*/false);

  auto& workspace = FlashinferWorkspace::get_instance();
  const auto float_workspace = workspace.get_float_workspace_buffer();
  bind_tvmffi_stream_to_current_torch_stream(float_workspace.device());

  VLOG(kGraphExecutorLogVerboseLevel)
      << "update_decode_plan_info: layer_id=" << plan_info->layer_id
      << ", enable_cuda_graph=" << attn_meta.enable_cuda_graph;

  auto float_workspace_buffer = to_ffi_tensor(float_workspace);
  auto int_workspace_buffer =
      to_ffi_tensor(workspace.get_int_workspace_buffer());
  auto page_locked_int_workspace_buffer =
      to_ffi_tensor(workspace.get_page_locked_int_workspace_buffer());

  torch::Tensor paged_kv_indptr_host = attn_meta.paged_kv_indptr.cpu();
  torch::Tensor empty_q_data =
      torch::empty(/*size=*/{0}, torch::TensorOptions().dtype(query_dtype));
  torch::Tensor empty_kv_data =
      torch::empty(/*size=*/{0}, torch::TensorOptions().dtype(key_dtype));

  plan_info->plan_info = kernel::build_flashinfer_decode_metadata(
      get_function(plan_info->uri, /*func_name=*/"plan"),
      float_workspace_buffer,
      int_workspace_buffer,
      to_ffi_tensor(paged_kv_indptr_host),
      num_qo_heads,
      num_kv_heads,
      block_size,
      attn_meta.enable_cuda_graph,
      head_dim,
      head_dim,
      sliding_window,
      to_ffi_tensor(empty_q_data),
      to_ffi_tensor(empty_kv_data),
      &page_locked_int_workspace_buffer);
}

}  // namespace xllm::layer::flashinfer
