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

#include "layers/musa/flashinfer_planinfo.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/kernels/flashinfer_attention_metadata.h"
#include "core/platform/platform.h"
#include "kernels/musa/musa_tvmffi_stream.h"
#include "layers/cuda/flashinfer_workspace.h"

namespace xllm::layer::musa::flashinfer {

using ::xllm::kernel::musa::determine_attention_backend;
using ::xllm::kernel::musa::get_batch_decode_uri;
using ::xllm::kernel::musa::get_batch_prefill_uri;
using ::xllm::kernel::musa::get_cache_buffer;
using ::xllm::kernel::musa::get_function;
using ::xllm::kernel::musa::to_ffi_tensor;
using ::xllm::kernel::musa::TvmffiStreamGuard;
using ::xllm::layer::flashinfer::FlashinferWorkspace;

void update_prefill_plan_info(const AttentionMetadata& attn_meta,
                              torch::ScalarType query_dtype,
                              torch::ScalarType key_dtype,
                              torch::ScalarType output_dtype,
                              int32_t head_dim,
                              int32_t num_qo_heads,
                              int32_t num_kv_heads) {
  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->plan_info.size() > 0) {
    return;
  }

  plan_info->uri = get_batch_prefill_uri(
      determine_attention_backend(/*pos_encoding_mode=*/0,
                                  /*use_fp16_qk_reduction=*/false,
                                  /*use_custom_mask=*/false),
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
  const torch::Tensor float_workspace = workspace.get_float_workspace_buffer();
  TvmffiStreamGuard stream_guard(float_workspace.device());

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
      kv_cu_seq_lens_host.slice(/*dim=*/0, /*start=*/1) -
      kv_cu_seq_lens_host.slice(/*dim=*/0, /*start=*/0, /*end=*/-1);
  const int64_t total_num_rows = qo_indptr_host[-1].item<int64_t>();
  const int64_t batch_size = qo_indptr_host.size(/*dim=*/0) - 1;

  auto plan_func = get_function(plan_info->uri, /*func_name=*/"plan");
  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] prefill plan() uri=" << plan_info->uri
      << " layer_id=" << plan_info->layer_id
      << " sm90a=" << Platform::is_support_sm90a()
      << " enable_cuda_graph=" << attn_meta.enable_cuda_graph
      << " total_num_rows=" << total_num_rows << " batch_size=" << batch_size
      << " num_qo_heads=" << num_qo_heads << " num_kv_heads=" << num_kv_heads
      << " head_dim=" << head_dim;
  try {
    plan_info->plan_info =
        kernel::plan_flashinfer_prefill(plan_func,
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
  } catch (const std::exception& e) {
    LOG(FATAL) << "[FFI-TRACE] prefill plan() THREW: " << e.what()
               << " | uri=" << plan_info->uri
               << " layer_id=" << plan_info->layer_id;
  }
  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] prefill plan() OK, result.size="
      << plan_info->plan_info.size();
}

void update_chunked_prefill_plan_info(const AttentionMetadata& attn_meta,
                                      torch::ScalarType query_dtype,
                                      torch::ScalarType key_dtype,
                                      torch::ScalarType output_dtype,
                                      int32_t head_dim,
                                      int32_t num_qo_heads,
                                      int32_t num_kv_heads,
                                      int32_t block_size,
                                      int32_t sliding_window) {
  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->plan_info.size() > 0) {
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
  const torch::Tensor float_workspace = workspace.get_float_workspace_buffer();
  TvmffiStreamGuard stream_guard(float_workspace.device());

  VLOG(kGraphExecutorLogVerboseLevel)
      << "update_chunked_prefill_plan_info: layer_id=" << plan_info->layer_id
      << ", enable_cuda_graph=" << attn_meta.enable_cuda_graph;

  auto float_workspace_buffer = to_ffi_tensor(float_workspace);
  auto int_workspace_buffer =
      to_ffi_tensor(workspace.get_int_workspace_buffer());
  auto page_locked_int_workspace_buffer =
      to_ffi_tensor(workspace.get_page_locked_int_workspace_buffer());

  const int64_t batch_size = attn_meta.paged_kv_last_page_len.size(/*dim=*/0);
  const bool has_query_offsets =
      attn_meta.is_chunked_prefill() ||
      util::max_query_len(attn_meta.q_cu_seq_lens_host_) > 1;
  const torch::Tensor qo_indptr_host =
      has_query_offsets
          ? attn_meta.q_cu_seq_lens.cpu()
          : get_cache_buffer(batch_size + 1, /*device=*/torch::kCPU);

  const Fa3AttentionMetadata& fa3_metadata = attn_meta.fa3_metadata;
  torch::Tensor paged_kv_indptr_host =
      fa3_metadata.paged_kv_indptr_host.defined()
          ? fa3_metadata.paged_kv_indptr_host
          : attn_meta.paged_kv_indptr.cpu();
  torch::Tensor kv_len_arr_host = kernel::get_kv_len_arr_host(
      attn_meta.kv_seq_lens, attn_meta.kv_cu_seq_lens);

  const int64_t total_num_rows =
      has_query_offsets ? qo_indptr_host[-1].item<int64_t>() : batch_size;

  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] chunked_prefill plan() uri=" << plan_info->uri
      << " layer_id=" << plan_info->layer_id
      << " enable_cuda_graph=" << attn_meta.enable_cuda_graph
      << " total_num_rows=" << total_num_rows << " batch_size=" << batch_size
      << " block_size=" << block_size << " sliding_window=" << sliding_window;
  try {
    plan_info->plan_info = kernel::plan_flashinfer_prefill(
        get_function(plan_info->uri, /*func_name=*/"plan"),
        float_workspace_buffer,
        int_workspace_buffer,
        page_locked_int_workspace_buffer,
        to_ffi_tensor(qo_indptr_host),
        to_ffi_tensor(paged_kv_indptr_host),
        to_ffi_tensor(kv_len_arr_host),
        total_num_rows,
        num_qo_heads,
        num_kv_heads,
        block_size,
        attn_meta.enable_cuda_graph,
        head_dim,
        head_dim,
        /*causal=*/attn_meta.is_chunked_prefill() || attn_meta.is_causal,
        sliding_window,
        /*paged=*/true);
  } catch (const std::exception& e) {
    LOG(FATAL) << "[FFI-TRACE] chunked_prefill plan() THREW: " << e.what()
               << " | uri=" << plan_info->uri
               << " layer_id=" << plan_info->layer_id;
  }
  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] chunked_prefill plan() OK, result.size="
      << plan_info->plan_info.size();
}

void update_decode_plan_info(const AttentionMetadata& attn_meta,
                             torch::ScalarType query_dtype,
                             torch::ScalarType key_dtype,
                             torch::ScalarType output_dtype,
                             int32_t head_dim,
                             int32_t num_qo_heads,
                             int32_t num_kv_heads,
                             int32_t block_size,
                             int32_t sliding_window,
                             int32_t max_kv_blocks_per_seq) {
  const auto& plan_info = attn_meta.plan_info;
  CHECK(plan_info->layer_id != -1) << "Need to set layer_id to PlanInfo.";
  if (plan_info->plan_info.size() > 0) {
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
  const auto& float_workspace = workspace.get_float_workspace_buffer();
  TvmffiStreamGuard stream_guard(float_workspace.device());

  VLOG(kGraphExecutorLogVerboseLevel)
      << "update_decode_plan_info: layer_id=" << plan_info->layer_id
      << ", enable_cuda_graph=" << attn_meta.enable_cuda_graph;

  auto float_workspace_buffer = to_ffi_tensor(float_workspace);
  auto int_workspace_buffer =
      to_ffi_tensor(workspace.get_int_workspace_buffer());

  const int64_t batch_size = attn_meta.paged_kv_last_page_len.size(/*dim=*/0);
  torch::Tensor paged_kv_indptr_host;
  if (max_kv_blocks_per_seq > 0 && batch_size > 0) {
    paged_kv_indptr_host = torch::empty({batch_size + 1},
                                        torch::TensorOptions()
                                            .dtype(/*dtype=*/torch::kInt32)
                                            .device(/*device=*/torch::kCPU));
    auto* indptr = paged_kv_indptr_host.data_ptr<int32_t>();
    for (int64_t i = 0; i <= batch_size; ++i) {
      indptr[i] = static_cast<int32_t>(i * max_kv_blocks_per_seq);
    }
  } else {
    const auto& host_indptr = attn_meta.fa3_metadata.paged_kv_indptr_host;
    paged_kv_indptr_host =
        host_indptr.defined() ? host_indptr : attn_meta.paged_kv_indptr.cpu();
  }
  torch::Tensor empty_q_data =
      torch::empty(/*size=*/{0}, torch::TensorOptions().dtype(query_dtype));
  torch::Tensor empty_kv_data =
      torch::empty(/*size=*/{0}, torch::TensorOptions().dtype(key_dtype));

  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] decode plan() uri=" << plan_info->uri
      << " layer_id=" << plan_info->layer_id
      << " enable_cuda_graph=" << attn_meta.enable_cuda_graph
      << " batch_size=" << batch_size << " block_size=" << block_size
      << " sliding_window=" << sliding_window;
  try {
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
        to_ffi_tensor(empty_kv_data));
  } catch (const std::exception& e) {
    LOG(FATAL) << "[FFI-TRACE] decode plan() THREW: " << e.what()
               << " | uri=" << plan_info->uri
               << " layer_id=" << plan_info->layer_id;
  }
  VLOG(kGraphExecutorLogVerboseLevel)
      << "[FFI-TRACE] decode plan() OK, result.size="
      << plan_info->plan_info.size();
}

}  // namespace xllm::layer::musa::flashinfer
