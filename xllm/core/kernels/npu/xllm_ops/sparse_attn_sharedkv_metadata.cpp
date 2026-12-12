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

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "xllm_ops_api.h"

namespace xllm::kernel::npu {

at::Tensor sparse_attn_sharedkv_metadata(
    int64_t num_heads_q,
    const at::Tensor& cu_seqlens_q,
    const c10::optional<at::Tensor>& cu_seqlens_ori_kv,
    const at::Tensor& seqused_kv,
    int64_t sliding_window,
    int64_t cmp_ratio,
    int64_t cmp_topk) {
  const auto output_device = seqused_kv.device();
  const auto options =
      torch::dtype(/*dtype=*/torch::kInt32).device(output_device);
  const auto empty = torch::empty(/*size=*/{0}, options);
  auto output = torch::zeros({kDsaMetadataBufferElements}, options);
  const auto& cu_seqlens_ori_kv_val =
      cu_seqlens_ori_kv ? *cu_seqlens_ori_kv : empty;

  char tnd[] = "TND";
  char pa_nd[] = "PA_ND";

  const int64_t num_heads_kv = 1;
  const int64_t head_dim = 512;
  const int64_t batch_size = std::max<int64_t>(seqused_kv.numel(), /*b=*/1);
  const int64_t max_seqlen_kv = 0;
  const int64_t window_left = sliding_window - 1;
  const int64_t ori_topk = 0;
  const bool has_ori_kv = true;
  const bool has_cmp_kv = cmp_ratio > 1;
  constexpr int64_t max_query_len = 0;
  constexpr int64_t ori_mask_mode = 4;
  constexpr int64_t cmp_mask_mode = 3;
  constexpr int64_t window_right = 0;
  EXEC_NPU_CMD(aclnnXllmKernelSparseAttnSharedkvMetadata,
               cu_seqlens_q,
               cu_seqlens_ori_kv_val,
               /*cu_seqlens_cmp_kv=*/empty,
               /*seqused_q=*/empty,
               seqused_kv,
               num_heads_q,
               num_heads_kv,
               head_dim,
               batch_size,
               max_query_len,
               max_seqlen_kv,
               ori_topk,
               cmp_topk,
               cmp_ratio,
               ori_mask_mode,
               cmp_mask_mode,
               window_left,
               window_right,
               tnd,
               pa_nd,
               has_ori_kv,
               has_cmp_kv,
               output);

  return output;
}

}  // namespace xllm::kernel::npu
