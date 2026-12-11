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

#include <cstdint>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "xllm_ops_api.h"

namespace xllm::kernel::npu {

at::Tensor quant_lightning_indexer_metadata(
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    int64_t sparse_count,
    int64_t cmp_ratio) {
  auto output = torch::zeros(
      {kDsaMetadataBufferElements},
      actual_seq_lengths_query.options().dtype(/*dtype=*/torch::kInt32));
  char tnd[] = "TND";
  char pa_bsnd[] = "PA_BSND";

  constexpr int64_t quant_mode = 0;
  constexpr int64_t max_seq_len = 0;
  constexpr int64_t sparse_mode = 3;
  constexpr int64_t unbounded = INT64_MAX;
  const int64_t num_requests = actual_seq_lengths_key.numel();
  EXEC_NPU_CMD(aclnnXllmKernelQuantLightningIndexerMetadata,
               actual_seq_lengths_query,
               actual_seq_lengths_key,
               num_heads_q,
               num_heads_k,
               head_dim,
               quant_mode,
               quant_mode,
               num_requests,
               max_seq_len,
               max_seq_len,
               tnd,
               pa_bsnd,
               sparse_count,
               sparse_mode,
               unbounded,
               unbounded,
               cmp_ratio,
               output);
  return output;
}

}  // namespace xllm::kernel::npu
