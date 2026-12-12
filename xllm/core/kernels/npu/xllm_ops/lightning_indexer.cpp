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

torch::Tensor lightning_indexer(const torch::Tensor& query,
                                const torch::Tensor& key,
                                const torch::Tensor& weights,
                                const torch::Tensor& query_seq_lengths,
                                const torch::Tensor& key_seq_lengths,
                                const torch::Tensor& block_table,
                                int64_t topk) {
  const bool packed_query = query.dim() == 3;
  const int64_t key_heads = key.size(/*dim=*/2);
  const auto options = query.options().dtype(/*dtype=*/torch::kInt);
  auto sparse_indices_out =
      packed_query
          ? torch::empty({query.size(/*dim=*/0), key_heads, topk}, options)
          : torch::empty(
                {query.size(/*dim=*/0), query.size(/*dim=*/1), key_heads, topk},
                options);
  auto sparse_values_out = torch::empty(
      sparse_indices_out.sizes(),
      sparse_indices_out.options().dtype(/*dtype=*/torch::kBFloat16));
  char tnd[] = "TND";
  char bsnd[] = "BSND";
  char pa_bsnd[] = "PA_BSND";
  char* query_layout = packed_query ? tnd : bsnd;
  constexpr int64_t sparse_mode = 3;
  constexpr int64_t unbounded = INT64_MAX;
  constexpr bool return_value = false;
  EXEC_NPU_CMD(aclnnLightningIndexer,
               query,
               key,
               weights,
               query_seq_lengths,
               key_seq_lengths,
               block_table,
               query_layout,
               pa_bsnd,
               topk,
               sparse_mode,
               unbounded,
               unbounded,
               return_value,
               sparse_indices_out,
               sparse_values_out);
  return sparse_indices_out;
}

}  // namespace xllm::kernel::npu
