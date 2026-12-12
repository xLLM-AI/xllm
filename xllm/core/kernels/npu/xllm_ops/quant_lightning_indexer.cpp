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

at::Tensor quant_lightning_indexer(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& weights,
    const at::Tensor& query_dequant_scale,
    const at::Tensor& key_dequant_scale,
    const c10::optional<at::Tensor>& metadata,
    const c10::optional<at::Tensor>& actual_seq_lengths_query,
    const c10::optional<at::Tensor>& actual_seq_lengths_key,
    const c10::optional<at::Tensor>& block_table,
    int64_t sparse_count,
    int64_t cmp_ratio) {
  auto indices =
      at::zeros({query.size(/*dim=*/0), key.size(/*dim=*/2), sparse_count},
                query.options().dtype(/*dtype=*/at::kInt));
  auto values =
      at::empty(/*size=*/{0}, query.options().dtype(/*dtype=*/at::kFloat));
  char tnd[] = "TND";
  char pa_bsnd[] = "PA_BSND";

  constexpr int64_t quant_mode = 0;
  constexpr int64_t sparse_mode = 3;
  constexpr int64_t unbounded = INT64_MAX;
  constexpr bool return_value = false;
  const int64_t cache_stride = key.stride(/*dim=*/0);
  const int64_t scale_stride = key_dequant_scale.stride(/*dim=*/0);
  EXEC_NPU_CMD(aclnnXllmKernelQuantLightningIndexer,
               query,
               key,
               weights,
               query_dequant_scale,
               key_dequant_scale,
               actual_seq_lengths_query,
               actual_seq_lengths_key,
               block_table,
               metadata,
               quant_mode,
               quant_mode,
               tnd,
               pa_bsnd,
               sparse_count,
               sparse_mode,
               unbounded,
               unbounded,
               cmp_ratio,
               return_value,
               cache_stride,
               scale_stride,
               indices,
               values);
  return indices;
}

}  // namespace xllm::kernel::npu
