// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>

#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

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
  char* key_layout = pa_bsnd;
  int64_t sparse_mode = 3;
  int64_t pre_tokens = INT64_MAX;
  int64_t next_tokens = INT64_MAX;
  bool return_value = false;
  const torch::DeviceGuard guard(query.device());
  EXEC_NPU_CMD_EXT(aclnnLightningIndexer,
                   query,
                   key,
                   weights,
                   query_seq_lengths,
                   key_seq_lengths,
                   block_table,
                   query_layout,
                   key_layout,
                   topk,
                   sparse_mode,
                   pre_tokens,
                   next_tokens,
                   return_value,
                   sparse_indices_out,
                   sparse_values_out);
  return sparse_indices_out;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def(
      /*schema=*/
      "lightning_indexer(Tensor query, Tensor key, Tensor weights, "
      "Tensor query_seq_lengths, Tensor key_seq_lengths, Tensor block_table, "
      "int topk) -> Tensor");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("lightning_indexer", TORCH_FN(lightning_indexer));
}

}  // namespace
}  // namespace xllm_kernel
