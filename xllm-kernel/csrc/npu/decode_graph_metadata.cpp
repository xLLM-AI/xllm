// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>

namespace xllm_kernel {
namespace {

torch::Tensor update_decode_graph_metadata(const torch::Tensor& tokens,
                                           const torch::Tensor& positions,
                                           const torch::Tensor& slot_mapping,
                                           const torch::Tensor& kv_seq_lens,
                                           torch::Tensor& dst_tokens,
                                           torch::Tensor& dst_positions,
                                           torch::Tensor& dst_slot_mapping,
                                           torch::Tensor& dst_kv_seq_lens) {
  const int64_t num_tokens = tokens.size(/*dim=*/0);
  const int64_t num_requests = kv_seq_lens.size(/*dim=*/0);
  const int64_t padded_requests = dst_kv_seq_lens.size(/*dim=*/0);

  dst_tokens.narrow(/*dim=*/0, /*start=*/0, num_tokens).copy_(tokens);
  dst_positions.narrow(/*dim=*/0, /*start=*/0, num_tokens).copy_(positions);
  dst_slot_mapping.narrow(/*dim=*/0, /*start=*/0, num_tokens)
      .copy_(slot_mapping);
  dst_kv_seq_lens.narrow(/*dim=*/0, /*start=*/0, num_requests)
      .copy_(kv_seq_lens);
  if (padded_requests > num_requests) {
    const int64_t query_width = dst_tokens.size(/*dim=*/0) / padded_requests;
    dst_tokens.slice(/*dim=*/0, num_tokens).zero_();
    dst_positions.slice(/*dim=*/0, num_tokens).zero_();
    dst_slot_mapping.slice(/*dim=*/0, num_tokens).fill_(/*value=*/-1);
    dst_kv_seq_lens.slice(/*dim=*/0, num_requests).fill_(query_width);
  }

  return dst_tokens;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def(
      /*schema=*/
      "update_decode_graph_metadata(Tensor tokens, Tensor positions, Tensor "
      "slot_mapping, Tensor kv_seq_lens, Tensor(a!) dst_tokens, "
      "Tensor(b!) dst_positions, Tensor(c!) dst_slot_mapping, "
      "Tensor(d!) dst_kv_seq_lens) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("update_decode_graph_metadata",
         TORCH_FN(update_decode_graph_metadata));
}

}  // namespace
}  // namespace xllm_kernel
