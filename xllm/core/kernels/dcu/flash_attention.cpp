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

#include <glog/logging.h>

#include <utility>
#include <vector>

#include "core/kernels/dcu/dcu_ops_api.h"

std::vector<torch::Tensor> hg_prefix_prefill_varlen_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    std::optional<torch::Tensor>& out_,
    const torch::Tensor& cu_seqlens_q,
    std::optional<torch::Tensor>& cu_seqlens_k,
    torch::Tensor& seqused_k,
    std::optional<torch::Tensor>& alibi_slopes_,
    torch::Tensor& block_table,
    const int32_t max_seqlen_q,
    const int32_t max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    const bool zero_tensors,
    const bool is_causal,
    int32_t window_left,
    int32_t window_right,
    const float softcap,
    const bool return_softmax,
    const int32_t layout,
    std::optional<torch::Tensor> scales_q_,
    std::optional<torch::Tensor> scales_k_,
    std::optional<torch::Tensor> scales_v_,
    std::optional<torch::Tensor> s_aux_,
    const bool is_bf16_output);

std::vector<torch::Tensor> hg_prefix_decode_varlen_fwd(
    torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    std::optional<torch::Tensor>& out_,
    const torch::Tensor& cu_seqlens_q,
    std::optional<torch::Tensor>& cu_seqlens_k,
    torch::Tensor& seqused_k,
    std::optional<torch::Tensor>& alibi_slopes_,
    torch::Tensor& block_table,
    const int32_t max_seqlen_q,
    const int32_t max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    const bool zero_tensors,
    const bool is_causal,
    int32_t window_left,
    int32_t window_right,
    const float softcap,
    const bool return_softmax,
    const int32_t layout,
    std::optional<torch::Tensor> scales_q_,
    std::optional<torch::Tensor> scales_k_,
    std::optional<torch::Tensor> scales_v_,
    std::optional<torch::Tensor> s_aux_,
    const bool is_bf16_output);

std::vector<torch::Tensor> varlen_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    int32_t num_heads,
    int32_t num_heads_k,
    std::optional<torch::Tensor>& out_,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& cu_seqlens_k,
    std::optional<torch::Tensor>& seqused_k,
    std::optional<torch::Tensor>& alibi_slopes_,
    int32_t max_seqlen_q,
    int32_t max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    const bool zero_tensors,
    const bool is_causal,
    int32_t window_left,
    int32_t window_right,
    const float softcap,
    const bool return_softmax,
    std::optional<at::Generator> gen_,
    int32_t layout,
    std::optional<torch::Tensor> q_descale_,
    std::optional<torch::Tensor> k_descale_,
    std::optional<torch::Tensor> v_descale_,
    const bool is_bf16_output);

namespace xllm::kernel::dcu {

torch::Tensor flash_attention_varlen_forward(const torch::Tensor& query,
                                             const torch::Tensor& key,
                                             const torch::Tensor& value,
                                             const torch::Tensor& cu_seqlens_q,
                                             const torch::Tensor& cu_seqlens_k,
                                             int32_t max_seqlen_q,
                                             int32_t max_seqlen_k,
                                             float softmax_scale,
                                             bool is_causal) {
  CHECK_GT(max_seqlen_q, 0);
  CHECK_GT(max_seqlen_k, 0);
  std::optional<torch::Tensor> output;
  std::optional<torch::Tensor> seqused_k;
  std::optional<torch::Tensor> alibi_slopes;
  auto result =
      varlen_fwd(query,
                 key,
                 value,
                 static_cast<int32_t>(query.size(/*dim=*/1)),
                 static_cast<int32_t>(key.size(/*dim=*/1)),
                 output,
                 cu_seqlens_q,
                 cu_seqlens_k,
                 seqused_k,
                 alibi_slopes,
                 max_seqlen_q,
                 max_seqlen_k,
                 /*p_dropout=*/0.0f,
                 softmax_scale,
                 /*zero_tensors=*/false,
                 is_causal,
                 /*window_left=*/-1,
                 /*window_right=*/is_causal ? 0 : -1,
                 /*softcap=*/0.0f,
                 /*return_softmax=*/false,
                 /*gen_=*/std::nullopt,
                 /*layout=*/1,
                 /*q_descale_=*/std::nullopt,
                 /*k_descale_=*/std::nullopt,
                 /*v_descale_=*/std::nullopt,
                 /*is_bf16_output=*/query.scalar_type() == torch::kBFloat16);
  return std::move(result.front());
}

torch::Tensor flash_attention_paged_forward(torch::Tensor& query,
                                            const torch::Tensor& key_cache,
                                            const torch::Tensor& value_cache,
                                            const torch::Tensor& cu_seqlens_q,
                                            torch::Tensor& kv_seq_lens,
                                            torch::Tensor& block_table,
                                            int32_t max_seqlen_q,
                                            int32_t max_seqlen_k,
                                            float softmax_scale,
                                            int64_t sliding_window,
                                            bool is_causal,
                                            bool is_prefill) {
  std::optional<torch::Tensor> output;
  std::optional<torch::Tensor> cu_seqlens_k;
  std::optional<torch::Tensor> alibi_slopes;
  const int32_t window_left =
      static_cast<int32_t>(sliding_window > 0 ? sliding_window : -1);
  const int32_t window_right = is_causal && !is_prefill ? 0 : -1;
  const auto run = [&](auto kernel) {
    auto result = kernel(query,
                         key_cache,
                         value_cache,
                         output,
                         cu_seqlens_q,
                         cu_seqlens_k,
                         kv_seq_lens,
                         alibi_slopes,
                         block_table,
                         max_seqlen_q,
                         max_seqlen_k,
                         /*p_dropout=*/0.0f,
                         softmax_scale,
                         /*zero_tensors=*/false,
                         is_causal,
                         window_left,
                         window_right,
                         /*softcap=*/0.0f,
                         /*return_softmax=*/false,
                         /*layout=*/1,
                         /*scales_q_=*/std::nullopt,
                         /*scales_k_=*/std::nullopt,
                         /*scales_v_=*/std::nullopt,
                         /*s_aux_=*/std::nullopt,
                         /*is_bf16_output=*/false);
    return std::move(result.front());
  };
  constexpr int64_t kHgPrefixDecodeMaxQueryLen = 16;
  if (is_prefill || max_seqlen_q > kHgPrefixDecodeMaxQueryLen) {
    return run(hg_prefix_prefill_varlen_fwd);
  }
  return run(hg_prefix_decode_varlen_fwd);
}

}  // namespace xllm::kernel::dcu
