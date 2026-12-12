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

#pragma once

#include <torch/types.h>

#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace xllm::kernel::npu {

class FusedInferAttentionDecodeWorkspace;

namespace aclnn {

std::shared_ptr<const FusedInferAttentionDecodeWorkspace>
prepare_fused_infer_attention_decode(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    const std::vector<int64_t>& actual_seq_lengths_kv,
    int64_t sliding_window,
    std::optional<torch::IntArrayRef> query_offsets,
    bool softmax_lse_flag,
    bool is_causal);

torch::Tensor fused_infer_attention_decode(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef kv_lengths,
    const FusedInferAttentionDecodeWorkspace& workspace);

void npu_fused_infer_attention_decode_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& block_table,
    torch::IntArrayRef kv_lengths,
    const FusedInferAttentionDecodeWorkspace& workspace,
    torch::Tensor& softmax_lse,
    torch::Tensor& output);

std::tuple<torch::Tensor, torch::Tensor> fused_infer_attention(
    const torch::Tensor& query,
    const torch::Tensor& input_key,
    const torch::Tensor& input_value,
    const std::optional<torch::Tensor>& block_table,
    torch::IntArrayRef q_cu_seq_lens,
    std::optional<torch::IntArrayRef> actual_seq_lengths_kv,
    bool softmax_lse_flag,
    bool is_causal,
    int64_t sliding_window);

}  // namespace aclnn
}  // namespace xllm::kernel::npu
